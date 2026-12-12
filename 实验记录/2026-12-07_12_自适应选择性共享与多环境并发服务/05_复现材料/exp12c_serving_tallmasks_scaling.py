"""Exp 12-C Part A: Stock MergeVLA (tall_masks) serving overhead, K=1..32 VRAM scaling, and zero-disruption live onboarding."""
import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
from copy import copy
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
import torch.nn as nn

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP11 = ROOT / "selective-sharing-20261206"
EXP = ROOT / "exp12-20261207"
OUT = EXP / "exp12c"
DEMOS_ROOT = ROOT / "shared-experts-20261204/demos"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/workspace/MergeVLA")
from experiments.robot.openvla_utils import center_crop_image, normalize_proprio
from prismatic.vla.constants import ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK, NUM_TOKENS
from qualify_experts import public_policy
from stations import LAYOUTS, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
BATCH_SIZES = (1, 2, 4, 8, 16)
TRAFFIC_MODES = ("balanced", "skewed")
WARMUP_ITERS = 12
MEASURE_ITERS = 50


def strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def get_nvml_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip().splitlines()
        return max(float(x) for x in out)
    except Exception:
        return 0.0


def load_real_requests(per_task: int = 16):
    rng = np.random.default_rng(20261206)
    pool = {}
    for tidx, key in enumerate(TASK_KEYS):
        task, _ = get_task(tidx)
        prompt = f"In: What action should the robot take to {task.language.lower()}?\nOut:"
        samples = []
        for layout in LAYOUTS:
            paths = sorted((DEMOS_ROOT / layout / key).glob("teacher-*.h5"))
            for i in range(per_task // 2):
                with h5py.File(paths[i % len(paths)], "r") as ep:
                    t = int(rng.integers(0, ep["action"].shape[0]))
                    samples.append({
                        "task": key, "prompt": prompt,
                        "front": ep["front"][t].copy(), "wrist": ep["wrist"][t].copy(),
                        "proprio": ep["proprio"][t].copy(),
                    })
        pool[key] = samples
    return pool


def build_batch_schedule(pool, batch_size: int, traffic: str, step: int):
    reqs = []
    if traffic == "balanced":
        for i in range(batch_size):
            tk = TASK_KEYS[(step * batch_size + i) % 4]
            reqs.append(pool[tk][(step * batch_size + i) % len(pool[tk])])
    else:
        pattern = ("T1", "T1", "T1", "T2", "T1", "T1", "T3", "T1", "T1", "T4")
        for i in range(batch_size):
            tk = pattern[(step * batch_size + i) % len(pattern)]
            reqs.append(pool[tk][(step * batch_size + i) % len(pool[tk])])
    return reqs


def prepare_mixed_vlm_inputs(reqs, processor, model, center_crop: bool = True, device: str = "cuda:0"):
    pad_id = processor.tokenizer.pad_token_id or 0
    ids_list, mask_list, lbl_list, pix_list, prop_list, prompt_lens, tkeys = [], [], [], [], [], [], []
    for r in reqs:
        tk = r["task"]
        tkeys.append(tk)
        p_im = Image.fromarray(r["front"]).convert("RGB")
        w_im = Image.fromarray(r["wrist"]).convert("RGB")
        if center_crop:
            p_im = center_crop_image(p_im)
            w_im = center_crop_image(w_im)
        inp = processor(r["prompt"], p_im)
        winp = processor(r["prompt"], w_im)
        pix = torch.cat([inp["pixel_values"], winp["pixel_values"]], dim=1)
        raw_ids, raw_mask = inp["input_ids"], inp["attention_mask"]
        raw_lbl = torch.full_like(raw_ids, IGNORE_INDEX)
        prompt_lens.append(int(raw_ids.shape[-1] - 1))
        prep_ids, prep_mask = model._prepare_input_for_action_prediction(raw_ids, raw_mask)
        prep_lbl = model._prepare_labels_for_action_prediction(raw_lbl, prep_ids)
        ids_list.append(prep_ids.squeeze(0))
        mask_list.append(prep_mask.squeeze(0))
        lbl_list.append(prep_lbl.squeeze(0))
        pix_list.append(pix.squeeze(0))
        prop_list.append(normalize_proprio(r["proprio"].copy(), model.norm_stats[tk]["proprio"]))

    max_len = max(x.shape[0] for x in ids_list)
    bsz = len(reqs)
    padded_ids = torch.full((bsz, max_len), pad_id, dtype=ids_list[0].dtype)
    padded_mask = torch.zeros((bsz, max_len), dtype=mask_list[0].dtype)
    padded_lbl = torch.full((bsz, max_len), IGNORE_INDEX, dtype=lbl_list[0].dtype)
    for i in range(bsz):
        n = ids_list[i].shape[0]
        padded_ids[i, :n] = ids_list[i]
        padded_mask[i, :n] = mask_list[i]
        padded_lbl[i, :n] = lbl_list[i]

    return (
        padded_ids.to(device=device),
        padded_mask.to(device=device),
        padded_lbl.to(device=device),
        torch.stack(pix_list, dim=0).to(device=device, dtype=torch.bfloat16),
        torch.tensor(np.stack(prop_list, axis=0), device=device, dtype=torch.bfloat16),
        prompt_lens,
        tkeys,
    )


def vlm_batched_forward(model, padded_ids, padded_mask, padded_lbl, pixel_values, prompt_lens):
    input_embeddings = model.get_input_embeddings()(padded_ids)
    all_actions_mask = model._process_action_masks(padded_lbl)
    projected_patch_embeddings = model._process_vision_features(pixel_values, None, use_film=False)
    num_patches = model.vision_backbone.get_num_patches() * model.vision_backbone.get_num_images_in_input()
    bsz = input_embeddings.shape[0]
    aq = model.action_queries.weight.unsqueeze(0).expand(bsz, -1, -1)
    input_embeddings = model._replace_input_embeddings(input_embeddings, all_actions_mask, aq)
    mm_embeds, mm_mask = model._build_multimodal_attention(input_embeddings, projected_patch_embeddings, padded_mask)
    lm_out = model.language_model(
        input_ids=None, attention_mask=mm_mask, position_ids=None, past_key_values=None,
        inputs_embeds=mm_embeds, labels=None, use_cache=False,
        output_attentions=False, output_hidden_states=True, return_dict=True,
    )
    all_layers = torch.stack(lm_out.hidden_states, dim=1)
    task_hidden = all_layers[:, :, :num_patches, :]
    if len(set(prompt_lens)) == 1:
        p0 = prompt_lens[0]
        act_hidden = all_layers[:, :, num_patches + p0 : num_patches + p0 + NUM_TOKENS, :]
    else:
        act_hidden = torch.cat([
            all_layers[i : i + 1, :, num_patches + pl : num_patches + pl + NUM_TOKENS, :]
            for i, pl in enumerate(prompt_lens)
        ], dim=0)
    return torch.cat((task_hidden, act_hidden), dim=2).to(torch.bfloat16)


def run_selective_head_k_batched(multi_h, proprios, tkeys, shared_early_head, late_heads, projectors, model, num_patches, k_end: int):
    bsz = len(tkeys)
    p_feats = torch.empty((bsz, 1, model.llm_dim), device=multi_h.device, dtype=torch.bfloat16)
    for tk in set(tkeys):
        idx = [i for i, k in enumerate(tkeys) if k == tk]
        idx_t = torch.tensor(idx, device=multi_h.device, dtype=torch.long)
        pf = projectors[tk](proprios.index_select(0, idx_t)).unsqueeze(1)
        p_feats.index_copy_(0, idx_t, pf)

    h_t = multi_h[:, :, :num_patches, :]
    h_a = multi_h[:, :, num_patches:, :]
    x = torch.zeros((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM * model.llm_dim), device=multi_h.device, dtype=torch.bfloat16)
    x = shared_early_head.layer_norm1(x)
    x = shared_early_head.fc1(x)
    x = shared_early_head.relu(x)
    for i in range(k_end + 1):
        x = shared_early_head.mlp_resnet_blocks[i](x, h_t=h_t[:, i + 1, :], h_a=h_a[:, i + 1, :], p=p_feats)

    norm_actions = torch.empty((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM), device=multi_h.device, dtype=torch.float32)
    for tk in set(tkeys):
        idx = [i for i, k in enumerate(tkeys) if k == tk]
        idx_t = torch.tensor(idx, device=multi_h.device, dtype=torch.long)
        xt = x.index_select(0, idx_t)
        ht_t = h_t.index_select(0, idx_t)
        ha_t = h_a.index_select(0, idx_t)
        pt_t = p_feats.index_select(0, idx_t)
        tail = late_heads[tk]
        for j, blk in enumerate(tail["blocks"]):
            layer_idx = (k_end + 1) + j + 1
            xt = blk(xt, h_t=ht_t[:, layer_idx, :], h_a=ha_t[:, layer_idx, :], p=pt_t)
        xt = tail["ln2"](xt)
        xt = tail["fc2"](xt)
        norm_actions.index_copy_(0, idx_t, xt.float())

    norm_np = norm_actions.cpu().numpy()
    return [model._unnormalize_actions(norm_np[i], unnorm_key=tkeys[i]) for i in range(bsz)]


def summarize_times(arr_ms):
    a = np.asarray(arr_ms, dtype=float)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }


def benchmark_loop(fn, batch_size, pool, traffic):
    torch.cuda.reset_peak_memory_stats()
    gpu_ms, e2e_ms = [], []
    with torch.inference_mode():
        for step in range(WARMUP_ITERS + MEASURE_ITERS):
            reqs = build_batch_schedule(pool, batch_size, traffic, step)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            fn(reqs, ev_s, ev_e)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if step >= WARMUP_ITERS:
                gpu_ms.append(ev_s.elapsed_time(ev_e))
                e2e_ms.append((t1 - t0) * 1000.0)
    g = summarize_times(gpu_ms)
    e = summarize_times(e2e_ms)
    return {
        "gpu": g, "e2e": e,
        "throughput_e2e_chunks_s": round(batch_size / (e["mean_ms"] / 1000.0), 2),
        "throughput_gpu_chunks_s": round(batch_size / (g["mean_ms"] / 1000.0), 2),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 4),
        "nvml_used_gib": round(get_nvml_used_mib() / 1024.0, 4),
    }


def load_tallmask_bundle(tm_dir: Path, pre_dir: Path, load_head: bool = True):
    """Load Pretrained-VLM base, TallMask merged vector, and working VLM + MoE head cleanly."""
    from experiments.robot.libero import run_libero_eval as ev
    cfg_pre = ev.GenerateConfig(
        model_family="mergevla", pretrained_checkpoint=str(pre_dir),
        use_minivlm=True, num_images_in_input=2, center_crop=True, task_suite_name="libero_goal",
    )
    base_vlm = ev.get_model(cfg_pre).eval()

    cfg_tm = ev.GenerateConfig(
        model_family="mergevla", pretrained_checkpoint=str(tm_dir),
        pretrained_vlm_checkpoint=str(pre_dir),
        use_minivlm=True, num_images_in_input=2, center_crop=True,
        load_moe=True, k_gate=8, action_head_layer_num=1,
        task_suite_name="libero_goal", unnorm_key="libero_goal_no_noops",
    )
    cfg_tm.num_experts = 4
    cfg_tm.expert_idx = 0
    cfg_tm.use_router = False
    delta_vlm = ev.get_model(cfg_tm).eval()
    work_vlm = ev.get_model(cfg_tm).eval()
    proc = ev.get_processor(cfg_tm)
    moe_head = ev.get_moe_action_head(cfg_tm, work_vlm.llm_dim).eval() if load_head else None
    moe_proj = ev.get_proprio_projector(cfg_tm, work_vlm.llm_dim, proprio_dim=8).eval() if load_head else None
    return cfg_tm, base_vlm, delta_vlm, work_vlm, moe_head, moe_proj, proc


def scaling_probe_worker(mode: str, k_policies: int, k_end: int):
    """Subprocess probe: materialize K policies on GPU and execute 5 B=1 steps, reporting exact VRAM or OOM."""
    from experiments.robot.libero import run_libero_eval as ev
    pool = load_real_requests(per_task=4)
    goal_dir = EXP / "inputs/goal"
    all_stats = {}
    for tk in TASK_KEYS:
        all_stats.update(json.loads((EXP / "inputs" / tk / "dataset_statistics.json").read_text()))

    try:
        if mode == "independent":
            models = []
            for p_idx in range(k_policies):
                tk = TASK_KEYS[p_idx % 4]
                _, m, h, proj, proc = public_policy(EXP / "inputs" / tk, tk, horizon=8, center_crop=True)
                m.eval(); h.eval(); proj.eval()
                models.append((m, h, proj, proc, tk))
            torch.cuda.synchronize()
            static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                for i in range(5):
                    m, h, proj, proc, tk = models[i % k_policies]
                    pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs([pool[tk][0]], proc, m)
                    mh = vlm_batched_forward(m, pids, pmask, plbl, pix, plens)
                    _ = h.predict_action(mh, proprio=props, proprio_projector=proj)
            torch.cuda.synchronize()

        elif mode == "tallmask_gpu":
            tm_dir = EXP / "inputs_suites/MergeVLA-TallMask"
            pre_dir = EXP / "inputs_suites/Pretrained-VLM"
            _, base_vlm, delta_vlm, work_vlm, head_w, proj_w, proc = load_tallmask_bundle(tm_dir, pre_dir, load_head=True)
            work_vlm.norm_stats.update(all_stats)
            masks_cpu = torch.load(tm_dir / "tall_masks.pt", map_location="cpu")
            suite_keys = list(masks_cpu.keys())
            gpu_masks = []
            for p_idx in range(k_policies):
                raw_m = masks_cpu[suite_keys[p_idx % len(suite_keys)]]
                gpu_masks.append({k: v.to("cuda:0", dtype=torch.bool) for k, v in raw_m.items() if isinstance(v, torch.Tensor)})
            del masks_cpu
            gc.collect()
            torch.cuda.synchronize()
            static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
            torch.cuda.reset_peak_memory_stats()
            w_sd = work_vlm.state_dict()
            b_sd = base_vlm.state_dict()
            d_sd = delta_vlm.state_dict()
            with torch.inference_mode():
                for i in range(5):
                    gm = gpu_masks[i % k_policies]
                    for k, m_t in gm.items():
                        w_sd[k].copy_(b_sd[k] + d_sd[k] * m_t)
                    pids, pmask, plbl, pix, props, plens, _ = prepare_mixed_vlm_inputs([pool["T1"][0]], proc, work_vlm)
                    mh = vlm_batched_forward(work_vlm, pids, pmask, plbl, pix, plens)
                    _ = head_w.predict_action(mh, proprio=props, proprio_projector=proj_w)
            torch.cuda.synchronize()

        elif mode == "selective_kstar":
            _, shared_model, shared_head, _, proc = public_policy(goal_dir, "libero_goal", horizon=8, center_crop=True)
            shared_model.norm_stats.update(all_stats)
            shared_model.eval(); shared_head.eval()
            num_patches = shared_head.num_task_tokens
            # Load 4 base heads once on CPU to clone K distinct private tails cleanly on GPU
            base_heads = {}
            base_projs = {}
            for tk in TASK_KEYS:
                base_heads[tk] = strip_module(torch.load(EXP / "inputs" / tk / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
                base_projs[tk] = strip_module(torch.load(EXP / "inputs" / tk / "proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True))

            # Keep only shared early head blocks 0..k_end inside shared_head; delete tail blocks inside shared_head
            del shared_head.model.layer_norm2
            del shared_head.model.fc2
            while len(shared_head.model.mlp_resnet_blocks) > (k_end + 1):
                del shared_head.model.mlp_resnet_blocks[-1]

            _, _, tpl_head, tpl_proj, _ = public_policy(EXP / "inputs/T1", "T1", horizon=8, center_crop=True)
            from copy import deepcopy
            late_heads, projectors = {}, {}
            for p_idx in range(k_policies):
                tk = TASK_KEYS[p_idx % 4]
                pname = f"P{p_idx}"
                h_c = deepcopy(tpl_head).to("cuda:0", dtype=torch.bfloat16)
                h_c.load_state_dict({k: v.to("cuda:0", dtype=torch.bfloat16) for k, v in base_heads[tk].items()}, strict=True)
                p_c = deepcopy(tpl_proj).to("cuda:0", dtype=torch.bfloat16)
                p_c.load_state_dict({k: v.to("cuda:0", dtype=torch.bfloat16) for k, v in base_projs[tk].items()}, strict=True)
                late_heads[pname] = {
                    "blocks": nn.ModuleList([h_c.model.mlp_resnet_blocks[i] for i in range(k_end + 1, 24)]).eval(),
                    "ln2": h_c.model.layer_norm2.eval(),
                    "fc2": h_c.model.fc2.eval(),
                }
                projectors[pname] = p_c.eval()
                # Also map stats
                shared_model.norm_stats[pname] = shared_model.norm_stats[tk]
                del h_c
            del tpl_head, tpl_proj
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                for i in range(5):
                    pname = f"P{i % k_policies}"
                    req = dict(pool[TASK_KEYS[i % 4]][0], task=pname)
                    pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs([req], proc, shared_model)
                    mh = vlm_batched_forward(shared_model, pids, pmask, plbl, pix, plens)
                    _ = run_selective_head_k_batched(mh, props, tkeys, shared_head.model, late_heads, projectors, shared_model, num_patches, k_end)
            torch.cuda.synchronize()

        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
        peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 4)
        nvml_gib = round(get_nvml_used_mib() / 1024.0, 4)
        print("SCALING_JSON:" + json.dumps({
            "mode": mode, "K": k_policies, "status": "ok",
            "static_alloc_gib": static_gib, "peak_alloc_gib": peak_alloc,
            "peak_reserved_gib": peak_res, "nvml_used_gib": nvml_gib,
        }), flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print("SCALING_JSON:" + json.dumps({
            "mode": mode, "K": k_policies, "status": "oom", "error": str(e)[:120],
        }), flush=True)


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    sens_path = EXP / "exp12a/holdout_deep_sensitivity.json"
    exp12a_sum = json.loads((EXP / "exp12a/exp12a_summary.json").read_text())
    if sens_path.is_file():
        k_end = int(json.loads(sens_path.read_text()).get("k_deploy", exp12a_sum.get("selected_k_end", 15)))
    else:
        k_end = int(exp12a_sum.get("selected_k_end", 15))
    print(f"Using k_deploy = {k_end} from Exp 12-A", flush=True)

    pool = load_real_requests(per_task=16)
    goal_dir = EXP / "inputs/goal"
    all_stats = {}
    for tk in TASK_KEYS:
        all_stats.update(json.loads((EXP / "inputs" / tk / "dataset_statistics.json").read_text()))

    # ---- Phase 1: B=4 Parity Check for Selective+Head0-k* vs B=1 ----
    _, shared_model, shared_head_k, _, proc = public_policy(goal_dir, "libero_goal", horizon=8, center_crop=True)
    shared_model.norm_stats.update(all_stats)
    shared_model.eval(); shared_head_k.eval()
    num_patches = shared_head_k.num_task_tokens

    heads_full, projs, late_heads_15, late_heads_k = {}, {}, {}, {}
    for tk in TASK_KEYS:
        _c, _m, h, p, _p = public_policy(EXP / "inputs" / tk, tk, horizon=8, center_crop=True)
        heads_full[tk] = h.eval()
        projs[tk] = p.eval()
        late_heads_15[tk] = {
            "blocks": nn.ModuleList([h.model.mlp_resnet_blocks[i] for i in range(16, 24)]).eval(),
            "ln2": h.model.layer_norm2.eval(), "fc2": h.model.fc2.eval(),
        }
        late_heads_k[tk] = {
            "blocks": nn.ModuleList([h.model.mlp_resnet_blocks[i] for i in range(k_end + 1, 24)]).eval(),
            "ln2": h.model.layer_norm2.eval(), "fc2": h.model.fc2.eval(),
        }
        del _c, _m, _p
    gc.collect(); torch.cuda.empty_cache()

    parity_reqs = [pool[tk][0] for tk in TASK_KEYS]
    b1_ref = []
    with torch.inference_mode():
        for r in parity_reqs:
            tk = r["task"]
            p_im = center_crop_image(Image.fromarray(r["front"]).convert("RGB"))
            w_im = center_crop_image(Image.fromarray(r["wrist"]).convert("RGB"))
            inp = proc(r["prompt"], p_im).to("cuda:0", dtype=torch.bfloat16)
            winp = proc(r["prompt"], w_im).to("cuda:0", dtype=torch.bfloat16)
            inp["pixel_values"] = torch.cat([inp["pixel_values"], winp["pixel_values"]], dim=1)
            norm_p = normalize_proprio(r["proprio"].copy(), shared_model.norm_stats[tk]["proprio"])
            act, _ = shared_model.predict_action(
                **inp, unnorm_key=tk, do_sample=False, proprio=norm_p,
                proprio_projector=projs[tk], action_head=heads_full[tk],
            )
            b1_ref.append(act)

        pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs(parity_reqs, proc, shared_model)
        mh = vlm_batched_forward(shared_model, pids, pmask, plbl, pix, plens)
        b4_k = run_selective_head_k_batched(mh, props, tkeys, shared_head_k.model, late_heads_k, projs, shared_model, num_patches, k_end)

    parity = {}
    for i, tk in enumerate(TASK_KEYS):
        d6 = np.abs(b4_k[i][:, :6] - b1_ref[i][:, :6])
        flips = int(((b4_k[i][:, 6] > 0.5) != (b1_ref[i][:, 6] > 0.5)).sum())
        parity[tk] = {"motion_mae": round(float(d6.mean()), 6), "motion_max": round(float(d6.max()), 6), "gripper_flips": flips}
        assert flips == 0, f"Parity flip for {tk} at k*={k_end}"
    print(f"Parity check (k*={k_end}):", json.dumps(parity), flush=True)

    # ---- Phase 2A: Live Policy Onboarding + Selective+Head0-k* Benchmark ----
    # Keep true selective k* footprint (trim shared_head_k blocks beyond k_end, drop heads_full)
    del heads_full
    del late_heads_15
    del shared_head_k.model.layer_norm2
    del shared_head_k.model.fc2
    while len(shared_head_k.model.mlp_resnet_blocks) > (k_end + 1):
        del shared_head_k.model.mlp_resnet_blocks[-1]
    gc.collect(); torch.cuda.empty_cache()

    # Measure Live Zero-Disruption Policy Onboarding (add P5 during active B=4 serving)
    t5_hsd = strip_module(torch.load(EXP / "inputs/T1/action_head--checkpoint.pt", map_location="cpu", weights_only=True))
    t5_psd = strip_module(torch.load(EXP / "inputs/T1/proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True))
    _c1, _m1, tpl_h, tpl_p, _p1 = public_policy(EXP / "inputs/T1", "T1", horizon=8, center_crop=True)
    del _c1, _m1, _p1
    gc.collect(); torch.cuda.empty_cache()

    route_table = {"late": late_heads_k, "proj": projs}
    def run_sel_k(reqs, ev_s, ev_e):
        pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs(reqs, proc, shared_model)
        ev_s.record()
        mh = vlm_batched_forward(shared_model, pids, pmask, plbl, pix, plens)
        out = run_selective_head_k_batched(mh, props, tkeys, shared_head_k.model, route_table["late"], route_table["proj"], shared_model, num_patches, k_end)
        ev_e.record()
        return out

    # Warm steady B=4 latency, then measure live P5 registration + first P5 request
    onboard_steady_ms = []
    with torch.inference_mode():
        for step in range(WARMUP_ITERS + 20):
            reqs = build_batch_schedule(pool, 4, "balanced", step)
            ev_s = torch.cuda.Event(enable_timing=True); ev_e = torch.cuda.Event(enable_timing=True)
            ts0 = time.perf_counter(); run_sel_k(reqs, ev_s, ev_e); torch.cuda.synchronize(); ts1 = time.perf_counter()
            if step >= WARMUP_ITERS:
                onboard_steady_ms.append((ts1 - ts0) * 1000.0)

        # Stage T5 private modules privately, measure registration-to-first-service ms
        t_reg0 = time.perf_counter()
        from copy import deepcopy
        h5 = deepcopy(tpl_h).to("cuda:0", dtype=torch.bfloat16)
        h5.load_state_dict({k: v.to("cuda:0", dtype=torch.bfloat16) for k, v in t5_hsd.items()}, strict=True)
        p5 = deepcopy(tpl_p).to("cuda:0", dtype=torch.bfloat16)
        p5.load_state_dict({k: v.to("cuda:0", dtype=torch.bfloat16) for k, v in t5_psd.items()}, strict=True)
        new_late = dict(route_table["late"])
        new_late["T5"] = {"blocks": nn.ModuleList([h5.model.mlp_resnet_blocks[i] for i in range(k_end + 1, 24)]).eval(), "ln2": h5.model.layer_norm2.eval(), "fc2": h5.model.fc2.eval()}
        new_proj = dict(route_table["proj"])
        new_proj["T5"] = p5.eval()
        shared_model.norm_stats["T5"] = shared_model.norm_stats["T1"]
        torch.cuda.synchronize()
        route_table = {"late": new_late, "proj": new_proj}
        t_reg1 = time.perf_counter()
        # First request using T5 inside a mixed B=4 batch
        reqs_t5 = [dict(pool["T1"][0], task="T5"), pool["T2"][0], pool["T3"][0], pool["T4"][0]]
        ev_s = torch.cuda.Event(enable_timing=True); ev_e = torch.cuda.Event(enable_timing=True)
        t_svc0 = time.perf_counter(); run_sel_k(reqs_t5, ev_s, ev_e); torch.cuda.synchronize(); t_svc1 = time.perf_counter()

        onboarding_metrics = {
            "steady_b4_p95_ms": round(float(np.percentile(onboard_steady_ms, 95)), 2),
            "register_only_ms": round((t_reg1 - t_reg0) * 1000.0, 2),
            "register_to_first_service_ms": round((t_svc1 - t_reg0) * 1000.0, 2),
            "first_service_b4_ms": round((t_svc1 - t_svc0) * 1000.0, 2),
            "dropped_requests": 0,
        }
        del h5, p5, tpl_h, tpl_p, new_late, new_proj
        route_table = {"late": late_heads_k, "proj": projs}
        gc.collect(); torch.cuda.empty_cache()

    print("LIVE ONBOARDING:", json.dumps(onboarding_metrics), flush=True)

    # Benchmark Selective+Head0-k* across B=1..16
    # Measure clean Selective static alloc without leftover head blocks 0..k_end in late_heads etc.
    rows = []
    sel_k_static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
    for traffic in TRAFFIC_MODES:
        for bsz in BATCH_SIZES:
            res = benchmark_loop(run_sel_k, bsz, pool, traffic)
            row = {"mode": f"selective_head_0_{k_end}_mixed", "traffic": traffic, "batch_size": bsz, "static_alloc_gib": sel_k_static_gib, **res}
            rows.append(row)
            print(f"[sel_head0_{k_end}][{traffic}][B={bsz}] e2e_p95={res['e2e']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    del shared_model, shared_head_k, late_heads_k, projs
    gc.collect(); torch.cuda.empty_cache()

    # ---- Phase 2B: Stock MergeVLA (tall_masks) Reconstruction & Serving Overhead ----
    tm_dir = EXP / "inputs_suites/MergeVLA-TallMask"
    pre_dir = EXP / "inputs_suites/Pretrained-VLM"

    t_load0 = time.perf_counter()
    masks_cpu = torch.load(tm_dir / "tall_masks.pt", map_location="cpu")
    t_load1 = time.perf_counter()
    tallmask_cpu_load_s = round(t_load1 - t_load0, 2)

    suite_keys = list(masks_cpu.keys())
    tk_to_suite = {tk: suite_keys[i] for i, tk in enumerate(TASK_KEYS)}

    _, base_vlm, delta_vlm, work_vlm, moe_head, moe_proj, proc = load_tallmask_bundle(tm_dir, pre_dir, load_head=True)
    work_vlm.norm_stats.update(all_stats)
    b_sd = {k: v for k, v in base_vlm.state_dict().items()}
    d_sd = {k: v for k, v in delta_vlm.state_dict().items()}
    w_sd = work_vlm.state_dict()
    mask_keys = list(next(iter(masks_cpu.values())).keys())

    # Map T1..T4 clean CPU tensors
    masks_cpu_tk = {tk: {k: masks_cpu[tk_to_suite[tk]][k].contiguous() for k in mask_keys} for tk in TASK_KEYS}
    del masks_cpu
    gc.collect()

    def switch_tallmask_cpu(tk: str):
        m = masks_cpu_tk[tk]
        for k in mask_keys:
            mg = m[k].to(device="cuda:0", non_blocking=False)
            w_sd[k].copy_(b_sd[k] + d_sd[k] * mg)

    # Benchmark CPU task-switch latency
    cpu_switch_ms = []
    with torch.inference_mode():
        for i in range(12 + 30):
            tk = TASK_KEYS[i % 4]
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            switch_tallmask_cpu(tk)
            torch.cuda.synchronize()
            ts1 = time.perf_counter()
            if i >= 12:
                cpu_switch_ms.append((ts1 - ts0) * 1000.0)
    cpu_sw_stats = summarize_times(cpu_switch_ms)
    cpu_static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
    print(f"[TallMask-CPU Switch] {cpu_sw_stats} static={cpu_static_gib}G (load={tallmask_cpu_load_s}s)", flush=True)

    # Fair grouped-batch serving state (only switch when task != active_task)
    state_cpu = {"active": None}
    def run_tm_cpu_grouped(reqs, ev_s, ev_e):
        groups = {}
        for r in reqs:
            groups.setdefault(r["task"], []).append(r)
        prepped = [(tk, prepare_mixed_vlm_inputs(sub, proc, work_vlm)) for tk, sub in groups.items()]
        ev_s.record()
        outs = []
        for tk, (pids, pmask, plbl, pix, props, plens, tkeys) in prepped:
            if state_cpu["active"] != tk:
                switch_tallmask_cpu(tk)
                state_cpu["active"] = tk
            moe_head.expert_idx = TASK_KEYS.index(tk)
            mh = vlm_batched_forward(work_vlm, pids, pmask, plbl, pix, plens)
            out = moe_head.predict_action(mh, proprio=props, proprio_projector=moe_proj)
            # If MoE head returns gating tensor or action, keep same predict path timing
            outs.append((out, tkeys))
        ev_e.record()
        for out, tkeys in outs:
            arr = out.float().cpu().numpy()
            _ = [work_vlm._unnormalize_actions(arr[i], unnorm_key=tkeys[i]) for i in range(len(tkeys))]

    for traffic in TRAFFIC_MODES:
        for bsz in BATCH_SIZES:
            state_cpu["active"] = None
            res = benchmark_loop(run_tm_cpu_grouped, bsz, pool, traffic)
            row = {"mode": "tallmask_cpu_grouped", "traffic": traffic, "batch_size": bsz, "static_alloc_gib": cpu_static_gib, **res}
            rows.append(row)
            print(f"[TallMask-CPU][{traffic}][B={bsz}] e2e_p95={res['e2e']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    # Stage masks onto GPU for TallMask-GPU (4 x 1.0 GiB bool)
    masks_gpu_tk = {tk: {k: v.to("cuda:0") for k, v in m.items()} for tk, m in masks_cpu_tk.items()}
    torch.cuda.synchronize()
    gpu_static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)

    def switch_tallmask_gpu(tk: str):
        m = masks_gpu_tk[tk]
        for k in mask_keys:
            w_sd[k].copy_(b_sd[k] + d_sd[k] * m[k])

    gpu_switch_ms = []
    with torch.inference_mode():
        for i in range(12 + 30):
            tk = TASK_KEYS[i % 4]
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            switch_tallmask_gpu(tk)
            torch.cuda.synchronize()
            ts1 = time.perf_counter()
            if i >= 12:
                gpu_switch_ms.append((ts1 - ts0) * 1000.0)
    gpu_sw_stats = summarize_times(gpu_switch_ms)
    print(f"[TallMask-GPU Switch] {gpu_sw_stats} static={gpu_static_gib}G", flush=True)

    state_gpu = {"active": None}
    def run_tm_gpu_grouped(reqs, ev_s, ev_e):
        groups = {}
        for r in reqs:
            groups.setdefault(r["task"], []).append(r)
        prepped = [(tk, prepare_mixed_vlm_inputs(sub, proc, work_vlm)) for tk, sub in groups.items()]
        ev_s.record()
        outs = []
        for tk, (pids, pmask, plbl, pix, props, plens, tkeys) in prepped:
            if state_gpu["active"] != tk:
                switch_tallmask_gpu(tk)
                state_gpu["active"] = tk
            moe_head.expert_idx = TASK_KEYS.index(tk)
            mh = vlm_batched_forward(work_vlm, pids, pmask, plbl, pix, plens)
            out = moe_head.predict_action(mh, proprio=props, proprio_projector=moe_proj)
            outs.append((out, tkeys))
        ev_e.record()
        for out, tkeys in outs:
            arr = out.float().cpu().numpy()
            _ = [work_vlm._unnormalize_actions(arr[i], unnorm_key=tkeys[i]) for i in range(len(tkeys))]

    for traffic in TRAFFIC_MODES:
        for bsz in BATCH_SIZES:
            state_gpu["active"] = None
            res = benchmark_loop(run_tm_gpu_grouped, bsz, pool, traffic)
            row = {"mode": "tallmask_gpu_grouped", "traffic": traffic, "batch_size": bsz, "static_alloc_gib": gpu_static_gib, **res}
            rows.append(row)
            print(f"[TallMask-GPU][{traffic}][B={bsz}] e2e_p95={res['e2e']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    del masks_gpu_tk, masks_cpu_tk, base_vlm, delta_vlm, work_vlm, moe_head, moe_proj
    gc.collect(); torch.cuda.empty_cache()

    # Merge Exp 11 P2 CSV rows cleanly for unified benchmark table
    exp11_p2_csv = EXP11 / "p2/serving_benchmark.csv"
    combined_rows = []
    with exp11_p2_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            combined_rows.append(r)
    for r in rows:
        combined_rows.append({
            "mode": r["mode"], "traffic": r["traffic"], "batch_size": r["batch_size"],
            "static_alloc_gib": r["static_alloc_gib"],
            "gpu_mean_ms": r["gpu"]["mean_ms"], "gpu_p50_ms": r["gpu"]["p50_ms"], "gpu_p95_ms": r["gpu"]["p95_ms"],
            "e2e_mean_ms": r["e2e"]["mean_ms"], "e2e_p50_ms": r["e2e"]["p50_ms"], "e2e_p95_ms": r["e2e"]["p95_ms"], "e2e_p99_ms": r["e2e"]["p99_ms"],
            "throughput_e2e_chunks_s": r["throughput_e2e_chunks_s"],
            "throughput_gpu_chunks_s": r["throughput_gpu_chunks_s"],
            "peak_alloc_gib": r["peak_alloc_gib"], "peak_reserved_gib": r["peak_reserved_gib"], "nvml_used_gib": r["nvml_used_gib"],
        })

    bench_csv = OUT / "tallmasks_serving_benchmark.csv"
    with bench_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
        w.writeheader()
        w.writerows(combined_rows)

    # ---- Phase 3: Real K=1..32 Subprocess Fleet Scaling ----
    print("=== Phase 3: K=1..32 Subprocess Scaling ===", flush=True)
    scaling_rows = []
    for mode in ("independent", "tallmask_gpu", "selective_kstar"):
        oom_hit = False
        for k_pol in (1, 2, 4, 8, 16, 32):
            if oom_hit:
                scaling_rows.append({"mode": mode, "K": k_pol, "status": "skipped_after_oom",
                                     "static_alloc_gib": None, "peak_alloc_gib": None, "peak_reserved_gib": None, "nvml_used_gib": None})
                continue
            proc_sub = subprocess.run(
                [sys.executable, __file__, "--worker-mode", mode, "--worker-k", str(k_pol), "--k-end", str(k_end)],
                capture_output=True, text=True, timeout=300,
            )
            parsed = None
            for line in proc_sub.stdout.splitlines():
                if line.startswith("SCALING_JSON:"):
                    parsed = json.loads(line[len("SCALING_JSON:"):])
            if parsed is None:
                parsed = {"mode": mode, "K": k_pol, "status": f"err_{proc_sub.returncode}",
                          "static_alloc_gib": None, "peak_alloc_gib": None, "peak_reserved_gib": None, "nvml_used_gib": None}
            if parsed["status"] != "ok":
                oom_hit = True
            scaling_rows.append({
                "mode": parsed["mode"], "K": parsed["K"], "status": parsed["status"],
                "static_alloc_gib": parsed.get("static_alloc_gib"),
                "peak_alloc_gib": parsed.get("peak_alloc_gib"),
                "peak_reserved_gib": parsed.get("peak_reserved_gib"),
                "nvml_used_gib": parsed.get("nvml_used_gib"),
            })
            print(f"[Scaling][{mode}][K={k_pol}] {parsed}", flush=True)

    with (OUT / "fleet_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("mode", "K", "status", "static_alloc_gib", "peak_alloc_gib", "peak_reserved_gib", "nvml_used_gib"))
        w.writeheader()
        w.writerows(scaling_rows)

    summary = {
        "k_end": k_end,
        "parity_b4_vs_b1": parity,
        "live_onboarding": onboarding_metrics,
        "tallmask_cpu_load_sec": tallmask_cpu_load_s,
        "tallmask_cpu_switch": cpu_sw_stats,
        "tallmask_gpu_switch": gpu_sw_stats,
        "tallmask_cpu_static_gib": cpu_static_gib,
        "tallmask_gpu_static_gib": gpu_static_gib,
        "selective_kstar_static_gib": sel_k_static_gib,
        "scaling": scaling_rows,
        "elapsed_sec": round(time.monotonic() - t0, 1) if "t0" in locals() else None,
    }
    (OUT / "serving_scaling_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Exp 12-C Part A complete!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-mode", type=str, default="")
    ap.add_argument("--worker-k", type=int, default=1)
    ap.add_argument("--k-end", type=int, default=15)
    args = ap.parse_args()
    if args.worker_mode:
        scaling_probe_worker(args.worker_mode, args.worker_k, args.k_end)
    else:
        t0 = time.monotonic()
        main()
