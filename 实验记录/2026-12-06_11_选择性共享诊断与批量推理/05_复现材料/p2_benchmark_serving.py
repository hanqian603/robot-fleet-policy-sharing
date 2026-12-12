"""P2: Single-GPU multi-policy serving benchmark (resident sequential, resident grouped, shared grouped, and mixed-task batch)."""
import csv
import gc
import json
import math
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
EXP = ROOT / "selective-sharing-20261206"
DEMOS_ROOT = ROOT / "shared-experts-20261204/demos"

sys.path.insert(0, str(ROOT))
from experiments.robot.openvla_utils import center_crop_image, normalize_proprio
from prismatic.vla.constants import ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK, NUM_TOKENS
from qualify_experts import public_policy
from stations import LAYOUTS, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
BATCH_SIZES = (1, 2, 4, 8, 16)
TRAFFIC_MODES = ("balanced", "skewed")
WARMUP_ITERS = 12
MEASURE_ITERS = 50


def clean_sd(sd, dev):
    return {(k[7:] if k.startswith("module.") else k): v.to(device=dev, dtype=torch.bfloat16) for k, v in sd.items()}


def get_nvml_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()
        return max(float(x) for x in out)
    except Exception:
        return None


def load_real_requests(per_task: int = 16):
    """Load real dual-camera observations, proprio, and language prompts from Exp 10 demos."""
    rng = np.random.default_rng(20261206)
    pool = {}
    for tidx, key in enumerate(TASK_KEYS):
        task, _ = get_task(tidx)
        lang = task.language.lower()
        prompt = f"In: What action should the robot take to {lang}?\nOut:"
        samples = []
        for layout in LAYOUTS:
            paths = sorted((DEMOS_ROOT / layout / key).glob("teacher-*.h5"))
            for i in range(per_task // 2):
                p = paths[i % len(paths)]
                with h5py.File(p, "r") as ep:
                    t = int(rng.integers(0, ep["action"].shape[0]))
                    samples.append({
                        "task": key,
                        "prompt": prompt,
                        "front": ep["front"][t].copy(),
                        "wrist": ep["wrist"][t].copy(),
                        "proprio": ep["proprio"][t].copy(),
                    })
        pool[key] = samples
    return pool


def build_batch_schedule(pool, batch_size: int, traffic: str, step: int):
    reqs = []
    if traffic == "balanced":
        for i in range(batch_size):
            tk = TASK_KEYS[(step * batch_size + i) % 4]
            s = pool[tk][(step * batch_size + i) % len(pool[tk])]
            reqs.append(s)
    else:
        # Skewed 70/10/10/10 pattern (10-slot cycle: 7 T1, 1 T2, 1 T3, 1 T4)
        pattern = ("T1", "T1", "T1", "T2", "T1", "T1", "T3", "T1", "T1", "T4")
        for i in range(batch_size):
            tk = pattern[(step * batch_size + i) % len(pattern)]
            s = pool[tk][(step * batch_size + i) % len(pool[tk])]
            reqs.append(s)
    return reqs


def prepare_mixed_vlm_inputs(reqs, processor, model, center_crop: bool, device="cuda:0"):
    """Preprocess images/prompts/proprios for a mixed-task batch, handling variable prompt lengths."""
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
        pix = torch.cat([inp["pixel_values"], winp["pixel_values"]], dim=1)  # (1, 12, 224, 224)
        raw_ids = inp["input_ids"]
        raw_mask = inp["attention_mask"]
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

    pixel_values = torch.stack(pix_list, dim=0).to(device=device, dtype=torch.bfloat16)
    padded_ids = padded_ids.to(device=device)
    padded_mask = padded_mask.to(device=device)
    padded_lbl = padded_lbl.to(device=device)
    proprios = torch.tensor(np.stack(prop_list, axis=0), device=device, dtype=torch.bfloat16)
    return padded_ids, padded_mask, padded_lbl, pixel_values, proprios, prompt_lens, tkeys


def vlm_batched_forward(model, padded_ids, padded_mask, padded_lbl, pixel_values, prompt_lens):
    """Run a single batched VLM forward pass supporting variable prompt lengths across tasks."""
    input_embeddings = model.get_input_embeddings()(padded_ids)
    all_actions_mask = model._process_action_masks(padded_lbl)
    projected_patch_embeddings = model._process_vision_features(pixel_values, None, use_film=False)
    num_patches = model.vision_backbone.get_num_patches() * model.vision_backbone.get_num_images_in_input()

    bsz = input_embeddings.shape[0]
    aq = model.action_queries.weight.unsqueeze(0).expand(bsz, -1, -1)
    input_embeddings = model._replace_input_embeddings(input_embeddings, all_actions_mask, aq)
    multimodal_embeddings, multimodal_attention_mask = model._build_multimodal_attention(
        input_embeddings, projected_patch_embeddings, padded_mask
    )
    lm_out = model.language_model(
        input_ids=None,
        attention_mask=multimodal_attention_mask,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=multimodal_embeddings,
        labels=None,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=True,
        return_dict=True,
    )
    # Extract (B, n_layers, NUM_PATCHES + NUM_TOKENS, hidden_dim) accounting for each sample's prompt_len
    n_layers = len(lm_out.hidden_states)
    hidden_dim = lm_out.hidden_states[0].shape[-1]
    all_layers = torch.stack(lm_out.hidden_states, dim=1)  # (B, L, seq_len, D)
    task_hidden = all_layers[:, :, :num_patches, :]  # (B, L, num_patches, D)
    if len(set(prompt_lens)) == 1:
        p0 = prompt_lens[0]
        act_hidden = all_layers[:, :, num_patches + p0 : num_patches + p0 + NUM_TOKENS, :]
    else:
        act_slices = [
            all_layers[i : i + 1, :, num_patches + pl : num_patches + pl + NUM_TOKENS, :]
            for i, pl in enumerate(prompt_lens)
        ]
        act_hidden = torch.cat(act_slices, dim=0)
    multi_layer_hidden = torch.cat((task_hidden, act_hidden), dim=2).to(torch.bfloat16)
    return multi_layer_hidden


def run_heads_grouped(multi_h, proprios, tkeys, heads, projectors, model, num_patches):
    """Dispatch VLM hidden states to per-task heads (grouped by task inside batch)."""
    bsz = len(tkeys)
    norm_actions = torch.empty((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM), device=multi_h.device, dtype=torch.float32)
    for tk in TASK_KEYS:
        idx = [i for i, k in enumerate(tkeys) if k == tk]
        if not idx:
            continue
        idx_t = torch.tensor(idx, device=multi_h.device, dtype=torch.long)
        out = heads[tk].predict_action(
            multi_h.index_select(0, idx_t),
            proprio=proprios.index_select(0, idx_t),
            proprio_projector=projectors[tk],
        )
        norm_actions.index_copy_(0, idx_t, out.float())
    norm_np = norm_actions.cpu().numpy()
    return [model._unnormalize_actions(norm_np[i], unnorm_key=tkeys[i]) for i in range(bsz)]


def run_selective_head_batched(multi_h, proprios, tkeys, shared_early_head, late_heads, projectors, model, num_patches):
    """Run shared early action head (blocks 0..15) as ONE batch across tasks, then dispatch blocks 16..23 + ln2/fc2."""
    bsz = len(tkeys)
    # 1. Per-task proprio projector (tiny 0.81M each)
    p_feats = torch.empty((bsz, 1, model.llm_dim), device=multi_h.device, dtype=torch.bfloat16)
    for tk in TASK_KEYS:
        idx = [i for i, k in enumerate(tkeys) if k == tk]
        if not idx:
            continue
        idx_t = torch.tensor(idx, device=multi_h.device, dtype=torch.long)
        pf = projectors[tk](proprios.index_select(0, idx_t)).unsqueeze(1)
        p_feats.index_copy_(0, idx_t, pf)

    # 2. Batched shared early action head (layer_norm1, fc1, relu, blocks 0..15)
    h_t = multi_h[:, :, :num_patches, :]
    h_a = multi_h[:, :, num_patches:, :]
    x = torch.zeros((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM * model.llm_dim), device=multi_h.device, dtype=torch.bfloat16)
    x = shared_early_head.layer_norm1(x)
    x = shared_early_head.fc1(x)
    x = shared_early_head.relu(x)
    for i in range(16):
        x = shared_early_head.mlp_resnet_blocks[i](x, h_t=h_t[:, i + 1, :], h_a=h_a[:, i + 1, :], p=p_feats)

    # 3. Per-task final 8 blocks (16..23) + layer_norm2 + fc2
    norm_actions = torch.empty((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM), device=multi_h.device, dtype=torch.float32)
    for tk in TASK_KEYS:
        idx = [i for i, k in enumerate(tkeys) if k == tk]
        if not idx:
            continue
        idx_t = torch.tensor(idx, device=multi_h.device, dtype=torch.long)
        xt = x.index_select(0, idx_t)
        ht_t = h_t.index_select(0, idx_t)
        ha_t = h_a.index_select(0, idx_t)
        pt_t = p_feats.index_select(0, idx_t)
        tail = late_heads[tk]
        for j, blk in enumerate(tail["blocks"]):
            layer_idx = 16 + j + 1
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
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            t_e2e_0 = time.perf_counter()
            fn(reqs, ev_start, ev_end)
            torch.cuda.synchronize()
            t_e2e_1 = time.perf_counter()
            if step >= WARMUP_ITERS:
                gpu_ms.append(ev_start.elapsed_time(ev_end))
                e2e_ms.append((t_e2e_1 - t_e2e_0) * 1000.0)
    g = summarize_times(gpu_ms)
    e = summarize_times(e2e_ms)
    return {
        "gpu": g,
        "e2e": e,
        "throughput_e2e_chunks_s": round(batch_size / (e["mean_ms"] / 1000.0), 2),
        "throughput_gpu_chunks_s": round(batch_size / (g["mean_ms"] / 1000.0), 2),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 4),
        "nvml_used_gib": round((get_nvml_used_mib() or 0.0) / 1024.0, 4),
    }


def main():
    t0 = time.monotonic()
    pool = load_real_requests(per_task=16)

    # ---- Phase 1: Load Shared Architecture & Verify Numerical Parity (B=4 mixed vs B=1 native) ----
    goal_dir = EXP / "inputs/goal"
    # Merge norm_stats from T1..T4 into shared Goal model
    all_stats = {}
    for tk in TASK_KEYS:
        all_stats.update(json.loads((EXP / "inputs" / tk / "dataset_statistics.json").read_text()))

    cfg, shared_model, shared_early_head_full, _, processor = public_policy(goal_dir, "libero_goal", horizon=8, center_crop=True)
    shared_model.norm_stats.update(all_stats)
    shared_model.eval()
    shared_early_head_full.eval()
    num_patches = shared_early_head_full.num_task_tokens

    heads, projectors, late_heads = {}, {}, {}
    for tk in TASK_KEYS:
        c = copy(cfg)
        c.pretrained_checkpoint = str((EXP / "inputs" / tk).resolve())
        _, _, h, p, _ = public_policy(EXP / "inputs" / tk, tk, horizon=8, center_crop=True)
        # Keep only head + projector (discard temporary VLM right after)
        heads[tk] = h.eval()
        projectors[tk] = p.eval()
        late_heads[tk] = {
            "blocks": nn.ModuleList([h.model.mlp_resnet_blocks[i] for i in range(16, 24)]).eval(),
            "ln2": h.model.layer_norm2.eval(),
            "fc2": h.model.fc2.eval(),
        }
        del _
    gc.collect()
    torch.cuda.empty_cache()

    # Run B=4 parity check against B=1 native predict_action on the shared Goal VLM
    parity_reqs = [pool[tk][0] for tk in TASK_KEYS]
    b1_ref = []
    with torch.inference_mode():
        for r in parity_reqs:
            tk = r["task"]
            p_im = center_crop_image(Image.fromarray(r["front"]).convert("RGB"))
            w_im = center_crop_image(Image.fromarray(r["wrist"]).convert("RGB"))
            inp = processor(r["prompt"], p_im).to("cuda:0", dtype=torch.bfloat16)
            winp = processor(r["prompt"], w_im).to("cuda:0", dtype=torch.bfloat16)
            inp["pixel_values"] = torch.cat([inp["pixel_values"], winp["pixel_values"]], dim=1)
            norm_p = normalize_proprio(r["proprio"].copy(), shared_model.norm_stats[tk]["proprio"])
            act, _ = shared_model.predict_action(
                **inp, unnorm_key=tk, do_sample=False, proprio=norm_p,
                proprio_projector=projectors[tk], action_head=heads[tk],
            )
            b1_ref.append(act)

        pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs(parity_reqs, processor, shared_model, True)
        mh = vlm_batched_forward(shared_model, pids, pmask, plbl, pix, plens)
        b4_shared = run_heads_grouped(mh, props, tkeys, heads, projectors, shared_model, num_patches)
        b4_selective = run_selective_head_batched(mh, props, tkeys, shared_early_head_full.model, late_heads, projectors, shared_model, num_patches)

    parity = {"shared_vlm_mixed_batch": {}, "selective_head_0_15_mixed_batch": {}}
    for i, tk in enumerate(TASK_KEYS):
        for name, pred in (("shared_vlm_mixed_batch", b4_shared[i]), ("selective_head_0_15_mixed_batch", b4_selective[i])):
            d6 = np.abs(pred[:, :6] - b1_ref[i][:, :6])
            flips = int(((pred[:, 6] > 0.5) != (b1_ref[i][:, 6] > 0.5)).sum())
            parity[name][tk] = {
                "motion_max_abs": round(float(d6.max()), 6),
                "motion_mae": round(float(d6.mean()), 6),
                "gripper_flips": flips,
            }
            if name == "shared_vlm_mixed_batch":
                assert flips == 0, f"Gripper flip in mixed batch parity for {tk}!"
    (EXP / "p2/parity_check.json").write_text(json.dumps(parity, indent=2) + "\n")
    print("PARITY CHECK:", json.dumps(parity, indent=2), flush=True)

    # ---- Phase 2: Benchmark Shared-VLM Modes (measure clean ~3.53 GiB static footprint) ----
    del shared_early_head_full
    gc.collect()
    torch.cuda.empty_cache()
    shared_static_alloc_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
    print(f"Shared-VLM + 4 Heads static allocated: {shared_static_alloc_gib} GiB", flush=True)

    rows = []

    def run_shared_grouped(reqs, ev_start, ev_end):
        groups = {}
        for idx, r in enumerate(reqs):
            groups.setdefault(r["task"], []).append(r)
        prepped = [
            prepare_mixed_vlm_inputs(sub_reqs, processor, shared_model, True)
            for sub_reqs in groups.values()
        ]
        ev_start.record()
        outs = []
        for pids, pmask, plbl, pix, props, plens, tkeys in prepped:
            mh = vlm_batched_forward(shared_model, pids, pmask, plbl, pix, plens)
            tk = tkeys[0]
            out = heads[tk].predict_action(mh, proprio=props, proprio_projector=projectors[tk])
            outs.append((out, tkeys))
        ev_end.record()
        for out, tkeys in outs:
            arr = out.float().cpu().numpy()
            _ = [shared_model._unnormalize_actions(arr[i], unnorm_key=tkeys[i]) for i in range(len(tkeys))]

    def run_shared_mixed(reqs, ev_start, ev_end):
        pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs(reqs, processor, shared_model, True)
        ev_start.record()
        mh = vlm_batched_forward(shared_model, pids, pmask, plbl, pix, plens)
        bsz = len(tkeys)
        norm_actions = torch.empty((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM), device=mh.device, dtype=torch.float32)
        for tk in TASK_KEYS:
            idx = [i for i, k in enumerate(tkeys) if k == tk]
            if not idx:
                continue
            idx_t = torch.tensor(idx, device=mh.device, dtype=torch.long)
            out = heads[tk].predict_action(mh.index_select(0, idx_t), proprio=props.index_select(0, idx_t), proprio_projector=projectors[tk])
            norm_actions.index_copy_(0, idx_t, out.float())
        ev_end.record()
        norm_np = norm_actions.cpu().numpy()
        _ = [shared_model._unnormalize_actions(norm_np[i], unnorm_key=tkeys[i]) for i in range(bsz)]

    for mode_name, fn in (("shared_vlm_grouped", run_shared_grouped), ("shared_vlm_mixed_batch", run_shared_mixed)):
        for traffic in TRAFFIC_MODES:
            for bsz in BATCH_SIZES:
                res = benchmark_loop(fn, bsz, pool, traffic)
                row = {"mode": mode_name, "traffic": traffic, "batch_size": bsz,
                       "static_alloc_gib": shared_static_alloc_gib, **res}
                rows.append(row)
                print(f"[{mode_name}][{traffic}][B={bsz}] e2e_p95={res['e2e']['p95_ms']}ms "
                      f"gpu_p95={res['gpu']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    # ---- Phase 2b: Benchmark Selective Shared (VLM + Head blocks 0..15, ~2.92 GiB static footprint) ----
    # Load Goal early head and delete full per-task heads so static memory reflects true ~2.92 GiB footprint
    del heads
    gc.collect()
    torch.cuda.empty_cache()
    _, _, shared_early_head_full, _, _ = public_policy(goal_dir, "libero_goal", horizon=8, center_crop=True)
    shared_early_head_full.eval()
    # Prune late blocks (16..23, ln2, fc2) from shared early head so static memory reflects true ~2.92 GiB footprint
    shared_early_head_full.model.mlp_resnet_blocks = shared_early_head_full.model.mlp_resnet_blocks[:16]
    del shared_early_head_full.model.layer_norm2, shared_early_head_full.model.fc2
    gc.collect()
    torch.cuda.empty_cache()
    selective_static_alloc_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
    print(f"Selective Shared (VLM + Head 0..15 + 4 Late Heads) static allocated: {selective_static_alloc_gib} GiB", flush=True)

    def run_selective_mixed(reqs, ev_start, ev_end):
        pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs(reqs, processor, shared_model, True)
        ev_start.record()
        mh = vlm_batched_forward(shared_model, pids, pmask, plbl, pix, plens)
        bsz = len(tkeys)
        p_feats = torch.empty((bsz, 1, shared_model.llm_dim), device=mh.device, dtype=torch.bfloat16)
        for tk in TASK_KEYS:
            idx = [i for i, k in enumerate(tkeys) if k == tk]
            if not idx:
                continue
            idx_t = torch.tensor(idx, device=mh.device, dtype=torch.long)
            p_feats.index_copy_(0, idx_t, projectors[tk](props.index_select(0, idx_t)).unsqueeze(1))
        h_t = mh[:, :, :num_patches, :]
        h_a = mh[:, :, num_patches:, :]
        x = torch.zeros((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM * shared_model.llm_dim), device=mh.device, dtype=torch.bfloat16)
        em = shared_early_head_full.model
        x = em.relu(em.fc1(em.layer_norm1(x)))
        for i in range(16):
            x = em.mlp_resnet_blocks[i](x, h_t=h_t[:, i + 1, :], h_a=h_a[:, i + 1, :], p=p_feats)
        norm_actions = torch.empty((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM), device=mh.device, dtype=torch.float32)
        for tk in TASK_KEYS:
            idx = [i for i, k in enumerate(tkeys) if k == tk]
            if not idx:
                continue
            idx_t = torch.tensor(idx, device=mh.device, dtype=torch.long)
            xt = x.index_select(0, idx_t)
            ht_t, ha_t, pt_t = h_t.index_select(0, idx_t), h_a.index_select(0, idx_t), p_feats.index_select(0, idx_t)
            tail = late_heads[tk]
            for j, blk in enumerate(tail["blocks"]):
                xt = blk(xt, h_t=ht_t[:, 17 + j, :], h_a=ha_t[:, 17 + j, :], p=pt_t)
            norm_actions.index_copy_(0, idx_t, tail["fc2"](tail["ln2"](xt)).float())
        ev_end.record()
        norm_np = norm_actions.cpu().numpy()
        _ = [shared_model._unnormalize_actions(norm_np[i], unnorm_key=tkeys[i]) for i in range(bsz)]

    for traffic in TRAFFIC_MODES:
        for bsz in BATCH_SIZES:
            res = benchmark_loop(run_selective_mixed, bsz, pool, traffic)
            row = {"mode": "selective_shared_head_0_15_mixed_batch", "traffic": traffic, "batch_size": bsz,
                   "static_alloc_gib": selective_static_alloc_gib, **res}
            rows.append(row)
            print(f"[selective_shared_head_0_15_mixed_batch][{traffic}][B={bsz}] e2e_p95={res['e2e']['p95_ms']}ms "
                  f"gpu_p95={res['gpu']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    # Free shared models before loading 4 full independent specialists concurrently!
    del shared_model, shared_early_head_full, projectors, late_heads
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Phase 3: Load ALL 4 Independent Specialists Resident Simultaneously (Fair Multi-Model Baseline) ----
    ind_policies = {}
    for tk in TASK_KEYS:
        ind_policies[tk] = public_policy(EXP / "inputs" / tk, tk, horizon=8, center_crop=True)
        _, m, h, p, _ = ind_policies[tk]
        m.eval(); h.eval(); p.eval()
    ind_static_alloc_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
    print(f"4 Resident Independent Specialists static allocated: {ind_static_alloc_gib} GiB", flush=True)

    def run_ind_seq(reqs, ev_start, ev_end):
        prepped = [
            (r["task"], ind_policies[r["task"]], prepare_mixed_vlm_inputs([r], ind_policies[r["task"]][4], ind_policies[r["task"]][1], True))
            for r in reqs
        ]
        ev_start.record()
        outs = []
        for tk, (_, m_t, h_t, p_t, _), (pids, pmask, plbl, pix, props, plens, _) in prepped:
            mh = vlm_batched_forward(m_t, pids, pmask, plbl, pix, plens)
            outs.append((m_t, tk, h_t.predict_action(mh, proprio=props, proprio_projector=p_t)))
        ev_end.record()
        for m_t, tk, out in outs:
            _ = m_t._unnormalize_actions(out.float().cpu().numpy()[0], unnorm_key=tk)

    def run_ind_grouped(reqs, ev_start, ev_end):
        groups = {}
        for idx, r in enumerate(reqs):
            groups.setdefault(r["task"], []).append(r)
        prepped = [
            (tk, ind_policies[tk], prepare_mixed_vlm_inputs(sub_reqs, ind_policies[tk][4], ind_policies[tk][1], True))
            for tk, sub_reqs in groups.items()
        ]
        ev_start.record()
        outs = []
        for tk, (_, m_t, h_t, p_t, _), (pids, pmask, plbl, pix, props, plens, tkeys) in prepped:
            mh = vlm_batched_forward(m_t, pids, pmask, plbl, pix, plens)
            outs.append((m_t, tk, len(tkeys), h_t.predict_action(mh, proprio=props, proprio_projector=p_t)))
        ev_end.record()
        for m_t, tk, n_sub, out in outs:
            arr = out.float().cpu().numpy()
            _ = [m_t._unnormalize_actions(arr[i], unnorm_key=tk) for i in range(n_sub)]

    for mode_name, fn in (("4_experts_resident_seq", run_ind_seq), ("4_experts_resident_grouped", run_ind_grouped)):
        for traffic in TRAFFIC_MODES:
            for bsz in BATCH_SIZES:
                res = benchmark_loop(fn, bsz, pool, traffic)
                row = {"mode": mode_name, "traffic": traffic, "batch_size": bsz,
                       "static_alloc_gib": ind_static_alloc_gib, **res}
                rows.append(row)
                print(f"[{mode_name}][{traffic}][B={bsz}] e2e_p95={res['e2e']['p95_ms']}ms "
                      f"tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    # Save flat CSV + full JSON summary
    csv_path = EXP / "p2/serving_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=(
            "mode", "traffic", "batch_size", "static_alloc_gib",
            "gpu_mean_ms", "gpu_p50_ms", "gpu_p95_ms", "gpu_p99_ms",
            "e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms",
            "throughput_e2e_chunks_s", "throughput_gpu_chunks_s",
            "peak_alloc_gib", "peak_reserved_gib", "nvml_used_gib",
        ))
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "mode": r["mode"], "traffic": r["traffic"], "batch_size": r["batch_size"],
                "static_alloc_gib": r["static_alloc_gib"],
                "gpu_mean_ms": r["gpu"]["mean_ms"], "gpu_p50_ms": r["gpu"]["p50_ms"],
                "gpu_p95_ms": r["gpu"]["p95_ms"], "gpu_p99_ms": r["gpu"]["p99_ms"],
                "e2e_mean_ms": r["e2e"]["mean_ms"], "e2e_p50_ms": r["e2e"]["p50_ms"],
                "e2e_p95_ms": r["e2e"]["p95_ms"], "e2e_p99_ms": r["e2e"]["p99_ms"],
                "throughput_e2e_chunks_s": r["throughput_e2e_chunks_s"],
                "throughput_gpu_chunks_s": r["throughput_gpu_chunks_s"],
                "peak_alloc_gib": r["peak_alloc_gib"],
                "peak_reserved_gib": r["peak_reserved_gib"],
                "nvml_used_gib": r["nvml_used_gib"],
            })

    summary = {
        "gpu_name": torch.cuda.get_device_name(0),
        "warmup_iters": WARMUP_ITERS,
        "measure_iters": MEASURE_ITERS,
        "shared_static_alloc_gib": shared_static_alloc_gib,
        "selective_static_alloc_gib": selective_static_alloc_gib,
        "ind_4_static_alloc_gib": ind_static_alloc_gib,
        "parity": parity,
        "rows": rows,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (EXP / "p2/serving_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"P2 COMPLETE in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
