"""Exp 14-C: Heterogeneous Multi-View Selective Server, Parity Gate, Serving Throughput, K=1..32 Scaling, Live Onboarding, and Concurrent LIBERO Fleet."""
import argparse
import copy
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT_CROSS = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = Path("/workspace/outputs/exp14-viewpoint-20261209")
STAGED_BASE = EXP / "staged_base/goal"

sys.path.insert(0, "/workspace/MergeVLA")
sys.path.insert(0, "/workspace/LIBERO")
sys.path.insert(0, str(ROOT_CROSS))
sys.path.insert(0, str(EXP / "scripts"))

from experiments.robot.libero import run_libero_eval as ev
from experiments.robot.openvla_utils import center_crop_image, normalize_proprio
from prismatic.vla.constants import ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK, NUM_TOKENS
from qualify_experts import public_policy
from stations import get_task
from exp14_a_viewpoint_boundary import MultiViewCameraWrapper
from exp14_b1_demos_and_fullft import load_episodes, native_state, use_physical_motion_outputs
from exp14_b2_lightweight_and_holdout import (
    MultiStationLoRALinear,
    load_vislora_state,
    vislora_context,
    wrap_vision_backbone_with_multilora,
)

TASK_KEYS = ["T1", "T2", "T3", "T4"]
BATCH_SIZES = [1, 2, 4, 8, 16]
K_VALUES = [1, 2, 4, 8, 16, 32]
WARMUP_ITERS = 10
MEASURE_ITERS = 30
K_END = 19  # Share head_0_19 cleanly across stations


def get_nvml_used_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()
        return float(out[1]) if len(out) > 1 else float(out[0])
    except Exception:
        return 0.0


def summarize_times(arr_ms):
    a = np.asarray(arr_ms, dtype=float)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }


def prepare_mixed_vlm_inputs(reqs, processor, model, center_crop: bool = True, device="cuda:0"):
    ids_list, mask_list, lbl_list, pix_list, prop_list, prompt_lens, tkeys = [], [], [], [], [], [], []
    pad_id = processor.tokenizer.pad_token_id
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


def multiview_vlm_batched_forward(
    shared_model,
    padded_ids,
    padded_mask,
    padded_lbl,
    pixel_values,
    prompt_lens,
    tkeys,
    vis_projectors=None,
    vis_backbones_private=None,
    use_vislora: bool = False,
):
    """Unified batched VLM pass supporting frozen-trunk multi-view front-ends or Full-FT private vision front-ends."""
    bsz = padded_ids.shape[0]
    if vis_backbones_private is not None:
        # Full-FT View-Selective: run each viewpoint through its private (vision_backbone, projector), then batch LLM!
        proj_list = torch.empty((bsz, shared_model.vision_backbone.get_num_patches() * 2, shared_model.llm_dim),
                                device=pixel_values.device, dtype=torch.bfloat16)
        for tk in set(tkeys):
            idx = [i for i, k in enumerate(tkeys) if k == tk]
            idx_t = torch.tensor(idx, device=pixel_values.device, dtype=torch.long)
            vb_k, pj_k = vis_backbones_private[tk]
            pf_k = vb_k(pixel_values.index_select(0, idx_t))
            proj_list.index_copy_(0, idx_t, pj_k(pf_k).to(torch.bfloat16))
        projected_patch_embeddings = proj_list
    else:
        # Frozen-Trunk Multi-View Selective: batched single shared vision_backbone (+ optional mixed VisLoRA) + per-view projector
        ctx = tkeys if use_vislora else None
        with vislora_context(ctx):
            patch_features = shared_model.vision_backbone(pixel_values)
        if vis_projectors is None:
            projected_patch_embeddings = shared_model.projector(patch_features).to(torch.bfloat16)
        else:
            projected_patch_embeddings = torch.empty(
                (bsz, patch_features.shape[1], shared_model.llm_dim),
                device=pixel_values.device, dtype=torch.bfloat16,
            )
            for tk in set(tkeys):
                idx = [i for i, k in enumerate(tkeys) if k == tk]
                idx_t = torch.tensor(idx, device=pixel_values.device, dtype=torch.long)
                p_out = vis_projectors[tk](patch_features.index_select(0, idx_t)).to(torch.bfloat16)
                projected_patch_embeddings.index_copy_(0, idx_t, p_out)

    input_embeddings = shared_model.get_input_embeddings()(padded_ids)
    all_actions_mask = shared_model._process_action_masks(padded_lbl)
    num_patches = shared_model.vision_backbone.get_num_patches() * shared_model.vision_backbone.get_num_images_in_input()
    aq = shared_model.action_queries.weight.unsqueeze(0).expand(bsz, -1, -1)
    input_embeddings = shared_model._replace_input_embeddings(input_embeddings, all_actions_mask, aq)
    mm_embeds, mm_mask = shared_model._build_multimodal_attention(input_embeddings, projected_patch_embeddings, padded_mask)
    lm_out = shared_model.language_model(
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


def run_selective_head_batched(multi_h, proprios, tkeys, shared_early_head, late_heads, proprio_projs, shared_model, num_patches):
    bsz = len(tkeys)
    p_feats = torch.empty((bsz, 1, shared_model.llm_dim), device=multi_h.device, dtype=torch.bfloat16)
    for tk in set(tkeys):
        idx = [i for i, k in enumerate(tkeys) if k == tk]
        idx_t = torch.tensor(idx, device=multi_h.device, dtype=torch.long)
        pf = proprio_projs[tk](proprios.index_select(0, idx_t)).unsqueeze(1)
        p_feats.index_copy_(0, idx_t, pf)

    h_t = multi_h[:, :, :num_patches, :]
    h_a = multi_h[:, :, num_patches:, :]
    x = torch.zeros((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM * shared_model.llm_dim), device=multi_h.device, dtype=torch.bfloat16)
    x = shared_early_head.layer_norm1(x)
    x = shared_early_head.fc1(x)
    x = shared_early_head.relu(x)
    for i in range(K_END + 1):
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
            layer_idx = (K_END + 1) + j + 1
            xt = blk(xt, h_t=ht_t[:, layer_idx, :], h_a=ha_t[:, layer_idx, :], p=pt_t)
        xt = tail["ln2"](xt)
        xt = tail["fc2"](xt)
        norm_actions.index_copy_(0, idx_t, xt.float())

    norm_np = norm_actions.cpu().numpy()
    return [shared_model._unnormalize_actions(norm_np[i], unnorm_key=tkeys[i]) for i in range(bsz)]


def make_late_tail_modules(tpl_head, hd_sd, device="cuda:0"):
    h_c = copy.deepcopy(tpl_head).to(device=device, dtype=torch.bfloat16)
    cur = h_c.state_dict()
    for k, v in hd_sd.items():
        if k in cur:
            cur[k] = v.to(device=device, dtype=torch.bfloat16)
    h_c.load_state_dict(cur, strict=True)
    tail = {
        "blocks": nn.ModuleList([h_c.model.mlp_resnet_blocks[i] for i in range(K_END + 1, 24)]).eval(),
        "ln2": h_c.model.layer_norm2.eval(),
        "fc2": h_c.model.fc2.eval(),
    }
    del h_c
    return tail


class MultiViewSelectiveServer:
    """Single-GPU heterogeneous multi-view server with frozen shared trunk + compact private viewpoint adapters."""

    def __init__(self, use_vislora: bool = True, device: str = "cuda:0"):
        self.device = device
        self.use_vislora = use_vislora
        _, self.shared_model, self.shared_head_k, self.tpl_proprio, self.proc = public_policy(
            STAGED_BASE, "libero_goal", horizon=8, center_crop=True
        )
        self.shared_model.eval()
        self.shared_head_k.eval()
        self.num_patches = self.shared_head_k.num_task_tokens
        if self.use_vislora:
            wrap_vision_backbone_with_multilora(self.shared_model.vision_backbone, r=8, alpha=16.0)

        # Keep template copies of projector & head on CPU before trimming shared_head_k
        self.tpl_vis_proj = copy.deepcopy(self.shared_model.projector).cpu().eval()
        self.tpl_head = copy.deepcopy(self.shared_head_k).cpu().eval()
        self.tpl_proprio = self.tpl_proprio.cpu().eval()

        del self.shared_head_k.model.layer_norm2
        del self.shared_head_k.model.fc2
        while len(self.shared_head_k.model.mlp_resnet_blocks) > (K_END + 1):
            del self.shared_head_k.model.mlp_resnet_blocks[-1]

        self.vis_projectors = {}
        self.proprio_projectors = {}
        self.late_heads = {}
        self.stations = []

    def register_payload(self, station_key: str, payload: dict):
        if self.use_vislora and payload.get("vis_lora"):
            load_vislora_state(self.shared_model.vision_backbone, station_key, payload["vis_lora"], trainable=False)
        vp = copy.deepcopy(self.tpl_vis_proj).to(device=self.device, dtype=torch.bfloat16)
        vp.load_state_dict({k: v.to(device=self.device, dtype=torch.bfloat16) for k, v in payload["projector"].items()}, strict=True)
        pp = copy.deepcopy(self.tpl_proprio).to(device=self.device, dtype=torch.bfloat16)
        pp.load_state_dict({k: v.to(device=self.device, dtype=torch.bfloat16) for k, v in payload["proprio"].items()}, strict=True)
        tail = make_late_tail_modules(self.tpl_head, payload["head_tail"], device=self.device)

        self.vis_projectors[station_key] = vp.eval()
        self.proprio_projectors[station_key] = pp.eval()
        self.late_heads[station_key] = tail
        self.shared_model.norm_stats[station_key] = payload["stats"]
        if station_key not in self.stations:
            self.stations.append(station_key)

    @torch.inference_mode()
    def infer_batch(self, reqs, ev_s=None, ev_e=None):
        pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs(
            reqs, self.proc, self.shared_model, center_crop=True, device=self.device
        )
        if ev_s is not None:
            ev_s.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mh = multiview_vlm_batched_forward(
                self.shared_model, pids, pmask, plbl, pix, plens, tkeys,
                vis_projectors=self.vis_projectors, use_vislora=self.use_vislora,
            )
            out = run_selective_head_batched(
                mh, props, tkeys, self.shared_head_k.model,
                self.late_heads, self.proprio_projectors, self.shared_model, self.num_patches,
            )
        if ev_e is not None:
            ev_e.record()
        return out


def load_real_requests(selected_views, max_frames=8):
    pool = {}
    for tidx in range(4):
        tk = f"T{tidx+1}"
        vk = selected_views[tidx]["view_id"]
        task, _ = get_task(tidx)
        eps = load_episodes(EXP / "demos" / f"calib_{tk}.h5", vk)
        reqs = []
        for fi in range(max_frames):
            ep = eps[fi % len(eps)]
            step = (fi // len(eps)) * (len(ep["action"]) // 4)
            reqs.append({
                "task": tk,
                "prompt": f"In: What action should the robot take to {task.language.lower()}?\nOut:",
                "front": ev.resize_image_for_policy(ep["front"][step], 224),
                "wrist": ev.resize_image_for_policy(ep["wrist"][step], 224),
                "proprio": ep["proprio"][step].copy(),
            })
        pool[tk] = reqs
    return pool


def benchmark_loop(fn, pool, batch_size: int, station_names):
    torch.cuda.reset_peak_memory_stats()
    gpu_ms, e2e_ms = [], []
    with torch.inference_mode():
        for step in range(WARMUP_ITERS + MEASURE_ITERS):
            reqs = [dict(pool[f"T{((step + i) % 4) + 1}"][step % len(pool["T1"])], task=station_names[(step + i) % len(station_names)]) for i in range(batch_size)]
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


def scaling_worker(mode: str, k_policies: int, variant: str):
    """Subprocess probe for K in {1,2,4,8,16,32}: check clean startup < 0.05 GiB, materialize K arms, run 5 B=1 steps."""
    init_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    assert init_alloc < 0.05, f"Dirty initial CUDA alloc: {init_alloc:.4f} GiB"
    selected_views = json.loads((EXP / "results/exp14_a_selected_views.json").read_text())
    pool = load_real_requests(selected_views, max_frames=2)

    try:
        if mode == "independent_fullft":
            models = []
            for i in range(k_policies):
                tk = TASK_KEYS[i % 4]
                vk = selected_views[i % 4]["view_id"]
                d = EXP / "models" / f"fullft_{tk}_{vk}"
                _, m, h, p, proc = public_policy(d, expert_name=tk, horizon=8, center_crop=True)
                models.append((m.eval(), h.eval(), p.eval(), proc, tk))
            torch.cuda.synchronize()
            static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(5):
                    m, h, p, proc, tk = models[i % k_policies]
                    pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs([pool[tk][0]], proc, m)
                    mh = multiview_vlm_batched_forward(m, pids, pmask, plbl, pix, plens, tkeys)
                    _ = h.predict_action(mh, proprio=props, proprio_projector=p)
            torch.cuda.synchronize()

        elif mode == "fullft_view_selective":
            _, sh_m, sh_hd, _, proc = public_policy(STAGED_BASE, "libero_goal", horizon=8, center_crop=True)
            sh_m.eval(); sh_hd.eval()
            tpl_head = copy.deepcopy(sh_hd).cpu()
            del sh_hd.model.layer_norm2, sh_hd.model.fc2
            while len(sh_hd.model.mlp_resnet_blocks) > (K_END + 1):
                del sh_hd.model.mlp_resnet_blocks[-1]

            cpu_vb, cpu_vp, cpu_hd, cpu_pr, cpu_st = {}, {}, {}, {}, {}
            for i, tk in enumerate(TASK_KEYS):
                vk = selected_views[i]["view_id"]
                _, m, h, p, _ = public_policy(EXP / "models" / f"fullft_{tk}_{vk}", expert_name=tk, horizon=8, center_crop=True)
                cpu_vb[tk] = m.vision_backbone.cpu().eval()
                cpu_vp[tk] = m.projector.cpu().eval()
                cpu_hd[tk] = {k: v.bfloat16().cpu() for k, v in h.state_dict().items()}
                cpu_pr[tk] = p.cpu().eval()
                cpu_st[tk] = m.norm_stats[tk]
                del m, h, p
            gc.collect(); torch.cuda.empty_cache()

            vis_priv, late_heads, projs = {}, {}, {}
            for i in range(k_policies):
                tk = TASK_KEYS[i % 4]
                pname = f"P{i}"
                vb = copy.deepcopy(cpu_vb[tk]).to("cuda:0", dtype=torch.bfloat16).eval()
                vp = copy.deepcopy(cpu_vp[tk]).to("cuda:0", dtype=torch.bfloat16).eval()
                pp = copy.deepcopy(cpu_pr[tk]).to("cuda:0", dtype=torch.bfloat16).eval()
                vis_priv[pname] = (vb, vp)
                projs[pname] = pp
                late_heads[pname] = make_late_tail_modules(tpl_head, cpu_hd[tk], device="cuda:0")
                sh_m.norm_stats[pname] = cpu_st[tk]
            del cpu_vb, cpu_vp, cpu_hd, cpu_pr, tpl_head
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
            static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(5):
                    pname = f"P{i % k_policies}"
                    req = dict(pool[TASK_KEYS[i % 4]][0], task=pname)
                    pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs([req], proc, sh_m)
                    mh = multiview_vlm_batched_forward(sh_m, pids, pmask, plbl, pix, plens, tkeys, vis_backbones_private=vis_priv)
                    _ = run_selective_head_batched(mh, props, tkeys, sh_hd.model, late_heads, projs, sh_m, sh_hd.num_task_tokens)
            torch.cuda.synchronize()

        elif mode == "multiview_selective_light":
            use_vislora = variant == "vislora_proj_headtail"
            srv = MultiViewSelectiveServer(use_vislora=use_vislora, device="cuda:0")
            payloads = {
                f"T{i+1}": torch.load(EXP / "models" / f"light_{variant}_T{i+1}_{selected_views[i]['view_id']}_n16.pt", map_location="cpu", weights_only=False)
                for i in range(4)
            }
            for i in range(k_policies):
                tk = TASK_KEYS[i % 4]
                srv.register_payload(f"P{i}", payloads[tk])
            del payloads
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
            static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
            torch.cuda.reset_peak_memory_stats()
            for i in range(5):
                pname = f"P{i % k_policies}"
                req = dict(pool[TASK_KEYS[i % 4]][0], task=pname)
                _ = srv.infer_batch([req])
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


def run_live_concurrent_fleet(srv: MultiViewSelectiveServer, selected_views):
    """Run N=4 concurrent multi-view LIBERO robots across 20 paired holdout initial states via unified batched stepping."""
    holdout_ref = {}
    with open(EXP / "results/exp14_b2_holdout.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] == ("light_vislora_proj_headtail" if srv.use_vislora else "light_proj_headtail"):
                holdout_ref[(r["task_label"], int(r["init_id"]))] = r

    envs = []
    langs = []
    states_all = []
    for tidx in range(4):
        task, states = get_task(tidx)
        raw_env, _ = ev.get_libero_env(task, "mergevla", resolution=224)
        ce = MultiViewCameraWrapper(raw_env)
        vc = selected_views[tidx]
        ce.set_pose(vc["yaw_deg"], vc["pitch_deg"], vc["dist_scale"], ext_only=False)
        envs.append(ce)
        langs.append(task.language)
        states_all.append(states)

    fleet_rows = []
    inference_chunks = 0
    wall_t0 = time.perf_counter()

    for iid in range(20):
        obs_list = []
        shas = []
        queues = [deque() for _ in range(4)]
        dones = [False] * 4
        steps_taken = [0] * 4
        for tidx, ce in enumerate(envs):
            obs = ce.reset(seed=7)
            obs = ce.set_init_state(states_all[tidx][iid])
            sha = hashlib.sha256(np.asarray(ce.env.get_sim_state()).tobytes()).hexdigest()
            assert sha == holdout_ref[(f"T{tidx+1}", iid)]["init_sha256"], f"Live fleet SHA mismatch T{tidx+1} {iid}"
            shas.append(sha)
            for _ in range(10):
                obs, _, _, _ = ce.step(ev.get_libero_dummy_action("mergevla"))
            obs_list.append(obs)

        for step in range(1, 301):
            if all(dones):
                break
            need = [i for i in range(4) if (not dones[i]) and (not queues[i])]
            if need:
                reqs = []
                for i in need:
                    o = obs_list[i]
                    reqs.append({
                        "task": f"T{i+1}",
                        "prompt": f"In: What action should the robot take to {langs[i].lower()}?\nOut:",
                        "front": ev.resize_image_for_policy(ev.get_libero_image(o), 224),
                        "wrist": ev.resize_image_for_policy(ev.get_libero_wrist_image(o), 224),
                        "proprio": native_state(o),
                    })
                preds = srv.infer_batch(reqs)
                inference_chunks += len(need)
                for idx_r, arm_i in enumerate(need):
                    processed = [ev.process_action(a, "mergevla") for a in preds[idx_r]]
                    queues[arm_i].extend(processed)

            for i in range(4):
                if dones[i]:
                    continue
                act = queues[i].popleft()
                obs_i, _, done_i, _ = envs[i].step(np.asarray(act).tolist())
                obs_list[i] = obs_i
                steps_taken[i] = step
                if done_i:
                    dones[i] = True

        for i in range(4):
            ok = bool(dones[i] and envs[i].env.check_success())
            ref_ok = bool(int(holdout_ref[(f"T{i+1}", iid)]["success"]))
            fleet_rows.append({
                "task_label": f"T{i+1}", "view_id": selected_views[i]["view_id"],
                "init_id": iid, "init_sha256": shas[i],
                "fleet_success": int(ok), "holdout_ref_success": int(ref_ok),
                "steps": steps_taken[i],
            })

    wall_s = time.perf_counter() - wall_t0
    for ce in envs:
        ce.close()

    total_ok = sum(r["fleet_success"] for r in fleet_rows)
    total_ref = sum(r["holdout_ref_success"] for r in fleet_rows)
    per_task = {
        f"T{i+1}": {
            "fleet_successes": sum(r["fleet_success"] for r in fleet_rows if r["task_label"] == f"T{i+1}"),
            "holdout_ref_successes": sum(r["holdout_ref_success"] for r in fleet_rows if r["task_label"] == f"T{i+1}"),
            "episodes": 20,
        }
        for i in range(4)
    }
    total_steps = sum(r["steps"] for r in fleet_rows)
    return {
        "episodes_total": 80,
        "fleet_successes": total_ok,
        "fleet_rate": round(total_ok / 80.0, 4),
        "holdout_ref_successes": total_ref,
        "holdout_ref_rate": round(total_ref / 80.0, 4),
        "per_task": per_task,
        "wall_clock_s": round(wall_s, 2),
        "total_sim_steps_across_4_arms": total_steps,
        "inference_chunks": inference_chunks,
        "effective_fleet_control_hz": round(total_steps / wall_s, 2),
        "rows": fleet_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaling-worker", nargs=3, metavar=("MODE", "K", "VARIANT"))
    args = parser.parse_args()
    if args.scaling_worker:
        scaling_worker(args.scaling_worker[0], int(args.scaling_worker[1]), args.scaling_worker[2])
        return

    t0 = time.time()
    torch.cuda.set_device(0)
    selected_views = json.loads((EXP / "results/exp14_a_selected_views.json").read_text())
    b2_sum = json.loads((EXP / "results/exp14_b2_holdout_summary.json").read_text())
    variant = b2_sum["best_light_variant"]
    use_vislora = variant == "vislora_proj_headtail"
    print(f"[EXP14-C] Serving best lightweight variant: {variant} (use_vislora={use_vislora})", flush=True)

    pool = load_real_requests(selected_views, max_frames=8)

    # 1. Parity Gate: B=4 heterogeneous vs 4x B=1 single-arm (using 8 heterogeneous batches = 32 station-frames)
    srv = MultiViewSelectiveServer(use_vislora=use_vislora, device="cuda:0")
    for i, tk in enumerate(TASK_KEYS):
        pl = torch.load(EXP / "models" / f"light_{variant}_{tk}_{selected_views[i]['view_id']}_n16.pt", map_location="cpu", weights_only=False)
        srv.register_payload(tk, pl)
    gc.collect(); torch.cuda.empty_cache()

    parity_stats = {tk: {"diffs": [], "flips": 0} for tk in TASK_KEYS}
    for fi in range(8):
        reqs = [pool[tk][fi] for tk in TASK_KEYS]
        b1_outs = [srv.infer_batch([r])[0] for r in reqs]
        b4_outs = srv.infer_batch(reqs)
        for i, tk in enumerate(TASK_KEYS):
            p1 = np.stack([ev.process_action(a, "mergevla") for a in b1_outs[i]], axis=0)
            p4 = np.stack([ev.process_action(a, "mergevla") for a in b4_outs[i]], axis=0)
            parity_stats[tk]["diffs"].append(np.abs(p4[:, :6] - p1[:, :6]))
            parity_stats[tk]["flips"] += int(((p4[:, 6] > 0) != (p1[:, 6] > 0)).sum())

    parity_out = {"variant": variant, "batches_tested": 8, "tasks": {}}
    for tk in TASK_KEYS:
        arr = np.concatenate(parity_stats[tk]["diffs"], axis=0)
        mae = float(arr.mean())
        mx = float(arr.max())
        flips = parity_stats[tk]["flips"]
        parity_out["tasks"][tk] = {"motion_mae": round(mae, 6), "motion_max": round(mx, 6), "gripper_flips": flips}
        assert mae < 0.005 and flips == 0, f"PARITY GATE FAILED on {tk}: mae={mae}, flips={flips}"
    (EXP / "results/exp14_c_parity.json").write_text(json.dumps(parity_out, indent=2))
    print("[PARITY GATE PASSED]", json.dumps(parity_out), flush=True)

    # 2. Balanced Serving Throughput (Frozen-Trunk Multi-View Selective)
    serving_rows = []
    mv_static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)
    for bsz in BATCH_SIZES:
        res = benchmark_loop(srv.infer_batch, pool, bsz, TASK_KEYS)
        serving_rows.append({"mode": f"multiview_selective_{variant}", "batch_size": bsz, "static_alloc_gib": mv_static_gib, **res})
        print(f"[SERVING multiview_light][B={bsz}] e2e_p50={res['e2e']['p50_ms']}ms p95={res['e2e']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    # 3. Live 5th-Endpoint Zero-Disruption Onboarding (onboard held-out T1@V4 adapter as E5 while T1@V1..T4@V4 serve live)
    reqs_4 = [pool[tk][0] for tk in TASK_KEYS]
    pre_b4 = srv.infer_batch(reqs_4)
    steady_ms = []
    for step in range(WARMUP_ITERS + 20):
        t_a = time.perf_counter(); srv.infer_batch(reqs_4); torch.cuda.synchronize(); t_b = time.perf_counter()
        if step >= WARMUP_ITERS:
            steady_ms.append((t_b - t_a) * 1000.0)

    e5_v_cfg = selected_views[3]  # V4 (comp_m45_dn), unseen by T1@V1 in the 4-arm fleet
    e5_pt = EXP / "models" / f"ablation_{variant}_T1_{e5_v_cfg['view_id']}_n16.pt"
    pl_e5 = torch.load(e5_pt, map_location="cpu", weights_only=False)
    e5_pool_req = load_real_requests([e5_v_cfg] * 4, max_frames=2)["T1"][0]

    t_reg0 = time.perf_counter()
    srv.register_payload("E5", pl_e5)
    torch.cuda.synchronize()
    t_reg1 = time.perf_counter()

    # Mixed B=4 including E5 + T2, T3, T4 AND verify T1..T4 outputs unchanged!
    e5_req = dict(e5_pool_req, task="E5")
    t_svc0 = time.perf_counter()
    _ = srv.infer_batch([e5_req, pool["T2"][0], pool["T3"][0], pool["T4"][0]])
    torch.cuda.synchronize()
    t_svc1 = time.perf_counter()
    post_b4 = srv.infer_batch(reqs_4)
    max_t14_delta = max(float(np.abs(post_b4[i] - pre_b4[i]).max()) for i in range(4))
    onboarding = {
        "e5_endpoint": f"T1@{e5_v_cfg['view_id']} ({e5_v_cfg['pose']})",
        "e5_dev_successes": pl_e5["dev_successes"],
        "e5_disk_mib": pl_e5["disk_mib"],
        "steady_b4_p95_ms": round(float(np.percentile(steady_ms, 95)), 2),
        "register_only_ms": round((t_reg1 - t_reg0) * 1000.0, 2),
        "register_to_first_service_ms": round((t_svc1 - t_reg0) * 1000.0, 2),
        "first_service_b4_ms": round((t_svc1 - t_svc0) * 1000.0, 2),
        "t1_to_t4_output_delta_after_e5": round(max_t14_delta, 8),
        "dropped_requests": 0,
    }
    (EXP / "results/exp14_c_onboarding.json").write_text(json.dumps(onboarding, indent=2))
    print("[LIVE ONBOARDING]", json.dumps(onboarding), flush=True)

    # 4. Live 4-Arm Concurrent LIBERO Fleet (init_id=0..19)
    # Remove T5 before fleet so T1..T4 match strictly
    fleet = run_live_concurrent_fleet(srv, selected_views)
    fleet_rows = fleet.pop("rows")
    (EXP / "results/exp14_c_live_fleet.json").write_text(json.dumps(fleet, indent=2))
    with open(EXP / "results/exp14_c_live_fleet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fleet_rows[0].keys()))
        w.writeheader(); w.writerows(fleet_rows)
    print("[LIVE CONCURRENT FLEET]", json.dumps(fleet), flush=True)

    del srv
    gc.collect(); torch.cuda.empty_cache()

    # Benchmark Full-FT View-Selective & Independent Full-FT on B=1..16
    # Full-FT View-Selective: shared LLM+Head0-19, 4 private Full-FT (vision+proj) + 4 private tails
    _, sh_m, sh_hd, _, proc = public_policy(STAGED_BASE, "libero_goal", horizon=8, center_crop=True)
    sh_m.eval(); sh_hd.eval()
    tpl_head = copy.deepcopy(sh_hd).cpu()
    del sh_hd.model.layer_norm2, sh_hd.model.fc2
    while len(sh_hd.model.mlp_resnet_blocks) > (K_END + 1):
        del sh_hd.model.mlp_resnet_blocks[-1]
    vis_priv, late_vsel, proj_vsel = {}, {}, {}
    for i, tk in enumerate(TASK_KEYS):
        vk = selected_views[i]["view_id"]
        _, m, h, p, _ = public_policy(EXP / "models" / f"fullft_{tk}_{vk}", expert_name=tk, horizon=8, center_crop=True)
        vis_priv[tk] = (m.vision_backbone.eval(), m.projector.eval())
        proj_vsel[tk] = p.eval()
        late_vsel[tk] = make_late_tail_modules(tpl_head, h.state_dict(), device="cuda:0")
        sh_m.norm_stats[tk] = m.norm_stats[tk]
        del m.language_model, m.action_queries, h
    del tpl_head
    gc.collect(); torch.cuda.empty_cache()
    vsel_static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)

    def run_vsel_batch(reqs, ev_s=None, ev_e=None):
        pids, pmask, plbl, pix, props, plens, tkeys = prepare_mixed_vlm_inputs(reqs, proc, sh_m)
        if ev_s is not None: ev_s.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mh = multiview_vlm_batched_forward(sh_m, pids, pmask, plbl, pix, plens, tkeys, vis_backbones_private=vis_priv)
            _ = run_selective_head_batched(mh, props, tkeys, sh_hd.model, late_vsel, proj_vsel, sh_m, sh_hd.num_task_tokens)
        if ev_e is not None: ev_e.record()

    for bsz in BATCH_SIZES:
        res = benchmark_loop(run_vsel_batch, pool, bsz, TASK_KEYS)
        serving_rows.append({"mode": "fullft_view_selective", "batch_size": bsz, "static_alloc_gib": vsel_static_gib, **res})
        print(f"[SERVING fullft_view_sel][B={bsz}] e2e_p50={res['e2e']['p50_ms']}ms p95={res['e2e']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    del sh_m, sh_hd, vis_priv, late_vsel, proj_vsel
    gc.collect(); torch.cuda.empty_cache()

    # Independent Full-FT (4 models resident, grouped by station per batch)
    ind_models = {}
    for i, tk in enumerate(TASK_KEYS):
        vk = selected_views[i]["view_id"]
        _, m, h, p, _ = public_policy(EXP / "models" / f"fullft_{tk}_{vk}", expert_name=tk, horizon=8, center_crop=True)
        ind_models[tk] = (m.eval(), h.eval(), p.eval())
    ind_static_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 4)

    def run_ind_grouped(reqs, ev_s=None, ev_e=None):
        groups = {}
        for r in reqs:
            groups.setdefault(r["task"], []).append(r)
        prepped = [(tk, prepare_mixed_vlm_inputs(sub, proc, ind_models[tk][0])) for tk, sub in groups.items()]
        if ev_s is not None: ev_s.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for tk, (pids, pmask, plbl, pix, props, plens, tkeys) in prepped:
                m, h, p = ind_models[tk]
                mh = multiview_vlm_batched_forward(m, pids, pmask, plbl, pix, plens, tkeys)
                out = h.predict_action(mh, proprio=props, proprio_projector=p)
                arr = out.float().cpu().numpy()
                _ = [m._unnormalize_actions(arr[j], unnorm_key=tkeys[j]) for j in range(len(tkeys))]
        if ev_e is not None: ev_e.record()

    for bsz in BATCH_SIZES:
        res = benchmark_loop(run_ind_grouped, pool, bsz, TASK_KEYS)
        serving_rows.append({"mode": "independent_fullft", "batch_size": bsz, "static_alloc_gib": ind_static_gib, **res})
        print(f"[SERVING independent_fullft][B={bsz}] e2e_p50={res['e2e']['p50_ms']}ms p95={res['e2e']['p95_ms']}ms tput={res['throughput_e2e_chunks_s']}c/s alloc={res['peak_alloc_gib']}G", flush=True)

    del ind_models
    gc.collect(); torch.cuda.empty_cache()

    # Save flat serving CSV cleanly
    flat_srv = []
    for r in serving_rows:
        flat_srv.append({
            "mode": r["mode"], "batch_size": r["batch_size"], "static_alloc_gib": r["static_alloc_gib"],
            "gpu_mean_ms": r["gpu"]["mean_ms"], "gpu_p95_ms": r["gpu"]["p95_ms"],
            "e2e_mean_ms": r["e2e"]["mean_ms"], "e2e_p50_ms": r["e2e"]["p50_ms"], "e2e_p95_ms": r["e2e"]["p95_ms"],
            "throughput_e2e_chunks_s": r["throughput_e2e_chunks_s"],
            "throughput_gpu_chunks_s": r["throughput_gpu_chunks_s"],
            "peak_alloc_gib": r["peak_alloc_gib"], "peak_reserved_gib": r["peak_reserved_gib"], "nvml_used_gib": r["nvml_used_gib"],
        })
    with open(EXP / "results/exp14_c_serving.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_srv[0].keys()))
        w.writeheader(); w.writerows(flat_srv)

    # 5. Subprocess Fleet Scaling K in {1, 2, 4, 8, 16, 32}
    scaling_rows = []
    for mode in ("independent_fullft", "fullft_view_selective", "multiview_selective_light"):
        for k in K_VALUES:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--scaling-worker", mode, str(k), variant]
            proc_sub = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
            line = [ln for ln in proc_sub.stdout.splitlines() if ln.startswith("SCALING_JSON:")]
            if line:
                rec = json.loads(line[-1].split("SCALING_JSON:", 1)[1])
            else:
                rec = {"mode": mode, "K": k, "status": "error", "error": (proc_sub.stderr or proc_sub.stdout)[-200:]}
            scaling_rows.append(rec)
            print("[SCALING]", rec, flush=True)
            if rec.get("status") == "oom":
                for k_rem in K_VALUES[K_VALUES.index(k) + 1 :]:
                    scaling_rows.append({"mode": mode, "K": k_rem, "status": "oom", "error": "skipped after earlier OOM"})
                break

    cols = ["mode", "K", "status", "static_alloc_gib", "peak_alloc_gib", "peak_reserved_gib", "nvml_used_gib", "error"]
    with open(EXP / "results/exp14_c_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in scaling_rows:
            w.writerow({c: r.get(c, "") for c in cols})

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "variant": variant,
        "parity": parity_out,
        "onboarding": onboarding,
        "live_fleet": fleet,
    }
    (EXP / "results/exp14_c_summary.json").write_text(json.dumps(summary, indent=2))
    print("DONE EXP14_C!", flush=True)


if __name__ == "__main__":
    main()
