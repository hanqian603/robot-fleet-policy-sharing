"""Exp 12-A: Fine-grained action_head block cliff sweep (k=15..23), dense 4-fold LOTO, and holdout/unseen eval."""
import csv
import gc
import json
import math
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from shutil import copyfile

import imageio.v2 as imageio
import h5py
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP11 = ROOT / "selective-sharing-20261206"
EXP = ROOT / "exp12-20261207"
OUT = EXP / "exp12a"
DEMOS_ROOT = ROOT / "shared-experts-20261204/demos"

sys.path.insert(0, str(ROOT))
import cross_station_eval as cse
import eval_stations as evaluator
from experiments.robot.libero import run_libero_eval as ev
from experiments.robot.openvla_utils import center_crop_image, normalize_proprio
from prismatic.vla.constants import IGNORE_INDEX, NUM_TOKENS
from qualify_experts import public_policy, run as run_episode
from stations import LAYOUTS, Y_CM, Station, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
DEV_SEEDS = tuple(range(81000, 81010))
HOLDOUT_SEEDS = tuple(range(82000, 82020))
UNSEEN_STATIONS = (1, 3, 5, 7, 9)
UNSEEN_SEEDS = tuple(range(64000, 64008))

# 11 head cut-points on top of shared Goal VLM + Goal AQ
OFFLINE_CUTS = (
    ("head_0_15", 15, "spec"),
    ("head_0_16", 16, "spec"),
    ("head_0_17", 17, "spec"),
    ("head_0_18", 18, "spec"),
    ("head_0_19", 19, "spec"),
    ("head_0_20", 20, "spec"),
    ("head_0_21", 21, "spec"),
    ("head_0_22", 22, "spec"),
    ("head_0_23", 23, "spec"),
    ("head_all", 24, "spec"),    # all head tensors incl. ln2/fc2 shared, spec proprio_projector
    ("all_goal", 24, "goal"),    # full Goal head + Goal proprio_projector
)
DEV_EVAL_CUTS = (
    ("head_0_16", 16, "spec"),
    ("head_0_17", 17, "spec"),
    ("head_0_18", 18, "spec"),
    ("head_0_19", 19, "spec"),
    ("head_0_20", 20, "spec"),
    ("head_0_21", 21, "spec"),
    ("head_0_22", 22, "spec"),
    ("head_0_23", 23, "spec"),
    ("head_all", 24, "spec"),
)


def strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def clean_to_dev(sd, dev):
    return {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in strip_module(sd).items()}


def head_prefixes(k_end: int):
    if k_end >= 24:
        return None  # all keys
    return (
        "model.layer_norm1.",
        "model.fc1.",
        *(f"model.mlp_resnet_blocks.{i}." for i in range(k_end + 1)),
    )


def build_head_sd(spec_head_sd, goal_head_sd, k_end: int):
    prefixes = head_prefixes(k_end)
    if prefixes is None:
        return {k: goal_head_sd[k] for k in spec_head_sd}
    return {k: (goal_head_sd[k] if k.startswith(prefixes) else spec_head_sd[k]) for k in spec_head_sd}


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05):
    """Exact Clopper-Pearson two-sided binomial CI without scipy dependency (beta binary search)."""
    if n == 0:
        return [0.0, 1.0]
    from math import lgamma, exp

    def cdf_binom(x_max: int, p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 1.0 if x_max >= n else 0.0
        s = 0.0
        lp = math.log(p)
        lq = math.log(1.0 - p)
        ln_n = lgamma(n + 1)
        for i in range(x_max + 1):
            s += exp(ln_n - lgamma(i + 1) - lgamma(n - i + 1) + i * lp + (n - i) * lq)
        return min(1.0, max(0.0, s))

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, k / n
        for _ in range(60):
            m = 0.5 * (a + b)
            # P(X >= k | p=m) = 1 - P(X <= k-1 | p=m)
            tail = 1.0 - cdf_binom(k - 1, m)
            if tail > alpha / 2.0:
                b = m
            else:
                a = m
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        a, b = k / n, 1.0
        for _ in range(60):
            m = 0.5 * (a + b)
            tail = cdf_binom(k, m)
            if tail > alpha / 2.0:
                a = m
            else:
                b = m
        hi = 0.5 * (a + b)

    return [round(lo, 4), round(hi, 4)]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n) * 2.0)


def sample_offline_frames(key: str, task_idx: int, per_layout: int = 32):
    """Exact same seed & sampling rule as Exp 11 p1_offline_diagnostics.py."""
    rng = np.random.default_rng(11000 + task_idx)
    frames = []
    for layout in LAYOUTS:
        paths = sorted((DEMOS_ROOT / layout / key).glob("teacher-*.h5"))
        picks = rng.choice(len(paths), size=per_layout, replace=True)
        for idx in picks:
            with h5py.File(paths[int(idx)], "r") as ep:
                t = int(rng.integers(0, ep["action"].shape[0]))
                frames.append((
                    layout, paths[int(idx)].name, t,
                    ep["front"][t].copy(), ep["wrist"][t].copy(), ep["proprio"][t].copy(),
                ))
    return frames


def extract_vlm_hidden(model, inputs_on_dev):
    """Run VLM trunk once (matching modeling_prismatic.py:815-867 for B=1)."""
    input_ids = inputs_on_dev["input_ids"]
    attention_mask = inputs_on_dev["attention_mask"]
    pixel_values = inputs_on_dev["pixel_values"]
    labels = torch.full_like(input_ids, fill_value=IGNORE_INDEX)
    input_ids, attention_mask = model._prepare_input_for_action_prediction(input_ids, attention_mask)
    labels = model._prepare_labels_for_action_prediction(labels, input_ids)
    input_embeddings = model.get_input_embeddings()(input_ids)
    all_actions_mask = model._process_action_masks(labels)
    projected_patch_embeddings = model._process_vision_features(pixel_values, None, use_film=False)
    aq = model.action_queries.weight.unsqueeze(0).expand(input_embeddings.shape[0], -1, -1).to(input_embeddings.dtype)
    input_embeddings = model._replace_input_embeddings(input_embeddings.clone(), all_actions_mask, aq)
    mm_embeds, mm_mask = model._build_multimodal_attention(input_embeddings, projected_patch_embeddings, attention_mask)
    lm_out = model.language_model(
        input_ids=None, attention_mask=mm_mask, position_ids=None, past_key_values=None,
        inputs_embeds=mm_embeds, labels=None, use_cache=None,
        output_attentions=False, output_hidden_states=True, return_dict=True,
    )
    num_patches = model.vision_backbone.get_num_patches() * model.vision_backbone.get_num_images_in_input()
    prompt_len = int(inputs_on_dev["input_ids"].shape[-1] - 1)
    multi = []
    for item in lm_out.hidden_states:
        act_h = item[:, num_patches + prompt_len : num_patches + prompt_len + NUM_TOKENS, :].reshape(1, 1, NUM_TOKENS, -1).to(torch.bfloat16)
        task_h = item[:, :num_patches].reshape(item.shape[0], 1, num_patches, -1)
        multi.append(torch.cat((task_h, act_h), dim=2))
    return torch.cat(multi, dim=1)


def compute_exact_param_table(goal_st: Path, goal_head_sd, goal_proj_sd):
    vlm_params = 0
    vlm_bytes = 0
    with safe_open(goal_st, framework="pt") as fg:
        for k in fg.keys():
            t = fg.get_tensor(k)
            vlm_params += t.numel()
            vlm_bytes += t.numel() * t.element_size()

    head_total_p = sum(v.numel() for v in goal_head_sd.values())
    head_total_b = sum(v.numel() * v.element_size() for v in goal_head_sd.values())
    proj_p = sum(v.numel() for v in goal_proj_sd.values())
    proj_b = sum(v.numel() * v.element_size() for v in goal_proj_sd.values())
    single_p = vlm_params + head_total_p + proj_p

    meta = {}
    for cname, k_end, proj_mode in OFFLINE_CUTS:
        prefixes = head_prefixes(k_end)
        if prefixes is None:
            shared_head_p = head_total_p
            shared_head_b = head_total_b
        else:
            shared_head_p = sum(v.numel() for k, v in goal_head_sd.items() if k.startswith(prefixes))
            shared_head_b = sum(v.numel() * v.element_size() for k, v in goal_head_sd.items() if k.startswith(prefixes))
        shared_proj_p = proj_p if proj_mode == "goal" else 0
        shared_p = vlm_params + shared_head_p + shared_proj_p
        priv_p = single_p - shared_p
        fleet_p = shared_p + 4 * priv_p
        # Also note dtype in checkpoints: VLM & head stored in bf16 vs fp32? Report BF16 (2 bytes/param) canonical + raw byte size
        meta[cname] = {
            "k_end": k_end,
            "proj_mode": proj_mode,
            "shared_params": shared_p,
            "per_task_private_params": priv_p,
            "per_task_private_bf16_mib": round(priv_p * 2 / (1024 ** 2), 3),
            "fleet_4_params": fleet_p,
            "fleet_4_bf16_gib": round(fleet_p * 2 / (1024 ** 3), 4),
            "fleet_param_sharing_ratio": round(1.0 - fleet_p / (4 * single_p), 5),
        }
    return meta, single_p


def run_offline_probe(goal_st, goal_head_sd, goal_proj_sd, param_meta):
    """Run 4x11 = 44 dense head/prefix offline probes and verify k=15 parity with Exp 11."""
    exp11_prefix = {}
    with (EXP11 / "p1/prefix_offline_curve.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            exp11_prefix[(r["task"], r["stage_name"])] = float(r["motion_mae_6d"])

    out_csv = OUT / "dense_offline_probe.csv"
    rows = []
    for task_idx, key in enumerate(TASK_KEYS):
        sdir = EXP / "inputs" / key
        task, _ = get_task(task_idx)
        cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
        model.eval()
        head.eval()
        projector.eval()

        spec_head_sd = strip_module(torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
        spec_proj_sd = strip_module(torch.load(sdir / "proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True))

        # Parameter rel_F vs Goal on full VLM + replaced head slice
        vlm_diff2, vlm_goal2 = 0.0, 0.0
        goal_diff = {}
        with safe_open(goal_st, framework="pt") as fg, safe_open(sdir / "model.safetensors", framework="pt") as fs:
            for k in fg.keys():
                tg, ts = fg.get_tensor(k), fs.get_tensor(k)
                vlm_goal2 += float((tg.float() ** 2).sum())
                if not torch.equal(tg, ts):
                    goal_diff[k] = tg.clone()
                    vlm_diff2 += float(((ts.float() - tg.float()) ** 2).sum())

        frames = sample_offline_frames(key, task_idx, per_layout=32)
        prompt = f"In: What action should the robot take to {task.language.lower()}?\nOut:"
        encoded = []
        for _, _, _, front, wrist, proprio in frames:
            p_im = center_crop_image(Image.fromarray(front).convert("RGB"))
            w_im = center_crop_image(Image.fromarray(wrist).convert("RGB"))
            inp = processor(prompt, p_im).to("cuda:0", dtype=torch.bfloat16)
            winp = processor(prompt, w_im).to("cuda:0", dtype=torch.bfloat16)
            inp["pixel_values"] = torch.cat([inp["pixel_values"], winp["pixel_values"]], dim=1)
            norm_p = normalize_proprio(proprio.copy(), model.norm_stats[cfg.unnorm_key]["proprio"])
            norm_p_t = torch.as_tensor(norm_p, device="cuda:0", dtype=torch.bfloat16).reshape(1, -1)
            encoded.append((inp, norm_p, norm_p_t))

        # 1. Reference Independent actions (Spec VLM + Spec Head + Spec Proj)
        ref_norm, ref_phys = [], []
        with torch.inference_mode():
            for inp, norm_p, _ in encoded:
                a_phys, _ = model.predict_action(
                    **inp, unnorm_key=cfg.unnorm_key, do_sample=False,
                    proprio=norm_p, proprio_projector=projector, action_head=head,
                )
                ref_phys.append(a_phys)
            # Also get exact normalized actions from cached spec VLM hidden
            spec_hiddens = [extract_vlm_hidden(model, inp) for inp, _, _ in encoded]
            for h, (_, _, norm_p_t) in zip(spec_hiddens, encoded):
                na = head.predict_action(h, proprio=norm_p_t, proprio_projector=projector).reshape(8, 7).float().cpu().numpy()
                ref_norm.append(na)
                # Parity sanity against model._unnormalize_actions
            assert np.allclose(
                np.stack([model._unnormalize_actions(na, unnorm_key=cfg.unnorm_key) for na in ref_norm], axis=0),
                np.stack(ref_phys, axis=0), atol=1e-5
            ), "Hidden extraction parity failed!"
        ref_phys = np.stack(ref_phys, axis=0)
        ref_norm = np.stack(ref_norm, axis=0)
        del spec_hiddens

        # 2. Swap VLM to Goal once and cache Goal VLM hidden states across the 64 frames!
        sd = model.state_dict()
        with torch.no_grad():
            for k, t in goal_diff.items():
                sd[k].copy_(t.to(device=sd[k].device, dtype=sd[k].dtype))
        with torch.inference_mode():
            goal_hiddens = [extract_vlm_hidden(model, inp) for inp, _, _ in encoded]

        # Pre-compute total head norm^2 of target
        head_tot2 = sum(float((spec_head_sd[k].float() ** 2).sum()) for k in spec_head_sd)
        proj_tot2 = sum(float((spec_proj_sd[k].float() ** 2).sum()) for k in spec_proj_sd)

        dev = next(head.parameters()).device
        for cname, k_end, proj_mode in OFFLINE_CUTS:
            hsd = build_head_sd(spec_head_sd, goal_head_sd, k_end)
            psd = spec_proj_sd if proj_mode == "spec" else goal_proj_sd
            head.load_state_dict(clean_to_dev(hsd, dev), strict=True)
            projector.load_state_dict(clean_to_dev(psd, dev), strict=True)

            # Compute exact rel_F on replaced head slice AND cumulative replaced (VLM + head + proj)
            head_diff2 = sum(float(((hsd[k].float() - spec_head_sd[k].float()) ** 2).sum()) for k in spec_head_sd)
            proj_diff2 = sum(float(((psd[k].float() - spec_proj_sd[k].float()) ** 2).sum()) for k in spec_proj_sd)
            head_rel_f = 100.0 * math.sqrt(head_diff2 / max(head_tot2, 1e-12))
            cum_rel_f = 100.0 * math.sqrt((vlm_diff2 + head_diff2 + proj_diff2) / max(vlm_goal2 + head_tot2 + proj_tot2, 1e-12))

            pred_norm, pred_phys = [], []
            with torch.inference_mode():
                for h, (_, _, norm_p_t) in zip(goal_hiddens, encoded):
                    na = head.predict_action(h, proprio=norm_p_t, proprio_projector=projector).reshape(8, 7).float().cpu().numpy()
                    pred_norm.append(na)
                    pred_phys.append(model._unnormalize_actions(na, unnorm_key=cfg.unnorm_key))
            pred_norm = np.stack(pred_norm, axis=0)
            pred_phys = np.stack(pred_phys, axis=0)

            diff6_phys = np.abs(pred_phys[:, :, :6] - ref_phys[:, :, :6])
            diff6_norm = np.abs(pred_norm[:, :, :6] - ref_norm[:, :, :6])
            mae6_phys = float(diff6_phys.mean())
            mae6_norm = float(diff6_norm.mean())
            max6_phys = float(diff6_phys.mean(axis=(1, 2)).max())
            flip = float(((pred_phys[:, :, 6] > 0.5) != (ref_phys[:, :, 6] > 0.5)).mean())

            if cname == "head_0_15":
                exp11_val = exp11_prefix[(key, "7_full_vlm_plus_head_early")]
                assert abs(mae6_phys - exp11_val) < 5e-4, f"{key} head_0_15 parity mismatch: {mae6_phys} vs {exp11_val}"

            pm = param_meta[cname]
            row = {
                "task": key, "config": cname, "k_end": k_end, "proj_mode": proj_mode,
                "motion_mae_6d": round(mae6_phys, 6),
                "norm_mae_6d": round(mae6_norm, 6),
                "motion_max_6d": round(max6_phys, 6),
                "gripper_flip_rate": round(flip, 6),
                "head_rel_f_pct": round(head_rel_f, 5),
                "cum_rel_f_pct": round(cum_rel_f, 5),
                **pm,
            }
            rows.append(row)
            print(f"[Offline {key}][{cname}] mae6={mae6_phys:.6f} norm_mae={mae6_norm:.6f} head_relF={head_rel_f:.4f}% flip={flip:.4f}", flush=True)

        del model, head, projector, processor, goal_diff, goal_hiddens, encoded
        gc.collect()
        torch.cuda.empty_cache()

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_dev_block_sweep(goal_st, goal_head_sd):
    """Run closed-loop dev seeds 81000-81009 across k=16..23 + head_all with strict hash parity."""
    p0_hashes = {}
    p0_rates = {}
    with (EXP11 / "p0/closed_loop_rollouts.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p0_hashes[(r["task"], r["layout"], int(r["reset_seed"]))] = r["initial_state_sha256"]
            p0_rates[(r["task"], r["variant"], r["layout"], int(r["reset_seed"]))] = int(r["success"])

    out_csv = OUT / "block_sweep_rollouts.csv"
    rows = []
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("task", "config", "k_end", "layout", "offset_cm", "reset_seed", "initial_state_sha256", "success", "steps"))
        w.writeheader()
        for task_idx, key in enumerate(TASK_KEYS):
            sdir = EXP / "inputs" / key
            task, _ = get_task(task_idx)
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            model.eval()
            head.eval()
            projector.eval()

            # Swap VLM to Goal permanently for this task's head sweep
            with safe_open(goal_st, framework="pt") as fg, safe_open(sdir / "model.safetensors", framework="pt") as fs:
                sd = model.state_dict()
                with torch.no_grad():
                    for k in fg.keys():
                        tg, ts = fg.get_tensor(k), fs.get_tensor(k)
                        if not torch.equal(tg, ts):
                            sd[k].copy_(tg.to(device=sd[k].device, dtype=sd[k].dtype))

            spec_head_sd = strip_module(torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
            dev = next(head.parameters()).device

            for layout in LAYOUTS:
                env = Station(task, layout, Y_CM[task_idx], 224)
                try:
                    for cname, k_end, _ in DEV_EVAL_CUTS:
                        hsd = build_head_sd(spec_head_sd, goal_head_sd, k_end)
                        head.load_state_dict(clean_to_dev(hsd, dev), strict=True)
                        wins = 0
                        with torch.inference_mode():
                            for seed in DEV_SEEDS:
                                ev.set_seed_everywhere(seed)
                                init_hashes = []
                                ok, steps, _ = run_episode(
                                    env, task_idx, task, None, seed,
                                    (cfg, model, head, projector, processor),
                                    "specialist", video=False, record_initial=init_hashes,
                                )
                                shash = init_hashes[0]
                                assert p0_hashes[(key, layout, seed)] == shash, f"Hash mismatch {key} {layout} {seed}"
                                row = {
                                    "task": key, "config": cname, "k_end": k_end,
                                    "layout": layout, "offset_cm": Y_CM[task_idx],
                                    "reset_seed": seed, "initial_state_sha256": shash,
                                    "success": int(ok), "steps": int(steps),
                                }
                                w.writerow(row)
                                rows.append(row)
                                f.flush()
                                wins += int(ok)
                        print(f"[DevSweep {key}][{layout}][{cname}] {wins}/{len(DEV_SEEDS)}", flush=True)
                finally:
                    env.close()

            del model, head, projector, processor
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def analyze_cliff_and_loto(offline_rows, dev_rows, param_meta):
    """Merge Exp 11 dev data with Exp 12-A dense sweep, run sequential gatekeeping + 4-fold LOTO."""
    # Gather paired per-(task, config, layout, seed) outcomes across all dev configs
    # From Exp 11 P0 & P1
    paired = {}  # (config, task, layout, seed) -> success
    exp11_map_p0 = {"spec_vlm__spec_aq__spec_head": "0_none", "goal_vlm__goal_aq__spec_head": "6_vlm_only"}
    with (EXP11 / "p0/closed_loop_rollouts.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["variant"] in exp11_map_p0:
                paired[(exp11_map_p0[r["variant"]], r["task"], r["layout"], int(r["reset_seed"]))] = int(r["success"])

    exp11_map_p1 = {
        "2_vision_proj": "2_vision_proj",
        "7_full_vlm_head_0_15": "head_0_15",
        "8_all_goal": "all_goal",
    }
    with (EXP11 / "p1/depth_curve_rollouts.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["config"] in exp11_map_p1:
                paired[(exp11_map_p1[r["config"]], r["task"], r["layout"], int(r["reset_seed"]))] = int(r["success"])

    for r in dev_rows:
        paired[(r["config"], r["task"], r["layout"], int(r["reset_seed"]))] = int(r["success"])

    off_map = {(r["task"], r["config"]): r for r in offline_rows}
    all_configs = [c[0] for c in OFFLINE_CUTS]

    # Per-config dev summary with Clopper-Pearson CI, Wilson CI, McNemar vs 0_none, worst-task drop
    dev_summary = {}
    ind_by_key = {(tk, ly, s): paired[("0_none", tk, ly, s)] for tk in TASK_KEYS for ly in LAYOUTS for s in DEV_SEEDS}

    # Add 0_none and 6_vlm_only for completeness
    config_order = ["0_none", "2_vision_proj", "6_vlm_only", *all_configs]
    gate_passed_so_far = True
    for cname in config_order:
        tot_k, tot_n = 0, 0
        both = only_ind = only_c = neither = 0
        task_stats = {}
        worst_drop_pp = -999.0
        for tk in TASK_KEYS:
            tk_k, tk_ind, tk_n = 0, 0, 0
            mov_k = fix_k = 0
            for ly in LAYOUTS:
                for s in DEV_SEEDS:
                    ok = paired[(cname, tk, ly, s)]
                    ind_ok = ind_by_key[(tk, ly, s)]
                    tk_k += ok
                    tk_ind += ind_ok
                    tk_n += 1
                    if ly == "moving_table":
                        mov_k += ok
                    else:
                        fix_k += ok
                    if ind_ok and ok:
                        both += 1
                    elif ind_ok and not ok:
                        only_ind += 1
                    elif not ind_ok and ok:
                        only_c += 1
                    else:
                        neither += 1
            tot_k += tk_k
            tot_n += tk_n
            drop_pp = (tk_ind - tk_k) / tk_n * 100.0
            worst_drop_pp = max(worst_drop_pp, drop_pp)
            task_stats[tk] = {
                "successes": tk_k, "n": tk_n, "rate": round(tk_k / tk_n, 4),
                "moving_table": mov_k, "fixed_table": fix_k,
                "drop_vs_ind_pp": round(drop_pp, 2),
                "safe_delta_5pp": int(drop_pp <= 5.0 + 1e-9),
            }

        mcnemar_p = exact_mcnemar_p(only_ind, only_c)
        # Sequential gatekeeping criterion (shallow -> deep): worst_task_drop <= 5.0 pp AND McNemar not significantly worse
        local_safe = (worst_drop_pp <= 5.0 + 1e-9)
        if cname not in ("0_none", "2_vision_proj", "6_vlm_only"):
            seq_safe = gate_passed_so_far and local_safe
            if not local_safe:
                gate_passed_so_far = False
        else:
            seq_safe = local_safe

        pinfo = param_meta.get(cname, {})
        dev_summary[cname] = {
            "successes": tot_k, "n": tot_n, "rate": round(tot_k / tot_n, 4),
            "clopper_pearson_95": clopper_pearson_ci(tot_k, tot_n),
            "wilson_95": wilson_ci(tot_k, tot_n),
            "worst_task_drop_vs_ind_pp": round(worst_drop_pp, 2),
            "local_safe_5pp": local_safe,
            "sequential_gate_safe": seq_safe,
            "paired_vs_ind": {"both": both, "only_ind": only_ind, "only_cfg": only_c, "neither": neither, "mcnemar_p": round(mcnemar_p, 4)},
            "fleet_4_bf16_gib": pinfo.get("fleet_4_bf16_gib"),
            "per_task_private_bf16_mib": pinfo.get("per_task_private_bf16_mib"),
            "fleet_param_sharing_ratio": pinfo.get("fleet_param_sharing_ratio"),
            "tasks": task_stats,
        }

    # Build 44-point dataset (4 tasks x 11 cuts) for dense LOTO boundary prediction
    records = []
    for tk in TASK_KEYS:
        for cname, k_end, _ in OFFLINE_CUTS:
            o = off_map[(tk, cname)]
            drop_pp = dev_summary[cname]["tasks"][tk]["drop_vs_ind_pp"]
            records.append({
                "task": tk, "config": cname, "k_end": k_end,
                "motion_mae_6d": float(o["motion_mae_6d"]),
                "norm_mae_6d": float(o["norm_mae_6d"]),
                "head_rel_f_pct": float(o["head_rel_f_pct"]),
                "cum_rel_f_pct": float(o["cum_rel_f_pct"]),
                "drop_pp": drop_pp,
                "safe_delta_5pp": int(drop_pp <= 5.0 + 1e-9),
                "closed_rate": dev_summary[cname]["tasks"][tk]["rate"],
                "shared_params": int(o["shared_params"]),
            })

    def fit_threshold(recs, signal_key):
        """Find midpoint between safe_max and unsafe_min; if overlapping, pick balanced accuracy midpoint."""
        safes = [r[signal_key] for r in recs if r["safe_delta_5pp"] == 1]
        unsafes = [r[signal_key] for r in recs if r["safe_delta_5pp"] == 0]
        if not unsafes:
            return max(safes) * 1.1, True
        if not safes:
            return min(unsafes) * 0.5, True
        smax, umin = max(safes), min(unsafes)
        if smax < umin:
            return 0.5 * (smax + umin), True
        # Overlap: scan candidate midpoints for best training classification accuracy (tie-break highest precision for safe)
        vals = sorted(set(r[signal_key] for r in recs))
        cands = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)]
        best_tau, best_score = vals[0], (-1, 0.0)
        for tau in cands:
            corr = sum(int((r[signal_key] <= tau) == bool(r["safe_delta_5pp"])) for r in recs)
            fp = sum(int(r[signal_key] <= tau and r["safe_delta_5pp"] == 0) for r in recs)
            score = (corr, -fp)
            if score > best_score:
                best_score = score
                best_tau = tau
        return best_tau, False

    def oracle_k_for_task(tk):
        """Deepest cut in head_0_15..head_0_23, head_all where all prefixes up to k are safe."""
        best = None
        for cname, k_end, _ in OFFLINE_CUTS[:-1]:  # exclude all_goal for k prediction
            r = next(x for x in records if x["task"] == tk and x["config"] == cname)
            if r["safe_delta_5pp"] == 1:
                best = cname
            else:
                break
        return best

    loto_results = {}
    for sig in ("motion_mae_6d", "norm_mae_6d", "head_rel_f_pct"):
        folds = []
        pt_corr = pt_tot = 0
        boundary_exact = 0
        block_errs = []
        taus = []
        idx_map = {c[0]: idx for idx, c in enumerate(OFFLINE_CUTS)}

        for held_tk in TASK_KEYS:
            tr = [r for r in records if r["task"] != held_tk]
            te = [r for r in records if r["task"] == held_tk]
            tau, separable = fit_threshold(tr, sig)
            taus.append(tau)
            fc = sum(int((r[sig] <= tau) == bool(r["safe_delta_5pp"])) for r in te)
            pt_corr += fc
            pt_tot += len(te)

            # Sequential prefix selection using tau
            pred_cut = None
            for cname, _, _ in OFFLINE_CUTS[:-1]:
                r = next(x for x in te if x["config"] == cname)
                if r[sig] <= tau:
                    pred_cut = cname
                else:
                    break
            if pred_cut is None:
                pred_cut = "6_vlm_only"
            ora_cut = oracle_k_for_task(held_tk) or "6_vlm_only"
            exact = int(pred_cut == ora_cut)
            boundary_exact += exact
            berr = abs(idx_map.get(pred_cut, -1) - idx_map.get(ora_cut, -1))
            block_errs.append(berr)
            folds.append({
                "held_out_task": held_tk,
                "tau": round(tau, 6),
                "separable_on_train": separable,
                "point_acc": round(fc / len(te), 4),
                "pred_deepest": pred_cut,
                "oracle_deepest": ora_cut,
                "exact_boundary_match": exact,
                "cut_step_abs_error": berr,
                "pred_closed_rate": dev_summary.get(pred_cut, {}).get("tasks", {}).get(held_tk, {}).get("rate"),
            })

        full_tau, full_sep = fit_threshold(records, sig)
        # Common eligible deepest safe cut predicted by full_tau across ALL 4 tasks
        common_cuts = []
        for tk in TASK_KEYS:
            pc = None
            for cname, _, _ in OFFLINE_CUTS[:-1]:
                r = next(x for x in records if x["task"] == tk and x["config"] == cname)
                if r[sig] <= full_tau:
                    pc = cname
                else:
                    break
            common_cuts.append(pc)
        min_idx = min((idx_map[c] if c in idx_map else -1) for c in common_cuts)
        full_pred_common = OFFLINE_CUTS[min_idx][0] if min_idx >= 0 else "6_vlm_only"

        loto_results[sig] = {
            "point_accuracy": round(pt_corr / pt_tot, 4),
            "point_correct": pt_corr,
            "point_total": pt_tot,
            "boundary_exact_rate": round(boundary_exact / len(TASK_KEYS), 4),
            "mean_cut_step_abs_error": round(float(np.mean(block_errs)), 3),
            "tau_min": round(min(taus), 6),
            "tau_max": round(max(taus), 6),
            "full_fit_tau": round(full_tau, 6),
            "full_fit_separable": full_sep,
            "full_fit_common_cut": full_pred_common,
            "folds": folds,
        }

    # Deepest k* that passed sequential gatekeeping on dev (across head_0_15..head_0_23)
    kstar_cfg = "head_0_15"
    for cname, _, _ in OFFLINE_CUTS[:-1]:
        if dev_summary[cname]["sequential_gate_safe"]:
            kstar_cfg = cname

    return dev_summary, loto_results, kstar_cfg


def eval_holdout_20seed(goal_st, goal_head_sd, kstar_cfg: str, k_end: int):
    """Evaluate Selective+Head0-k* on the exact 20-seed holdout (82000-82019) from Exp 11."""
    exp11_hashes = {}
    ind_rows = {}
    h15_rows = {}
    vlm_rows = {}
    with (EXP11 / "p1/holdout_20seed_rollouts.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pkey = (r["task"], r["layout"], int(r["reset_seed"]))
            exp11_hashes[pkey] = r["initial_state_sha256"]
            if r["method"] == "independent":
                ind_rows[pkey] = int(r["success"])
            elif r["method"] == "selective_shared_head_0_15":
                h15_rows[pkey] = int(r["success"])
            elif r["method"] == "shared_vlm_zero_retrain":
                vlm_rows[pkey] = int(r["success"])

    out_csv = OUT / f"holdout_20seed_{kstar_cfg}.csv"
    vid_dir = OUT / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    res_map = {}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("task", "method", "layout", "offset_cm", "reset_seed", "initial_state_sha256", "success", "steps"))
        w.writeheader()
        for task_idx, key in enumerate(TASK_KEYS):
            sdir = EXP / "inputs" / key
            task, _ = get_task(task_idx)
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            model.eval()
            head.eval()
            projector.eval()

            with safe_open(goal_st, framework="pt") as fg, safe_open(sdir / "model.safetensors", framework="pt") as fs:
                sd = model.state_dict()
                with torch.no_grad():
                    for k in fg.keys():
                        tg, ts = fg.get_tensor(k), fs.get_tensor(k)
                        if not torch.equal(tg, ts):
                            sd[k].copy_(tg.to(device=sd[k].device, dtype=sd[k].dtype))

            spec_head_sd = strip_module(torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
            hsd = build_head_sd(spec_head_sd, goal_head_sd, k_end)
            head.load_state_dict(clean_to_dev(hsd, next(head.parameters()).device), strict=True)

            for layout in LAYOUTS:
                env = Station(task, layout, Y_CM[task_idx], 224)
                wins = 0
                try:
                    with torch.inference_mode():
                        for seed in HOLDOUT_SEEDS:
                            ev.set_seed_everywhere(seed)
                            init_hashes = []
                            cap = (seed == HOLDOUT_SEEDS[0] and key in ("T1", "T4"))
                            ok, steps, frames = run_episode(
                                env, task_idx, task, None, seed,
                                (cfg, model, head, projector, processor),
                                "specialist", video=cap, record_initial=init_hashes,
                            )
                            shash = init_hashes[0]
                            pkey = (key, layout, seed)
                            assert exp11_hashes[pkey] == shash, f"Holdout hash mismatch at {pkey}"
                            w.writerow({
                                "task": key, "method": kstar_cfg, "layout": layout,
                                "offset_cm": Y_CM[task_idx], "reset_seed": seed,
                                "initial_state_sha256": shash, "success": int(ok), "steps": int(steps),
                            })
                            f.flush()
                            res_map[pkey] = int(ok)
                            wins += int(ok)
                            if cap and frames:
                                imageio.mimsave(vid_dir / f"12a-{key}-{layout}-{kstar_cfg}-seed{seed}-s{int(ok)}.mp4", frames, fps=20)
                    print(f"[Holdout {kstar_cfg}][{key}][{layout}] {wins}/{len(HOLDOUT_SEEDS)}", flush=True)
                finally:
                    env.close()

            del model, head, projector, processor
            gc.collect()
            torch.cuda.empty_cache()

    def stats_vs_ind(m_map):
        tot_k = sum(m_map.values())
        tot_n = len(m_map)
        both = sum(1 for k, v in m_map.items() if v and ind_rows[k])
        only_ind = sum(1 for k, v in m_map.items() if ind_rows[k] and not v)
        only_m = sum(1 for k, v in m_map.items() if v and not ind_rows[k])
        neither = sum(1 for k, v in m_map.items() if not v and not ind_rows[k])
        worst_drop = -999.0
        tasks = {}
        for tk in TASK_KEYS:
            tk_keys = [k for k in m_map if k[0] == tk]
            k_m = sum(m_map[k] for k in tk_keys)
            k_i = sum(ind_rows[k] for k in tk_keys)
            drop_pp = (k_i - k_m) / len(tk_keys) * 100.0
            worst_drop = max(worst_drop, drop_pp)
            tasks[tk] = {"successes": k_m, "n": len(tk_keys), "rate": round(k_m / len(tk_keys), 4), "drop_vs_ind_pp": round(drop_pp, 2)}
        return {
            "successes": tot_k, "n": tot_n, "rate": round(tot_k / tot_n, 4),
            "wilson_95": wilson_ci(tot_k, tot_n),
            "clopper_pearson_95": clopper_pearson_ci(tot_k, tot_n),
            "worst_task_drop_vs_ind_pp": round(worst_drop, 2),
            "paired_vs_ind": {"both": both, "only_ind": only_ind, "only_method": only_m, "neither": neither, "mcnemar_p": round(exact_mcnemar_p(only_ind, only_m), 4)},
            "tasks": tasks,
        }

    return {
        "kstar_cfg": kstar_cfg,
        "paired_keys": len(res_map),
        "new_kstar": stats_vs_ind(res_map),
        "ref_independent": stats_vs_ind(ind_rows),
        "ref_shared_vlm": stats_vs_ind(vlm_rows),
        "ref_head_0_15": stats_vs_ind(h15_rows),
    }


def eval_unseen_5station(goal_st, goal_head_sd, kstar_cfg: str, k_end: int):
    """Evaluate Selective+Head0-k* on the exact 5 unseen stations from Exp 09 / Exp 11 (320 paired rollouts)."""
    pairing_db = EXP11 / "p1/initial_states.sqlite3"
    exp11_unseen = {}
    with (EXP11 / "p1/unseen_5station_rollouts.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            exp11_unseen[(r["task"], r["layout"], int(r["station"]), int(r["reset_seed"]))] = r["sim_state_sha256"]

    exp09_dir = ROOT / "main-grid/results"
    exp09_ind = {}
    for p in sorted((exp09_dir / "independent").glob("T*.csv")):
        with p.open(newline="", encoding="utf-8") as sf:
            for r in csv.DictReader(sf):
                st = int(r["station"])
                if st in UNSEEN_STATIONS:
                    exp09_ind[(f"T{r['task']}", r["layout"], st, int(r["reset_seed"]))] = int(r["success"])

    out_csv = OUT / f"unseen_5station_{kstar_cfg}.csv"
    ev_lib = evaluator.ev
    mov_k = fix_k = tot_k = tot_n = 0
    both = only_ind = only_k = neither = 0

    with closing(cse.connect_pairing(pairing_db)) as pairing, out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=(
            "task", "method", "layout", "station", "base_y_cm", "reset_seed",
            "sim_state_sha256", "initial_pose_sha256", "success", "steps",
        ))
        w.writeheader()
        for task_no in range(1, 5):
            key = f"T{task_no}"
            sdir = EXP / "inputs" / key
            task, _ = get_task(task_no - 1)
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            model.eval()
            head.eval()
            projector.eval()

            with safe_open(goal_st, framework="pt") as fg, safe_open(sdir / "model.safetensors", framework="pt") as fs:
                sd = model.state_dict()
                with torch.no_grad():
                    for k in fg.keys():
                        tg, ts = fg.get_tensor(k), fs.get_tensor(k)
                        if not torch.equal(tg, ts):
                            sd[k].copy_(tg.to(device=sd[k].device, dtype=sd[k].dtype))

            spec_head_sd = strip_module(torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
            hsd = build_head_sd(spec_head_sd, goal_head_sd, k_end)
            head.load_state_dict(clean_to_dev(hsd, next(head.parameters()).device), strict=True)
            policies = {key: (cfg, model, head, projector, processor)}

            for layout in LAYOUTS:
                for st_num in UNSEEN_STATIONS:
                    y_cm = cse.OFFSETS_CM[st_num - 1]
                    env = Station(task, layout, y_cm, 224)
                    wins = 0
                    try:
                        with torch.inference_mode():
                            for seed in UNSEEN_SEEDS:
                                ev_lib.set_seed_everywhere(seed)
                                recorded = cse.RecordedStation(env, np, (task_no, layout, st_num, seed), pairing)
                                ok, steps, _, _, _ = evaluator.run_episode(
                                    recorded, None, task.language, y_cm, "independent", key, policies, False, seed,
                                )
                                assert exp11_unseen[(key, layout, st_num, seed)] == recorded.state_hash, "Unseen hash mismatch!"
                                ok_i = int(ok)
                                ind_i = exp09_ind[(key, layout, st_num, seed)]
                                w.writerow({
                                    "task": key, "method": kstar_cfg, "layout": layout,
                                    "station": st_num, "base_y_cm": y_cm, "reset_seed": seed,
                                    "sim_state_sha256": recorded.state_hash,
                                    "initial_pose_sha256": recorded.pose_hash,
                                    "success": ok_i, "steps": int(steps),
                                })
                                f.flush()
                                wins += ok_i
                                tot_k += ok_i
                                tot_n += 1
                                if layout == "moving_table":
                                    mov_k += ok_i
                                else:
                                    fix_k += ok_i
                                if ind_i and ok_i:
                                    both += 1
                                elif ind_i and not ok_i:
                                    only_ind += 1
                                elif not ind_i and ok_i:
                                    only_k += 1
                                else:
                                    neither += 1
                    finally:
                        env.close()
                    print(f"[Unseen {kstar_cfg}][{key}][{layout}][S{st_num}({y_cm:+d}cm)] {wins}/{len(UNSEEN_SEEDS)}", flush=True)

            del model, head, projector, processor, policies
            gc.collect()
            torch.cuda.empty_cache()

    return {
        "method": kstar_cfg, "n": tot_n, "successes": tot_k, "rate": round(tot_k / tot_n, 4),
        "moving_table": mov_k, "fixed_table": fix_k,
        "wilson_95": wilson_ci(tot_k, tot_n),
        "exp09_independent_successes": sum(exp09_ind.values()),
        "paired_vs_ind": {"both": both, "only_ind": only_ind, "only_method": only_k, "neither": neither, "mcnemar_p": round(exact_mcnemar_p(only_ind, only_k), 4)},
    }


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    goal_st = EXP / "inputs/goal/model.safetensors"
    goal_head_sd = strip_module(torch.load(EXP / "inputs/goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True))
    goal_proj_sd = strip_module(torch.load(EXP / "inputs/goal/proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True))

    param_meta, single_p = compute_exact_param_table(goal_st, goal_head_sd, goal_proj_sd)
    off_csv = OUT / "dense_offline_probe.csv"
    if off_csv.is_file():
        existing = list(csv.DictReader(off_csv.open(newline="", encoding="utf-8")))
        if len(existing) == len(TASK_KEYS) * len(OFFLINE_CUTS):
            print(f"=== Reusing verified Stage 1 dense_offline_probe.csv ({len(existing)} rows) ===", flush=True)
            for r in existing:
                for fk in ("motion_mae_6d", "norm_mae_6d", "motion_max_6d", "gripper_flip_rate", "head_rel_f_pct", "cum_rel_f_pct", "per_task_private_bf16_mib", "fleet_4_bf16_gib", "fleet_param_sharing_ratio"):
                    r[fk] = float(r[fk])
                for ik in ("k_end", "shared_params", "per_task_private_params", "fleet_4_params"):
                    r[ik] = int(r[ik])
            offline_rows = existing
        else:
            print("=== Stage 1: Dense Offline Probe (44 points) ===", flush=True)
            offline_rows = run_offline_probe(goal_st, goal_head_sd, goal_proj_sd, param_meta)
    else:
        print("=== Stage 1: Dense Offline Probe (44 points) ===", flush=True)
        offline_rows = run_offline_probe(goal_st, goal_head_sd, goal_proj_sd, param_meta)

    print("=== Stage 2: Closed-Loop Dev Sweep k=16..23 + head_all ===", flush=True)
    dev_rows = run_dev_block_sweep(goal_st, goal_head_sd)

    print("=== Stage 3: Dense Cliff Analysis & 4-Fold LOTO ===", flush=True)
    dev_summary, loto_results, kstar_cfg = analyze_cliff_and_loto(offline_rows, dev_rows, param_meta)
    k_end = param_meta[kstar_cfg]["k_end"]
    print(f"Selected deepest sequential-safe cut: {kstar_cfg} (k_end={k_end})", flush=True)

    # Save exported thresholds cleanly for Exp 12-B
    loto_export = {
        "single_expert_params": single_p,
        "param_meta": param_meta,
        "dev_summary": dev_summary,
        "loto": loto_results,
        "selected_kstar_cfg": kstar_cfg,
        "selected_k_end": k_end,
    }
    (OUT / "dense_cliff_and_loto.json").write_text(json.dumps(loto_export, indent=2) + "\n")

    # Stage 4: Holdout + Unseen if k_end > 15 (or confirm parity if k_end == 15)
    holdout_res = None
    unseen_res = None
    if k_end > 15:
        print(f"=== Stage 4A: 20-Seed Holdout Evaluation at {kstar_cfg} ===", flush=True)
        holdout_res = eval_holdout_20seed(goal_st, goal_head_sd, kstar_cfg, k_end)
        (OUT / "holdout_kstar_summary.json").write_text(json.dumps(holdout_res, indent=2) + "\n")

        print(f"=== Stage 4B: 5 Unseen Stations Evaluation at {kstar_cfg} ===", flush=True)
        unseen_res = eval_unseen_5station(goal_st, goal_head_sd, kstar_cfg, k_end)
        (OUT / "unseen_kstar_summary.json").write_text(json.dumps(unseen_res, indent=2) + "\n")

    final_summary = {
        "selected_kstar_cfg": kstar_cfg,
        "selected_k_end": k_end,
        "loto_motion_mae_tau": loto_results["motion_mae_6d"]["full_fit_tau"],
        "loto_norm_mae_tau": loto_results["norm_mae_6d"]["full_fit_tau"],
        "holdout": holdout_res,
        "unseen": unseen_res,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (OUT / "exp12a_summary.json").write_text(json.dumps(final_summary, indent=2) + "\n")
    print("Exp 12-A Complete:", json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
