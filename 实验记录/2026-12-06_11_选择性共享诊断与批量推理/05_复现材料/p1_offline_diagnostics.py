"""P1 Part A: Module-wise parameter distance, SVD rank analysis, linear CKA, and progressive prefix sensitivity."""
import csv
import gc
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = ROOT / "selective-sharing-20261206"
DEMOS_ROOT = ROOT / "shared-experts-20261204/demos"

sys.path.insert(0, str(ROOT))
from experiments.robot.openvla_utils import center_crop_image, normalize_proprio
from qualify_experts import public_policy
from stations import LAYOUTS, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
VLM_GROUPS = (
    "vision_featurizer",
    "vision_fused",
    "vision_projector",
    "lm_early",
    "lm_mid",
    "lm_late",
    "action_queries",
)


def group_of(k: str) -> str:
    if k == "action_queries.weight":
        return "action_queries"
    if k.startswith("vision_backbone.featurizer."):
        return "vision_featurizer"
    if k.startswith("vision_backbone.fused_featurizer."):
        return "vision_fused"
    if k.startswith("projector."):
        return "vision_projector"
    if k.startswith("language_model.model.layers."):
        lid = int(k.split(".")[3])
        if lid < 8:
            return "lm_early"
        if lid < 16:
            return "lm_mid"
        return "lm_late"
    return "other"


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute linear CKA between [N, D] representation matrices."""
    X = X.double() - X.double().mean(dim=0, keepdim=True)
    Y = Y.double() - Y.double().mean(dim=0, keepdim=True)
    hsic_xy = torch.norm(X.T @ Y, p="fro") ** 2
    hsic_xx = torch.norm(X.T @ X, p="fro") ** 2
    hsic_yy = torch.norm(Y.T @ Y, p="fro") ** 2
    denom = torch.sqrt(hsic_xx * hsic_yy).item()
    val = float(hsic_xy.item() / denom) if denom > 1e-12 else 1.0
    return min(1.0, max(0.0, val))


def sample_offline_frames(key: str, task_idx: int, per_layout: int = 32):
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


def analyze_svd_and_norms(goal_st: Path):
    svd_summary = {}
    param_rows = []
    with safe_open(goal_st, framework="pt") as fg:
        g_keys = list(fg.keys())
        for tk in TASK_KEYS:
            group_stats = {g: {"diff_tensors": 0, "total_tensors": 0, "numel": 0,
                               "diff_norm2": 0.0, "goal_norm2": 0.0,
                               "svd_2d_count": 0, "rank8_energies": [], "rank16_energies": []}
                           for g in VLM_GROUPS}
            with safe_open(EXP / "inputs" / tk / "model.safetensors", framework="pt") as fs:
                for k in g_keys:
                    g = group_of(k)
                    if g == "other":
                        continue
                    tg = fg.get_tensor(k).float()
                    ts = fs.get_tensor(k).float()
                    d = group_stats[g]
                    d["total_tensors"] += 1
                    d["numel"] += tg.numel()
                    d["goal_norm2"] += float((tg * tg).sum())
                    if not torch.equal(tg, ts):
                        d["diff_tensors"] += 1
                        delta = ts - tg
                        d["diff_norm2"] += float((delta * delta).sum())
                        if delta.ndim == 2 and min(delta.shape) >= 16:
                            s = torch.linalg.svdvals(delta)
                            s2 = s * s
                            tot = float(s2.sum().item())
                            if tot > 1e-18:
                                d["svd_2d_count"] += 1
                                d["rank8_energies"].append(float(s2[:8].sum().item() / tot))
                                d["rank16_energies"].append(float(s2[:16].sum().item() / tot))
            svd_summary[tk] = {}
            for g in VLM_GROUPS:
                d = group_stats[g]
                rel_f = (d["diff_norm2"] ** 0.5) / max(d["goal_norm2"] ** 0.5, 1e-12)
                r8 = float(np.mean(d["rank8_energies"])) if d["rank8_energies"] else None
                r16 = float(np.mean(d["rank16_energies"])) if d["rank16_energies"] else None
                svd_summary[tk][g] = {
                    "diff_tensors": d["diff_tensors"], "total_tensors": d["total_tensors"],
                    "numel": d["numel"], "rel_frobenius": rel_f,
                    "svd_2d_count": d["svd_2d_count"],
                    "rank8_energy_mean": r8, "rank16_energy_mean": r16,
                }
                param_rows.append((tk, g, d["diff_tensors"], d["numel"], rel_f, r8, r16))
    return svd_summary, param_rows


def main():
    t0 = time.monotonic()
    goal_st = EXP / "inputs/goal/model.safetensors"
    svd_path = EXP / "p1/svd_rank_analysis.json"
    if svd_path.is_file():
        print("Reusing existing p1/svd_rank_analysis.json", flush=True)
        svd_summary = json.loads(svd_path.read_text())
    else:
        print("Analyzing parameter norms and SVD rank structure...", flush=True)
        svd_summary, _ = analyze_svd_and_norms(goal_st)
        svd_path.write_text(json.dumps(svd_summary, indent=2) + "\n")
        print("Saved p1/svd_rank_analysis.json", flush=True)

    # Load Goal action_head & proprio_projector once for head/proj swap probes
    goal_head_sd = torch.load(EXP / "inputs/goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True)
    goal_proj_sd = torch.load(EXP / "inputs/goal/proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)

    mod_csv = EXP / "p1/module_metrics.csv"
    pre_csv = EXP / "p1/prefix_offline_curve.csv"

    with mod_csv.open("w", newline="", encoding="utf-8") as mf, \
         pre_csv.open("w", newline="", encoding="utf-8") as pf:
        m_writer = csv.DictWriter(mf, fieldnames=(
            "task", "module", "probe_type", "rel_frobenius", "rank8_energy", "rank16_energy",
            "motion_mae_6d", "motion_max_6d", "gripper_flip_rate", "aq_hidden_cosine", "aq_linear_cka",
        ))
        m_writer.writeheader()
        p_writer = csv.DictWriter(pf, fieldnames=(
            "task", "stage_idx", "stage_name", "shared_vlm_tensors", "shared_vlm_params",
            "shared_vlm_frac", "motion_mae_6d", "motion_max_6d", "gripper_flip_rate",
            "aq_hidden_cosine", "aq_linear_cka",
        ))
        p_writer.writeheader()

        for task_idx, key in enumerate(TASK_KEYS):
            sdir = EXP / "inputs" / key
            task, _ = get_task(task_idx)
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            model.eval()
            head.eval()
            projector.eval()

            # Cache diff tensors grouped by module
            goal_by_grp = {g: {} for g in VLM_GROUPS}
            spec_by_grp = {g: {} for g in VLM_GROUPS}
            total_vlm_params = 0
            always_equal_params = 0
            with safe_open(goal_st, framework="pt") as fg, safe_open(sdir / "model.safetensors", framework="pt") as fs:
                for k in fg.keys():
                    tg, ts = fg.get_tensor(k), fs.get_tensor(k)
                    total_vlm_params += tg.numel()
                    if torch.equal(tg, ts):
                        always_equal_params += tg.numel()
                    else:
                        g = group_of(k)
                        goal_by_grp[g][k] = tg.clone()
                        spec_by_grp[g][k] = ts.clone()

            spec_head_sd = torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
            spec_proj_sd = torch.load(sdir / "proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)
            frames = sample_offline_frames(key, task_idx, per_layout=32)

            # Pre-encode inputs once on CPU/GPU to make 18 probes per task super fast
            encoded = []
            prompt = f"In: What action should the robot take to {task.language.lower()}?\nOut:"
            for _, _, _, front, wrist, proprio in frames:
                p_im = center_crop_image(Image.fromarray(front).convert("RGB"))
                w_im = center_crop_image(Image.fromarray(wrist).convert("RGB"))
                inp = processor(prompt, p_im).to("cuda:0", dtype=torch.bfloat16)
                winp = processor(prompt, w_im).to("cuda:0", dtype=torch.bfloat16)
                inp["pixel_values"] = torch.cat([inp["pixel_values"], winp["pixel_values"]], dim=1)
                norm_p = normalize_proprio(proprio.copy(), model.norm_stats[cfg.unnorm_key]["proprio"])
                encoded.append((inp, norm_p))

            def eval_current():
                acts, hids = [], []
                with torch.inference_mode():
                    for inp, norm_p in encoded:
                        a, h = model.predict_action(
                            **inp, unnorm_key=cfg.unnorm_key, do_sample=False,
                            proprio=norm_p, proprio_projector=projector, action_head=head,
                        )
                        acts.append(a)
                        hids.append(h.reshape(-1).float().cpu())
                return np.stack(acts, axis=0), torch.stack(hids, dim=0)

            def set_vlm_groups(shared_groups):
                sd = model.state_dict()
                with torch.no_grad():
                    for g in VLM_GROUPS:
                        src = goal_by_grp[g] if g in shared_groups else spec_by_grp[g]
                        for k, tensor in src.items():
                            sd[k].copy_(tensor.to(device=sd[k].device, dtype=sd[k].dtype))

            def set_head(src_sd):
                dev = next(head.parameters()).device
                cleaned = {(k[7:] if k.startswith("module.") else k): v.to(device=dev, dtype=torch.bfloat16) for k, v in src_sd.items()}
                head.load_state_dict(cleaned, strict=True)

            def set_proj(src_sd):
                dev = next(projector.parameters()).device
                cleaned = {(k[7:] if k.startswith("module.") else k): v.to(device=dev, dtype=torch.bfloat16) for k, v in src_sd.items()}
                projector.load_state_dict(cleaned, strict=True)

            # Baseline reference
            set_vlm_groups(set())
            set_head(spec_head_sd)
            set_proj(spec_proj_sd)
            ref_acts, ref_hids = eval_current()

            def compare(acts, hids):
                diff6 = np.abs(acts[:, :, :6] - ref_acts[:, :, :6])
                mae6 = float(diff6.mean())
                max6 = float(diff6.mean(axis=(1, 2)).max())
                flip = float(((acts[:, :, 6] > 0.5) != (ref_acts[:, :, 6] > 0.5)).mean())
                cos = float(torch.nn.functional.cosine_similarity(hids, ref_hids, dim=1).mean().item())
                cka = linear_cka(hids, ref_hids)
                return mae6, max6, flip, cos, cka

            # 1. Single-module sensitivity (Leave-one-module-shared)
            for g in VLM_GROUPS:
                set_vlm_groups({g})
                set_head(spec_head_sd)
                set_proj(spec_proj_sd)
                acts, hids = eval_current()
                mae6, max6, flip, cos, cka = compare(acts, hids)
                sv = svd_summary[key][g]
                m_writer.writerow({
                    "task": key, "module": g, "probe_type": "leave_one_shared",
                    "rel_frobenius": f"{sv['rel_frobenius']:.6f}",
                    "rank8_energy": "" if sv["rank8_energy_mean"] is None else f"{sv['rank8_energy_mean']:.4f}",
                    "rank16_energy": "" if sv["rank16_energy_mean"] is None else f"{sv['rank16_energy_mean']:.4f}",
                    "motion_mae_6d": f"{mae6:.6f}", "motion_max_6d": f"{max6:.6f}",
                    "gripper_flip_rate": f"{flip:.4f}", "aq_hidden_cosine": f"{cos:.6f}", "aq_linear_cka": f"{cka:.6f}",
                })

            # Also probe swapping proprio_projector to Goal, and swapping action_head blocks 0..15 to Goal, and full Goal head
            set_vlm_groups(set())
            set_proj(goal_proj_sd)
            acts, hids = eval_current()
            mae6, max6, flip, cos, cka = compare(acts, hids)
            m_writer.writerow({
                "task": key, "module": "proprio_projector", "probe_type": "leave_one_shared",
                "rel_frobenius": "NA", "rank8_energy": "", "rank16_energy": "",
                "motion_mae_6d": f"{mae6:.6f}", "motion_max_6d": f"{max6:.6f}",
                "gripper_flip_rate": f"{flip:.4f}", "aq_hidden_cosine": f"{cos:.6f}", "aq_linear_cka": f"{cka:.6f}",
            })
            set_proj(spec_proj_sd)

            early_head_sd = {
                k: (goal_head_sd[k] if k.startswith(("model.layer_norm1", "model.fc1", *[f"model.mlp_resnet_blocks.{i}." for i in range(16)])) else spec_head_sd[k])
                for k in spec_head_sd
            }
            set_head(early_head_sd)
            acts, hids = eval_current()
            mae6, max6, flip, cos, cka = compare(acts, hids)
            m_writer.writerow({
                "task": key, "module": "action_head_blocks_0_15", "probe_type": "leave_one_shared",
                "rel_frobenius": "NA", "rank8_energy": "", "rank16_energy": "",
                "motion_mae_6d": f"{mae6:.6f}", "motion_max_6d": f"{max6:.6f}",
                "gripper_flip_rate": f"{flip:.4f}", "aq_hidden_cosine": f"{cos:.6f}", "aq_linear_cka": f"{cka:.6f}",
            })

            set_head(goal_head_sd)
            acts, hids = eval_current()
            mae6, max6, flip, cos, cka = compare(acts, hids)
            m_writer.writerow({
                "task": key, "module": "action_head_full", "probe_type": "leave_one_shared",
                "rel_frobenius": "NA", "rank8_energy": "", "rank16_energy": "",
                "motion_mae_6d": f"{mae6:.6f}", "motion_max_6d": f"{max6:.6f}",
                "gripper_flip_rate": f"{flip:.4f}", "aq_hidden_cosine": f"{cos:.6f}", "aq_linear_cka": f"{cka:.6f}",
            })
            set_head(spec_head_sd)
            mf.flush()

            # 2. Progressive prefix sharing curve
            stages = [
                ("0_none", set(), "spec", "spec"),
                ("1_vision_only", {"vision_featurizer", "vision_fused"}, "spec", "spec"),
                ("2_vision_proj", {"vision_featurizer", "vision_fused", "vision_projector"}, "spec", "spec"),
                ("3_plus_lm_early", {"vision_featurizer", "vision_fused", "vision_projector", "lm_early"}, "spec", "spec"),
                ("4_plus_lm_mid", {"vision_featurizer", "vision_fused", "vision_projector", "lm_early", "lm_mid"}, "spec", "spec"),
                ("5_full_vlm_noaq", {"vision_featurizer", "vision_fused", "vision_projector", "lm_early", "lm_mid", "lm_late"}, "spec", "spec"),
                ("6_full_vlm_plus_aq", set(VLM_GROUPS), "spec", "spec"),
                ("7_full_vlm_plus_head_early", set(VLM_GROUPS), "early", "spec"),
            ]
            for s_idx, (sname, grps, hmode, pmode) in enumerate(stages):
                set_vlm_groups(grps)
                set_head(spec_head_sd if hmode == "spec" else early_head_sd)
                set_proj(spec_proj_sd if pmode == "spec" else goal_proj_sd)
                acts, hids = eval_current()
                mae6, max6, flip, cos, cka = compare(acts, hids)
                shared_vlm_p = always_equal_params + sum(svd_summary[key][g]["numel"] for g in grps)
                shared_vlm_t = (982 - 370) + sum(svd_summary[key][g]["diff_tensors"] for g in grps)
                p_writer.writerow({
                    "task": key, "stage_idx": s_idx, "stage_name": sname,
                    "shared_vlm_tensors": shared_vlm_t, "shared_vlm_params": shared_vlm_p,
                    "shared_vlm_frac": f"{shared_vlm_p / total_vlm_params:.6f}",
                    "motion_mae_6d": f"{mae6:.6f}", "motion_max_6d": f"{max6:.6f}",
                    "gripper_flip_rate": f"{flip:.4f}", "aq_hidden_cosine": f"{cos:.6f}", "aq_linear_cka": f"{cka:.6f}",
                })
            pf.flush()
            print(f"[{key}] Offline module + prefix probes complete.", flush=True)
            del model, head, projector, processor, encoded
            gc.collect()
            torch.cuda.empty_cache()

    print(f"P1 Part A complete in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
