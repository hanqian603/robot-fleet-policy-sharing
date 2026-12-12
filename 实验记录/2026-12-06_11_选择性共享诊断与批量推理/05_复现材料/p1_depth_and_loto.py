"""P1 Part B: Closed-loop prefix depth curve on dev seeds 81000-81009 and LOTO compatibility validation."""
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = ROOT / "selective-sharing-20261206"

sys.path.insert(0, str(ROOT))
from experiments.robot.libero import run_libero_eval as ev
from qualify_experts import public_policy, run as run_episode
from stations import LAYOUTS, Y_CM, Station, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
SEEDS = tuple(range(81000, 81010))
VLM_GROUPS = (
    "vision_featurizer",
    "vision_fused",
    "vision_projector",
    "lm_early",
    "lm_mid",
    "lm_late",
    "action_queries",
)
DEPTH_CONFIGS = (
    ("2_vision_proj", {"vision_featurizer", "vision_fused", "vision_projector"}, "spec", "spec"),
    ("6_full_vlm_goal_proj", set(VLM_GROUPS), "goal", "spec"),
    ("7_full_vlm_head_0_15", set(VLM_GROUPS), "spec", "early"),
    ("8_all_goal", set(VLM_GROUPS), "goal", "goal"),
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


def clean_sd(sd, dev):
    return {(k[7:] if k.startswith("module.") else k): v.to(device=dev, dtype=torch.bfloat16) for k, v in sd.items()}


def main():
    t0 = time.monotonic()
    goal_st = EXP / "inputs/goal/model.safetensors"
    goal_head_sd = torch.load(EXP / "inputs/goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True)
    goal_proj_sd = torch.load(EXP / "inputs/goal/proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)

    # Load P0 pairing hashes to enforce strict initial_state_sha256 parity
    p0_hashes = {}
    with (EXP / "p0/closed_loop_rollouts.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p0_hashes[(row["task"], row["layout"], int(row["reset_seed"]))] = row["initial_state_sha256"]

    out_csv = EXP / "p1/depth_curve_rollouts.csv"
    summary = {"seeds": list(SEEDS), "configs": [c[0] for c in DEPTH_CONFIGS], "tasks": {}}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=(
            "task", "config", "layout", "offset_cm", "reset_seed", "initial_state_sha256", "success", "steps",
        ))
        writer.writeheader()

        for task_idx, key in enumerate(TASK_KEYS):
            sdir = EXP / "inputs" / key
            task, _ = get_task(task_idx)
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            model.eval()
            head.eval()
            projector.eval()

            goal_by_grp = {g: {} for g in VLM_GROUPS}
            spec_by_grp = {g: {} for g in VLM_GROUPS}
            with safe_open(goal_st, framework="pt") as fg, safe_open(sdir / "model.safetensors", framework="pt") as fs:
                for k in fg.keys():
                    tg, ts = fg.get_tensor(k), fs.get_tensor(k)
                    if not torch.equal(tg, ts):
                        g = group_of(k)
                        goal_by_grp[g][k] = tg.clone()
                        spec_by_grp[g][k] = ts.clone()

            spec_head_sd = torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
            spec_proj_sd = torch.load(sdir / "proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)
            early_head_sd = {
                k: (goal_head_sd[k] if k.startswith(("model.layer_norm1", "model.fc1", *[f"model.mlp_resnet_blocks.{i}." for i in range(16)])) else spec_head_sd[k])
                for k in spec_head_sd
            }

            task_res = {c[0]: {"moving_table": 0, "fixed_table": 0, "total": 0} for c in DEPTH_CONFIGS}
            for layout in LAYOUTS:
                env = Station(task, layout, Y_CM[task_idx], 224)
                try:
                    for cname, shared_grps, proj_mode, head_mode in DEPTH_CONFIGS:
                        sd = model.state_dict()
                        with torch.no_grad():
                            for g in VLM_GROUPS:
                                src = goal_by_grp[g] if g in shared_grps else spec_by_grp[g]
                                for k, tensor in src.items():
                                    sd[k].copy_(tensor.to(device=sd[k].device, dtype=sd[k].dtype))
                        projector.load_state_dict(clean_sd(spec_proj_sd if proj_mode == "spec" else goal_proj_sd,
                                                           next(projector.parameters()).device), strict=True)
                        hsd = spec_head_sd if head_mode == "spec" else (early_head_sd if head_mode == "early" else goal_head_sd)
                        head.load_state_dict(clean_sd(hsd, next(head.parameters()).device), strict=True)

                        with torch.inference_mode():
                            for seed in SEEDS:
                                ev.set_seed_everywhere(seed)
                                init_hashes = []
                                ok, steps, _ = run_episode(
                                    env, task_idx, task, None, seed,
                                    (cfg, model, head, projector, processor),
                                    "specialist", video=False, record_initial=init_hashes,
                                )
                                shash = init_hashes[0]
                                assert p0_hashes[(key, layout, seed)] == shash, f"Hash mismatch {key} {layout} {seed}"
                                writer.writerow({
                                    "task": key, "config": cname, "layout": layout,
                                    "offset_cm": Y_CM[task_idx], "reset_seed": seed,
                                    "initial_state_sha256": shash, "success": int(ok), "steps": int(steps),
                                })
                                f.flush()
                                task_res[cname][layout] += int(ok)
                                task_res[cname]["total"] += int(ok)
                        print(f"[{key}][{layout}][{cname}] {task_res[cname][layout]}/{len(SEEDS)}", flush=True)
                finally:
                    env.close()

            summary["tasks"][key] = task_res
            del model, head, projector, processor, goal_by_grp, spec_by_grp
            gc.collect()
            torch.cuda.empty_cache()

    summary["elapsed_sec"] = round(time.monotonic() - t0, 1)
    (EXP / "p1/depth_curve_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"P1 Part B complete in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
