"""Compute exact parameter counts (without double-counting) and 4-fold LOTO compatibility validation."""
import csv
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = ROOT / "selective-sharing-20261206"
TASK_KEYS = ("T1", "T2", "T3", "T4")


def spearman_corr(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def pearson_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / denom) if denom > 1e-12 else 0.0


def main():
    goal_st = EXP / "inputs/goal/model.safetensors"
    with safe_open(goal_st, framework="pt") as fg:
        vlm_group_params = {}
        total_vlm_params = 0
        for k in fg.keys():
            n = fg.get_tensor(k).numel()
            total_vlm_params += n
            if k == "action_queries.weight":
                g = "action_queries"
            elif k.startswith("vision_backbone.featurizer."):
                g = "vision_featurizer"
            elif k.startswith("vision_backbone.fused_featurizer."):
                g = "vision_fused"
            elif k.startswith("projector."):
                g = "vision_projector"
            elif k.startswith("language_model.model.layers."):
                lid = int(k.split(".")[3])
                g = "lm_early" if lid < 8 else ("lm_mid" if lid < 16 else "lm_late")
            else:
                g = "other"
            vlm_group_params[g] = vlm_group_params.get(g, 0) + n

    goal_head_sd = torch.load(EXP / "inputs/goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True)
    goal_proj_sd = torch.load(EXP / "inputs/goal/proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)
    head_early_params = sum(
        v.numel() for k, v in goal_head_sd.items()
        if k.startswith(("model.layer_norm1", "model.fc1", *[f"model.mlp_resnet_blocks.{i}." for i in range(16)]))
    )
    head_total_params = sum(v.numel() for v in goal_head_sd.values())
    head_late_params = head_total_params - head_early_params
    proj_params = sum(v.numel() for v in goal_proj_sd.values())
    single_expert_params = total_vlm_params + proj_params + head_total_params

    # Exact fleet params (4 experts) for each architecture
    def fleet_stats(shared_vlm_p, shared_proj, shared_head_p):
        unshared_vlm_p = total_vlm_params - shared_vlm_p
        unshared_proj_p = 0 if shared_proj else proj_params
        unshared_head_p = head_total_params - shared_head_p
        shared_total = shared_vlm_p + (proj_params if shared_proj else 0) + shared_head_p
        per_task_private = unshared_vlm_p + unshared_proj_p + unshared_head_p
        fleet_total = shared_total + 4 * per_task_private
        return {
            "shared_params": shared_total,
            "per_task_private_params": per_task_private,
            "fleet_4_params": fleet_total,
            "fleet_4_bf16_gib": round(fleet_total * 2 / (1024 ** 3), 4),
            "fleet_param_sharing_ratio": round(1.0 - fleet_total / (4 * single_expert_params), 4),
        }

    configs_meta = {
        "0_none": fleet_stats(0, False, 0),
        "2_vision_proj": fleet_stats(
            vlm_group_params["other"] + vlm_group_params["vision_featurizer"] + vlm_group_params["vision_fused"] + vlm_group_params["vision_projector"],
            False, 0,
        ),
        "6_full_vlm_plus_aq": fleet_stats(total_vlm_params, False, 0),
        "6_full_vlm_goal_proj": fleet_stats(total_vlm_params, True, 0),
        "7_full_vlm_head_0_15": fleet_stats(total_vlm_params, False, head_early_params),
        "8_all_goal": fleet_stats(total_vlm_params, True, head_total_params),
    }

    # Gather closed-loop scores per (task, config) on dev seeds 81000-81009
    p0_sum = json.loads((EXP / "p0/summary.json").read_text())
    p1_sum = json.loads((EXP / "p1/depth_curve_summary.json").read_text())
    closed = {tk: {} for tk in TASK_KEYS}
    for tk in TASK_KEYS:
        closed[tk]["0_none"] = p0_sum["tasks"][tk]["closed_loop"]["spec_vlm__spec_aq__spec_head"]["total"] / 20.0
        closed[tk]["6_full_vlm_plus_aq"] = p0_sum["tasks"][tk]["closed_loop"]["goal_vlm__goal_aq__spec_head"]["total"] / 20.0
        for cname in ("2_vision_proj", "6_full_vlm_goal_proj", "7_full_vlm_head_0_15", "8_all_goal"):
            closed[tk][cname] = p1_sum["tasks"][tk][cname]["total"] / 20.0

    # Read offline module_metrics and prefix_offline_curve
    mod_metrics = {}
    with (EXP / "p1/module_metrics.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mod_metrics[(r["task"], r["module"])] = r
    prefix_metrics = {}
    with (EXP / "p1/prefix_offline_curve.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prefix_metrics[(r["task"], r["stage_name"])] = r

    # Build paired (offline_metric, closed_drop) pairs across configs that have offline probes
    # Map closed-loop config -> offline probe representation
    records = []
    for tk in TASK_KEYS:
        base_rate = closed[tk]["0_none"]
        # Prefix stages
        for cname, stage in (("2_vision_proj", "2_vision_proj"),
                             ("6_full_vlm_plus_aq", "6_full_vlm_plus_aq"),
                             ("7_full_vlm_head_0_15", "7_full_vlm_plus_head_early")):
            pm = prefix_metrics[(tk, stage)]
            records.append({
                "task": tk, "config": cname,
                "motion_mae_6d": float(pm["motion_mae_6d"]),
                "one_minus_cka": 1.0 - float(pm["aq_linear_cka"]),
                "closed_rate": closed[tk][cname],
                "drop_pp": (base_rate - closed[tk][cname]) * 100.0,
                "safe_delta_5pp": int((base_rate - closed[tk][cname]) <= 0.05 + 1e-9),
            })
        # Also include 8_all_goal using action_head_full probe
        hm = mod_metrics[(tk, "action_head_full")]
        records.append({
            "task": tk, "config": "8_all_goal",
            "motion_mae_6d": float(hm["motion_mae_6d"]),
            "one_minus_cka": 1.0 - float(hm["aq_linear_cka"]),
            "closed_rate": closed[tk]["8_all_goal"],
            "drop_pp": (base_rate - closed[tk]["8_all_goal"]) * 100.0,
            "safe_delta_5pp": int((base_rate - closed[tk]["8_all_goal"]) <= 0.05 + 1e-9),
        })

    # 4-fold LOTO: learn midpoint threshold on motion_mae_6d from 3 tasks to predict safe_delta_5pp on held-out 4th task
    loto_folds = []
    correct_total = 0
    count_total = 0
    for held_tk in TASK_KEYS:
        train_recs = [r for r in records if r["task"] != held_tk]
        test_recs = [r for r in records if r["task"] == held_tk]
        safe_max = max(r["motion_mae_6d"] for r in train_recs if r["safe_delta_5pp"] == 1)
        unsafe_min = min(r["motion_mae_6d"] for r in train_recs if r["safe_delta_5pp"] == 0)
        tau = 0.5 * (safe_max + unsafe_min)
        preds = []
        fold_correct = 0
        for r in test_recs:
            pred = int(r["motion_mae_6d"] <= tau)
            ok = int(pred == r["safe_delta_5pp"])
            fold_correct += ok
            preds.append({"config": r["config"], "mae": r["motion_mae_6d"], "pred_safe": pred,
                          "actual_safe": r["safe_delta_5pp"], "drop_pp": round(r["drop_pp"], 2), "correct": ok})
        correct_total += fold_correct
        count_total += len(test_recs)
        loto_folds.append({
            "held_out_task": held_tk, "train_safe_max_mae": safe_max,
            "train_unsafe_min_mae": unsafe_min, "threshold_tau": tau,
            "accuracy": fold_correct / len(test_recs), "predictions": preds,
        })

    # Correlations across records
    maes = [r["motion_mae_6d"] for r in records]
    drops = [r["drop_pp"] for r in records]
    ckas = [r["one_minus_cka"] for r in records]

    # Also compute rel_frobenius vs single-module motion_mae_6d correlation across 7 VLM groups x 4 tasks = 28 points
    vlm_rel_f, vlm_mae = [], []
    for tk in TASK_KEYS:
        for g in ("vision_featurizer", "vision_fused", "vision_projector", "lm_early", "lm_mid", "lm_late", "action_queries"):
            r = mod_metrics[(tk, g)]
            vlm_rel_f.append(float(r["rel_frobenius"]))
            vlm_mae.append(float(r["motion_mae_6d"]))

    out = {
        "component_params": {
            "total_vlm_params": total_vlm_params,
            "vlm_group_params": vlm_group_params,
            "proprio_projector_params": proj_params,
            "action_head_total_params": head_total_params,
            "action_head_blocks_0_15_params": head_early_params,
            "action_head_blocks_16_23_out_params": head_late_params,
            "single_expert_total_params": single_expert_params,
        },
        "configs_fleet_footprint": configs_meta,
        "closed_loop_dev_rates": closed,
        "correlations": {
            "offline_mae_vs_closed_drop_spearman": spearman_corr(maes, drops),
            "offline_mae_vs_closed_drop_pearson": pearson_corr(maes, drops),
            "one_minus_cka_vs_closed_drop_spearman": spearman_corr(ckas, drops),
            "vlm_rel_frobenius_vs_module_mae_spearman": spearman_corr(vlm_rel_f, vlm_mae),
            "vlm_rel_frobenius_vs_module_mae_pearson": pearson_corr(vlm_rel_f, vlm_mae),
        },
        "loto_validation": {
            "overall_accuracy": correct_total / count_total,
            "correct": correct_total,
            "total": count_total,
            "folds": loto_folds,
        },
    }
    (EXP / "p1/loto_validation.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
