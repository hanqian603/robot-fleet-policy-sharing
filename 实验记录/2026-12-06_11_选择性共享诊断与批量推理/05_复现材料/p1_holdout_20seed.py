"""P1 Part C1: 20-seed strictly isolated holdout (82000-82019) paired evaluation."""
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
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
SEEDS = tuple(range(82000, 82020))
METHODS = ("independent", "shared_vlm_zero_retrain", "selective_shared_head_0_15")


def clean_sd(sd, dev):
    return {(k[7:] if k.startswith("module.") else k): v.to(device=dev, dtype=torch.bfloat16) for k, v in sd.items()}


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
    total = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n) * 2.0
    return min(1.0, total)


def main():
    t0 = time.monotonic()
    goal_st = EXP / "inputs/goal/model.safetensors"
    goal_head_sd = torch.load(EXP / "inputs/goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True)

    out_csv = EXP / "p1/holdout_20seed_rollouts.csv"
    video_dir = EXP / "p1/videos_holdout"
    video_dir.mkdir(parents=True, exist_ok=True)
    pairing = {}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=(
            "task", "method", "layout", "offset_cm", "reset_seed", "initial_state_sha256", "success", "steps",
        ))
        writer.writeheader()

        for task_idx, key in enumerate(TASK_KEYS):
            sdir = EXP / "inputs" / key
            task, _ = get_task(task_idx)
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            model.eval()
            head.eval()
            projector.eval()

            goal_diff, spec_diff = {}, {}
            with safe_open(goal_st, framework="pt") as fg, safe_open(sdir / "model.safetensors", framework="pt") as fs:
                for k in fg.keys():
                    tg, ts = fg.get_tensor(k), fs.get_tensor(k)
                    if not torch.equal(tg, ts):
                        goal_diff[k] = tg.clone()
                        spec_diff[k] = ts.clone()

            spec_head_sd = torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
            early_head_sd = {
                k: (goal_head_sd[k] if k.startswith(("model.layer_norm1", "model.fc1", *[f"model.mlp_resnet_blocks.{i}." for i in range(16)])) else spec_head_sd[k])
                for k in spec_head_sd
            }

            for layout in LAYOUTS:
                env = Station(task, layout, Y_CM[task_idx], 224)
                try:
                    for method in METHODS:
                        sd = model.state_dict()
                        vlm_src = spec_diff if method == "independent" else goal_diff
                        with torch.no_grad():
                            for k, tensor in vlm_src.items():
                                sd[k].copy_(tensor.to(device=sd[k].device, dtype=sd[k].dtype))
                        hsd = early_head_sd if method == "selective_shared_head_0_15" else spec_head_sd
                        head.load_state_dict(clean_sd(hsd, next(head.parameters()).device), strict=True)

                        wins = 0
                        with torch.inference_mode():
                            for seed in SEEDS:
                                ev.set_seed_everywhere(seed)
                                init_hashes = []
                                cap = (seed == SEEDS[0] and key in ("T1", "T4"))
                                ok, steps, frames = run_episode(
                                    env, task_idx, task, None, seed,
                                    (cfg, model, head, projector, processor),
                                    "specialist", video=cap, record_initial=init_hashes,
                                )
                                shash = init_hashes[0]
                                pkey = (key, layout, seed)
                                if pkey in pairing:
                                    assert pairing[pkey] == shash, f"Hash mismatch at {pkey} {method}"
                                else:
                                    pairing[pkey] = shash
                                writer.writerow({
                                    "task": key, "method": method, "layout": layout,
                                    "offset_cm": Y_CM[task_idx], "reset_seed": seed,
                                    "initial_state_sha256": shash, "success": int(ok), "steps": int(steps),
                                })
                                f.flush()
                                wins += int(ok)
                                if cap and frames:
                                    imageio.mimsave(video_dir / f"{key}-{layout}-{method}-seed{seed}-s{int(ok)}.mp4", frames, fps=20)
                        print(f"[{key}][{layout}][{method}] {wins}/{len(SEEDS)}", flush=True)
                finally:
                    env.close()

            del model, head, projector, processor, goal_diff, spec_diff
            gc.collect()
            torch.cuda.empty_cache()

    # Summarize paired statistics
    rows = list(csv.DictReader(out_csv.open(newline="", encoding="utf-8")))
    by_method = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    ind_map = {(r["task"], r["layout"], int(r["reset_seed"])): int(r["success"]) for r in by_method["independent"]}

    summary = {"seeds": list(SEEDS), "paired_keys": len(pairing), "methods": {}, "elapsed_sec": round(time.monotonic() - t0, 1)}
    for m in METHODS:
        m_rows = by_method[m]
        tot_k = sum(int(r["success"]) for r in m_rows)
        tot_n = len(m_rows)
        task_stats = {}
        worst_drop_pp = -999.0
        for tk in TASK_KEYS:
            t_rows = [r for r in m_rows if r["task"] == tk]
            tk_k = sum(int(r["success"]) for r in t_rows)
            tk_n = len(t_rows)
            ind_k = sum(ind_map[(r["task"], r["layout"], int(r["reset_seed"]))] for r in t_rows)
            drop_pp = (ind_k - tk_k) / tk_n * 100.0
            worst_drop_pp = max(worst_drop_pp, drop_pp)
            per_layout = {}
            for ly in LAYOUTS:
                l_rows = [r for r in t_rows if r["layout"] == ly]
                per_layout[ly] = sum(int(r["success"]) for r in l_rows)
            task_stats[tk] = {
                "successes": tk_k, "n": tk_n, "rate": round(tk_k / tk_n, 4),
                "ci_95": wilson_ci(tk_k, tk_n), "drop_vs_ind_pp": round(drop_pp, 2),
                **per_layout,
            }
        # Paired McNemar vs independent
        both = only_ind = only_m = neither = 0
        for r in m_rows:
            a = ind_map[(r["task"], r["layout"], int(r["reset_seed"]))]
            b = int(r["success"])
            if a and b:
                both += 1
            elif a and not b:
                only_ind += 1
            elif not a and b:
                only_m += 1
            else:
                neither += 1
        summary["methods"][m] = {
            "successes": tot_k, "n": tot_n, "rate": round(tot_k / tot_n, 4),
            "ci_95": wilson_ci(tot_k, tot_n),
            "worst_task_drop_vs_ind_pp": round(worst_drop_pp, 2),
            "paired_vs_ind": {"both": both, "only_ind": only_ind, "only_method": only_m,
                              "neither": neither, "mcnemar_p": round(exact_mcnemar_p(only_ind, only_m), 4)},
            "tasks": task_stats,
        }
    (EXP / "p1/holdout_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
