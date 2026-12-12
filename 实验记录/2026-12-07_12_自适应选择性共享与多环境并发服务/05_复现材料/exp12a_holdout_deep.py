"""Exp 12-A Sensitivity Follow-up: 20-seed isolated holdout (82000-82019) at head_0_19 and head_0_22."""
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path

from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP11 = ROOT / "selective-sharing-20261206"
EXP = ROOT / "exp12-20261207"
OUT = EXP / "exp12a"

sys.path.insert(0, str(ROOT))
from experiments.robot.libero import run_libero_eval as ev
from qualify_experts import public_policy, run as run_episode
from stations import LAYOUTS, Y_CM, Station, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
HOLDOUT_SEEDS = tuple(range(82000, 82020))
CANDIDATES = (("head_0_19", 19), ("head_0_22", 22))


def strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def clean_to_dev(sd, dev):
    return {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in strip_module(sd).items()}


def build_head_sd(spec_head_sd, goal_head_sd, k_end: int):
    prefixes = ("model.layer_norm1.", "model.fc1.", *(f"model.mlp_resnet_blocks.{i}." for i in range(k_end + 1)))
    return {k: (goal_head_sd[k] if k.startswith(prefixes) else spec_head_sd[k]) for k in spec_head_sd}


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


def main():
    t0 = time.monotonic()
    goal_st = EXP / "inputs/goal/model.safetensors"
    goal_head_sd = strip_module(torch.load(EXP / "inputs/goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True))

    exp11_hashes = {}
    ind_rows = {}
    with (EXP11 / "p1/holdout_20seed_rollouts.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pkey = (r["task"], r["layout"], int(r["reset_seed"]))
            exp11_hashes[pkey] = r["initial_state_sha256"]
            if r["method"] == "independent":
                ind_rows[pkey] = int(r["success"])

    out_csv = OUT / "holdout_deep_rollouts.csv"
    results = {name: {} for name, _ in CANDIDATES}
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("task", "method", "k_end", "layout", "offset_cm", "reset_seed", "initial_state_sha256", "success", "steps"))
        w.writeheader()
        for task_idx, key in enumerate(TASK_KEYS):
            sdir = EXP / "inputs" / key
            task, _ = get_task(task_idx)
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            model.eval(); head.eval(); projector.eval()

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
                    for cname, k_end in CANDIDATES:
                        hsd = build_head_sd(spec_head_sd, goal_head_sd, k_end)
                        head.load_state_dict(clean_to_dev(hsd, dev), strict=True)
                        wins = 0
                        with torch.inference_mode():
                            for seed in HOLDOUT_SEEDS:
                                ev.set_seed_everywhere(seed)
                                init_hashes = []
                                ok, steps, _ = run_episode(
                                    env, task_idx, task, None, seed,
                                    (cfg, model, head, projector, processor),
                                    "specialist", video=False, record_initial=init_hashes,
                                )
                                shash = init_hashes[0]
                                pkey = (key, layout, seed)
                                assert exp11_hashes[pkey] == shash, f"Hash mismatch at {pkey} {cname}"
                                w.writerow({
                                    "task": key, "method": cname, "k_end": k_end,
                                    "layout": layout, "offset_cm": Y_CM[task_idx],
                                    "reset_seed": seed, "initial_state_sha256": shash,
                                    "success": int(ok), "steps": int(steps),
                                })
                                f.flush()
                                results[cname][pkey] = int(ok)
                                wins += int(ok)
                        print(f"[HoldoutDeep][{key}][{layout}][{cname}] {wins}/{len(HOLDOUT_SEEDS)}", flush=True)
                finally:
                    env.close()

            del model, head, projector, processor
            gc.collect(); torch.cuda.empty_cache()

    summary = {"candidates": {}, "elapsed_sec": round(time.monotonic() - t0, 1)}
    k_deploy = 15
    for cname, k_end in CANDIDATES:
        m_map = results[cname]
        tot_k = sum(m_map.values()); tot_n = len(m_map)
        both = sum(1 for k, v in m_map.items() if v and ind_rows[k])
        only_ind = sum(1 for k, v in m_map.items() if ind_rows[k] and not v)
        only_m = sum(1 for k, v in m_map.items() if v and not ind_rows[k])
        neither = sum(1 for k, v in m_map.items() if not v and not ind_rows[k])
        worst_drop = -999.0
        tasks = {}
        for tk in TASK_KEYS:
            tk_keys = [k for k in m_map if k[0] == tk]
            km = sum(m_map[k] for k in tk_keys)
            ki = sum(ind_rows[k] for k in tk_keys)
            drop_pp = (ki - km) / len(tk_keys) * 100.0
            worst_drop = max(worst_drop, drop_pp)
            tasks[tk] = {"successes": km, "n": len(tk_keys), "rate": round(km / len(tk_keys), 4), "drop_vs_ind_pp": round(drop_pp, 2)}
        passed = (worst_drop <= 5.0 + 1e-9)
        if passed:
            k_deploy = max(k_deploy, k_end)
        summary["candidates"][cname] = {
            "k_end": k_end, "successes": tot_k, "n": tot_n, "rate": round(tot_k / tot_n, 4),
            "wilson_95": wilson_ci(tot_k, tot_n),
            "worst_task_drop_vs_ind_pp": round(worst_drop, 2),
            "passed_non_inferiority_5pp": passed,
            "paired_vs_ind": {"both": both, "only_ind": only_ind, "only_method": only_m, "neither": neither, "mcnemar_p": round(exact_mcnemar_p(only_ind, only_m), 4)},
            "tasks": tasks,
        }
    summary["k_deploy"] = k_deploy
    (OUT / "holdout_deep_sensitivity.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("HOLDOUT DEEP SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
