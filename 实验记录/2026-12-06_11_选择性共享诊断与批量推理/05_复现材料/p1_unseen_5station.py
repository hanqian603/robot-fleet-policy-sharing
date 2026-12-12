"""P1 Part C2: Evaluate winning selective-shared policy on 5 unseen stations (-12,-6,0,+6,+12) using Exp 09 paired seeds."""
import csv
import gc
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from shutil import copyfile

import numpy as np
from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = ROOT / "selective-sharing-20261206"

sys.path.insert(0, str(ROOT))
import cross_station_eval as cse
import eval_stations as evaluator
from qualify_experts import public_policy
from stations import LAYOUTS, Station, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
UNSEEN_STATIONS = (1, 3, 5, 7, 9)  # -12, -6, 0, +6, +12 cm
SEEDS = tuple(range(64000, 64008))


def clean_sd(sd, dev):
    return {(k[7:] if k.startswith("module.") else k): v.to(device=dev, dtype=torch.bfloat16) for k, v in sd.items()}


def main():
    t0 = time.monotonic()
    holdout_sum = json.loads((EXP / "p1/holdout_summary.json").read_text())
    sel_drop = holdout_sum["methods"]["selective_shared_head_0_15"]["worst_task_drop_vs_ind_pp"]
    vlm_drop = holdout_sum["methods"]["shared_vlm_zero_retrain"]["worst_task_drop_vs_ind_pp"]
    # Choose deepest variant that passed non-inferiority on 20-seed holdout (or better of the two)
    chosen_method = "selective_shared_head_0_15" if sel_drop <= 5.0 else "shared_vlm_zero_retrain"
    print(f"Selected method for 5-station unseen eval: {chosen_method} (sel_drop={sel_drop}pp, vlm_drop={vlm_drop}pp)", flush=True)

    pairing_db = EXP / "p1/initial_states.sqlite3"
    if not pairing_db.exists():
        copyfile(ROOT / "main-grid/results/initial_states.sqlite3", pairing_db)

    goal_st = EXP / "inputs/goal/model.safetensors"
    goal_head_sd = torch.load(EXP / "inputs/goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True)
    ev = evaluator.ev

    out_csv = EXP / "p1/unseen_5station_rollouts.csv"
    with closing(cse.connect_pairing(pairing_db)) as pairing, out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=(
            "task", "method", "layout", "station", "base_y_cm", "reset_seed",
            "sim_state_sha256", "initial_pose_sha256", "success", "steps",
            "failure_label", "failure_evidence",
        ))
        writer.writeheader()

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

            if chosen_method == "selective_shared_head_0_15":
                spec_head_sd = torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
                early_head_sd = {
                    k: (goal_head_sd[k] if k.startswith(("model.layer_norm1", "model.fc1", *[f"model.mlp_resnet_blocks.{i}." for i in range(16)])) else spec_head_sd[k])
                    for k in spec_head_sd
                }
                head.load_state_dict(clean_sd(early_head_sd, next(head.parameters()).device), strict=True)

            policy_tuple = (cfg, model, head, projector, processor)
            policies = {key: policy_tuple}

            for layout in LAYOUTS:
                for st_num in UNSEEN_STATIONS:
                    y_cm = cse.OFFSETS_CM[st_num - 1]
                    env = Station(task, layout, y_cm, 224)
                    wins = 0
                    try:
                        with torch.inference_mode():
                            for seed in SEEDS:
                                ev.set_seed_everywhere(seed)
                                recorded = cse.RecordedStation(env, np, (task_no, layout, st_num, seed), pairing)
                                success, steps, _, _, _ = evaluator.run_episode(
                                    recorded, None, task.language, y_cm, "independent", key, policies, False, seed,
                                )
                                flabel, fevid = recorded.diagnostics(success)
                                writer.writerow({
                                    "task": key, "method": chosen_method, "layout": layout,
                                    "station": st_num, "base_y_cm": y_cm, "reset_seed": seed,
                                    "sim_state_sha256": recorded.state_hash,
                                    "initial_pose_sha256": recorded.pose_hash,
                                    "success": int(success), "steps": int(steps),
                                    "failure_label": flabel, "failure_evidence": fevid,
                                })
                                f.flush()
                                wins += int(success)
                    finally:
                        env.close()
                    print(f"[{key}][{layout}][S{st_num}({y_cm:+d}cm)] {wins}/{len(SEEDS)}", flush=True)

            del model, head, projector, processor, policies, policy_tuple
            gc.collect()
            torch.cuda.empty_cache()

    # Compare against Exp 09 archived independent & merged_goal_base on exact same 320 episodes
    exp09_dir = ROOT / "main-grid/results"
    exp09_ind, exp09_mg = {}, {}
    for m_name, target in (("independent", exp09_ind), ("merged_goal_base", exp09_mg)):
        for p in sorted((exp09_dir / m_name).glob("T*.csv")):
            with p.open(newline="", encoding="utf-8") as sf:
                for r in csv.DictReader(sf):
                    st = int(r["station"])
                    if st in UNSEEN_STATIONS:
                        target[(f"T{r['task']}", r["layout"], st, int(r["reset_seed"]))] = int(r["success"])

    new_rows = list(csv.DictReader(out_csv.open(newline="", encoding="utf-8")))
    tot_k = sum(int(r["success"]) for r in new_rows)
    mov_k = sum(int(r["success"]) for r in new_rows if r["layout"] == "moving_table")
    fix_k = sum(int(r["success"]) for r in new_rows if r["layout"] == "fixed_table")

    summary = {
        "chosen_method": chosen_method,
        "unseen_offsets_cm": [cse.OFFSETS_CM[s - 1] for s in UNSEEN_STATIONS],
        "n_episodes": len(new_rows),
        "chosen_successes": tot_k,
        "chosen_moving": mov_k,
        "chosen_fixed": fix_k,
        "exp09_independent_successes": sum(exp09_ind.values()),
        "exp09_merged_goal_base_successes": sum(exp09_mg.values()),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (EXP / "p1/unseen_5station_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
