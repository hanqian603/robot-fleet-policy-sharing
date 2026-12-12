"""Compare approach and lift on a fixed-table development seed after training."""
from collections import deque
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "home-acceptance")]
from collect_corrections import GraspGeometry, state_sha256
from experiments.robot import openvla_utils
from qualify_experts import predict, public_policy
from reference import waypoints
from stations import Station, Y_CM, get_task


def trace(policy, task, path, seed=65441):
    env = Station(task, "fixed_table", Y_CM[3], 224)
    try:
        obs = env.reset(seed=seed)
        initial = state_sha256(env)
        for _ in range(12):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        geometry = GraspGeometry(env, 4, waypoints(env, 3))
        pending = deque()
        rows = []
        success = False
        for step in range(300):
            if not pending:
                pending.extend(predict(policy, obs, task.language))
            action = np.asarray(pending.popleft())
            state = geometry.sample()
            rows.append((step, state.gap, state.progress, *action))
            obs, _, success, _ = env.step(action.tolist())
            if success:
                break
        assert bool(success) == bool(env.env.check_success())
        with path.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("step", "gap_m", "lift_m", "x", "y", "z", "rx", "ry", "rz", "grip"))
            writer.writerows(rows)
        return {"initial_sha256": initial, "success": bool(success), "steps": len(rows),
                "min_gap_m": min(r[1] for r in rows), "peak_lift_m": max(r[2] for r in rows),
                "mean_first_xyz": np.asarray(rows[:8])[:, 3:6].mean(axis=0).tolist(),
                "first_close": next((r[0] for r in rows if r[-1] > 0), None)}
    finally:
        env.close()


def main():
    openvla_utils.model_is_on_hf_hub = lambda _: False
    openvla_utils.update_auto_map = lambda _: None
    openvla_utils.check_model_logic_mismatch = lambda _: None
    task, _ = get_task(3)
    stage = Path(__file__).resolve().parent / "T4"
    initial = None
    configs = {"original": ROOT / "repaired-experts/T4",
               "two-block": stage / "head-training/head-400/checkpoint/T4",
               "eight-block": stage / "consistent-teacher/head-720/checkpoint/T4"}
    for label, checkpoint in configs.items():
        policy = public_policy(checkpoint, "T4", 8)
        result = trace(policy, task, stage / f"trace-{label}-65441.csv")
        initial = initial or result["initial_sha256"]
        assert result["initial_sha256"] == initial
        print(json.dumps({"candidate": label, **result}), flush=True)
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
