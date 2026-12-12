"""Replay successful native open-gripper drawer trajectories from missed contact states."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from drawer_rollin import (
    DRAWER_BODY, ROOT, TASKS, TIP, Y_CM, Station, get_task, initialize, native_state,
    public_policy, stage_checkpoint, state_sha256, trace_policy, write_demo,
)


HOOK_SEEDS = range(66600, 66680)


@dataclass
class NativeTrajectory:
    seed: int
    pose: np.ndarray
    angles: np.ndarray
    commands: np.ndarray
    engage: int


def template(seed, trace, commands):
    pull = next((row["step"] for row in trace if row["progress"] >= .018), None)
    if pull is None or pull < 76 or len(trace) - pull < 8:
        return None
    if any(row["grip"] > 0 for row in trace[56:]):
        return None
    return NativeTrajectory(
        seed, np.array([[row[k] for k in ("x", "y", "z")] for row in trace]),
        Rotation.from_rotvec([[row[k] for k in ("rx", "ry", "rz")] for row in trace]).as_matrix(),
        np.stack(commands), pull,
    )


def replay(env, seed, commands, trace, cut, digest, native):
    obs, check = initialize(env, seed)
    assert check == digest
    sim = env.env.sim
    drawer = sim.data.get_body_xpos(DRAWER_BODY).copy()
    for action in commands[:cut]:
        obs, _, done, _ = env.step(action.tolist())
        assert not done
    assert state_sha256(env) == trace[cut]["state_sha256"]
    rows = []
    first = native.engage - 28
    # Use the successful policy's pose and feedforward actions in the new drawer frame.
    for frame in range(first, len(native.pose) + 20):
        index = min(frame, len(native.pose) - 1)
        delta = drawer + native.pose[index] - sim.data.get_site_xpos(TIP)
        orient = native.angles[index] @ sim.data.get_site_xmat(TIP).T
        dr = Rotation.from_matrix(orient).as_rotvec()
        action = native.commands[index].copy()
        action[:6] += np.r_[delta * 15, dr * 2.2]
        action[:6] = np.clip(action[:6], -.8, .8)
        action[6] = -1
        rows.append((obs["agentview_image"][::-1, ::-1].copy(),
                     obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(), native_state(obs), action))
        obs, _, done, _ = env.step(action.tolist())
        if done:
            assert env.env.check_success()
            return rows
    assert not env.env.check_success()
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    output = Path(__file__).resolve().parent / "hook-rollin"
    output.mkdir()
    base = ROOT / "home-acceptance-v4/T1/round-1/checkpoint/T1"
    view = output / "source-view/T1"
    stage_checkpoint(base, view)
    policy = public_policy(view, "T1", 8)
    task, _ = get_task(0)
    env = Station(task, "fixed_table", Y_CM[0], 224)
    prototypes, misses = [], []
    saved = 0
    try:
        with (output / "attempts.jsonl").open("x", encoding="utf-8") as audit:
            for seed in HOOK_SEEDS:
                success, digest, commands, trace = trace_policy(env, policy, task.language, seed)
                with (output / f"trace-{seed}.csv").open("x", newline="") as stream:
                    writer = csv.DictWriter(stream, trace[0].keys())
                    writer.writeheader()
                    writer.writerows(trace)
                if success:
                    native = template(seed, trace, commands)
                    if native is not None:
                        prototypes.append(native)
                        np.savez_compressed(output / f"template-{seed}.npz", pose=native.pose,
                                            matrix=native.angles, commands=native.commands, engage=native.engage)
                else:
                    misses.append((seed, digest, commands, trace))
                results = []
                if len(prototypes) >= 3:
                    for miss, check, actions, missed in misses:
                        for cut in (72, 80):
                            near = np.array([missed[cut][axis] for axis in ("x", "y", "z")])
                            candidates = sorted(prototypes, key=lambda p: np.linalg.norm(p.pose[p.engage - 28] - near))
                            for model in candidates[:4]:
                                rows = replay(env, miss, actions, missed, cut, check, model)
                                results.append(dict(seed=miss, template=model.seed, cut=cut, teacher_steps=len(rows)))
                                if rows:
                                    write_demo(output / f"recovery-{miss}-{cut}.h5", rows, dict(
                                        seed=miss, task=TASKS[0], station=1, layout="fixed_table",
                                        state_format="libero_goal", success=1, teacher_success=1,
                                        template_seed=model.seed, handoff_step=cut, state_sha256=check,
                                        engagement_frame=28, teacher="native-open-hook",
                                    ))
                                    saved += 1
                                    break
                    misses.clear()
                receipt = dict(seed=seed, success=success, steps=len(trace), initial_state_sha256=digest,
                               peak=max(row["progress"] for row in trace), templates=len(prototypes),
                               recovery=results, saved=saved)
                audit.write(json.dumps(receipt) + "\n")
                audit.flush()
                print(json.dumps(receipt), flush=True)
                if saved >= args.count:
                    break
    finally:
        env.close()
    return 0 if saved >= args.count else 3


if __name__ == "__main__":
    raise SystemExit(main())
