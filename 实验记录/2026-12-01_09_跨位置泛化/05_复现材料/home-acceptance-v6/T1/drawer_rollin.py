"""Trace T1 H8 policy and branch successful teacher demonstrations on new seeds."""

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "home-acceptance"), str(ROOT / "home-acceptance-v5/T1")]

from adapt_output_layer import stage_checkpoint
from collect_corrections import DRAWER_BODY, TIP, GraspGeometry, state_sha256, write_demo
from collect_home_demos import native_state
from qualify_experts import predict, public_policy
from reference import waypoints
from stations import Station, TASKS, Y_CM, get_task


DEVELOPMENT_FAILURES = (65401, 65406, 65408, 65410, 65413)
DEVELOPMENT_CONTROLS = (65400, 65404, 65418)
COLLECTION = range(66400, 66480)


def initialize(env, seed):
    from experiments.robot.libero import run_libero_eval as ev

    obs = env.reset(seed=seed)
    digest = state_sha256(env)
    for _ in range(12):
        obs, _, done, _ = env.step(ev.get_libero_dummy_action("mergevla"))
        assert not done
    return obs, digest


def trace_policy(env, policy, language, seed):
    obs, digest = initialize(env, seed)
    sim = env.env.sim
    stages = waypoints(env, 0)
    geom = GraspGeometry(env, 1, stages)
    drawer = sim.data.get_body_xpos(DRAWER_BODY).copy()
    queue = deque()
    commands, trace = [], []
    for step in range(300):
        if not queue:
            queue.extend(predict(policy, obs, language))
        action = np.asarray(queue.popleft())
        state = geom.sample()
        tip = sim.data.get_site_xpos(TIP)
        goal = sim.data.get_body_xpos(DRAWER_BODY) + geom.offset + [-.008, -.008, .001]
        dx, dy, dz = tip - goal
        x, y, z = tip - drawer
        rx, ry, rz = Rotation.from_matrix(sim.data.get_site_xmat(TIP)).as_rotvec()
        trace.append(dict(step=step, dx=dx, dy=dy, dz=dz, angle=state.angle,
                          gap=float(np.linalg.norm(tip-goal)), progress=state.progress,
                          span=float(np.ptp(obs["robot0_gripper_qpos"])), grip=float(action[6]),
                          x=x, y=y, z=z, rx=rx, ry=ry, rz=rz,
                          state_sha256=state_sha256(env) if step % 8 == 0 else ""))
        commands.append(action.copy())
        obs, _, done, _ = env.step(action.tolist())
        if done:
            break
    assert bool(done) == bool(env.env.check_success())
    return bool(done), digest, commands, trace


def handoffs(trace, success):
    close = [row["step"] for row in trace if row["grip"] > 0 and
             (row["step"] == 0 or trace[row["step"] - 1]["grip"] <= 0)]
    near = [row for row in trace if row["step"] % 8 == 0 and .012 < row["gap"] < .075 and row["progress"] < .012]
    missed_closes = [
        step for step in close if trace[step]["progress"] < .012 and trace[step]["gap"] < .13
        and max(row["progress"] for row in trace[step:step + 24]) < .025
    ]
    if missed_closes:
        step = missed_closes[0]
        boundary = step // 8 * 8
        return sorted({boundary, max(8, boundary - 8), min(len(trace) - 8, boundary + 16)})
    if not success and near:
        return [near[0]["step"], min(near, key=lambda row: row["gap"])["step"]]
    return []


def recover(env, seed, commands, trace, cut, digest):
    obs, check = initialize(env, seed)
    assert check == digest
    for action in commands[:cut]:
        obs, _, done, _ = env.step(action.tolist())
        assert not done
    if trace[cut]["state_sha256"]:
        assert state_sha256(env) == trace[cut]["state_sha256"]
    sim = env.env.sim
    stages = waypoints(env, 0)
    align, orientation, _, _ = stages[1]
    diff = sim.data.get_site_xpos(TIP) - align
    angle = Rotation.from_matrix(orientation @ sim.data.get_site_xmat(TIP).T).magnitude()
    # Direct in-place alignment keeps control close to the student trajectory.
    # For an unsafe approach angle or behind-handle state, use the reference retreat.
    start = 1 if np.linalg.norm(diff) < .13 and diff[1] > -.014 and angle < .45 else 0
    rows, phases = [], []
    for phase, (goal, orientation, grip, count) in enumerate(stages):
        if phase < start:
            continue
        for step in range(count):
            dp = goal - sim.data.get_site_xpos(TIP)
            dr = Rotation.from_matrix(orientation @ sim.data.get_site_xmat(TIP).T).as_rotvec()
            action = np.r_[np.clip(dp * 13, -.7, .7), np.clip(dr * 2.2, -.7, .7), grip]
            rows.append((obs["agentview_image"][::-1, ::-1].copy(),
                         obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
                         native_state(obs), action))
            phases.append(phase)
            obs, _, done, _ = env.step(action.tolist())
            if done:
                assert env.env.check_success()
                return rows, phases, start
            if phase < 2 and step >= 5 and np.linalg.norm(dp) < .008 and np.linalg.norm(dr) < .09:
                break
    assert not env.env.check_success()
    return [], [], start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--count", default=48, type=int)
    args = parser.parse_args()
    work = Path(__file__).resolve().parent
    output = work / ("diagnostic" if args.diagnostic else "rollin")
    output.mkdir()
    base = ROOT / "home-acceptance-v4/T1/round-1/checkpoint/T1"
    view = output / "source-view/T1"
    stage_checkpoint(base, view)
    policy = public_policy(view, "T1", 8)
    task, _ = get_task(0)
    seeds = DEVELOPMENT_FAILURES + DEVELOPMENT_CONTROLS if args.diagnostic else COLLECTION
    saved = 0
    env = Station(task, "fixed_table", Y_CM[0], 224)
    try:
        with (output / "attempts.jsonl").open("x", encoding="utf-8") as audit:
            for seed in seeds:
                success, digest, commands, trace = trace_policy(env, policy, task.language, seed)
                with (output / f"trace-{seed}.csv").open("x", newline="") as stream:
                    writer = csv.DictWriter(stream, trace[0].keys())
                    writer.writeheader()
                    writer.writerows(trace)
                cuts = handoffs(trace, success)
                results = []
                # Diagnostic seeds are never used to write supervised demonstrations.
                if not args.diagnostic:
                    for cut in cuts:
                        rows, phases, start = recover(env, seed, commands, trace, cut, digest)
                        results.append(dict(cut=cut, teacher_steps=len(rows), start_phase=start))
                        if rows:
                            assert seed in COLLECTION
                            write_demo(output / f"recovery-{seed}-{cut}.h5", rows, dict(
                                seed=seed, task=TASKS[0], station=1, layout="fixed_table",
                                state_format="libero_goal", success=1, teacher_success=1,
                                teacher_phase=np.asarray(phases, dtype=np.int8), handoff_step=cut,
                                student_success=int(success), state_sha256=digest,
                            ))
                            saved += 1
                receipt = dict(seed=seed, initial_state_sha256=digest, success=success,
                               steps=len(trace), peak=max(row["progress"] for row in trace),
                               min_gap=min(row["gap"] for row in trace), cuts=cuts, recovery=results, saved=saved)
                audit.write(json.dumps(receipt) + "\n")
                audit.flush()
                print(json.dumps(receipt), flush=True)
                if saved >= args.count:
                    break
    finally:
        env.close()
    return 0 if args.diagnostic or saved >= args.count else 3


if __name__ == "__main__":
    raise SystemExit(main())
