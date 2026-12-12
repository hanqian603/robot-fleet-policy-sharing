"""Collect successful home-station demonstrations with the Goal input convention."""
import argparse
import json
from collections import deque
from pathlib import Path

import h5py
import numpy as np

from qualify_experts import predict, public_policy
from reference import episode
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task


def native_state(obs):
    from experiments.robot.libero.libero_utils import quat2axisangle

    return np.r_[obs["robot0_eef_pos"],
                 quat2axisangle(obs["robot0_eef_quat"].copy()),
                 obs["robot0_gripper_qpos"]]


def goal_demonstration(env, task, seed, policy, task_idx=None, prefix_policy=None,
                       prefix_steps=(32, 48, 64, 80, 96), bottle_alignment=False):
    from experiments.robot.libero import run_libero_eval as ev

    obs = env.reset(seed=seed)
    for _ in range(12):
        obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
    assert not env.env.check_success()
    pending = deque()
    rows = []
    prefix = int(np.random.default_rng(seed).choice(prefix_steps))
    limit = 300 if task_idx is None else prefix
    for step in range(limit):
        if prefix_policy is not None and step == prefix:
            pending.clear()
        if not pending:
            active = prefix_policy if prefix_policy is not None and step < prefix else policy
            pending.extend(predict(active, obs, task.language))
        action = np.asarray(pending.popleft())
        assert action.shape == (7,) and np.isfinite(action).all()
        if prefix_policy is None or step >= prefix:
            rows.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(),
                         native_state(obs), action.copy()))
        obs, _, done, _ = env.step(action.tolist())
        if done:
            break
    assert bool(done) == bool(env.env.check_success())
    if not done and task_idx is not None:
        ok, correction, _ = episode(
            env, task_idx, seed, record=True, compact=True, encode_state=native_state, observation=obs,
            bottle_alignment=bottle_alignment,
        )
        return ok, correction
    return bool(done and rows), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", choices=("script", "goal", "recover", "goal-recovery"))
    parser.add_argument("task", type=int, choices=range(1, 5))
    parser.add_argument("--out", type=Path, default=Path("training-data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/goal"))
    parser.add_argument("--checkpoint-key", default="libero_goal")
    parser.add_argument("--prefix-checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--attempts", type=int, default=60)
    parser.add_argument("--start", type=int, default=53000)
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=LAYOUTS)
    parser.add_argument("--offset-cm", type=int, choices=range(-12, 13, 3),
                        help="Collect nine-station reference demonstrations on the reserved seed range")
    parser.add_argument("--handoff-steps", type=int, nargs="+", default=[32, 48, 64, 80, 96])
    parser.add_argument("--bottle-alignment", action="store_true")
    args = parser.parse_args()
    lower, upper = (50000, 60000) if args.offset_cm is None else (71000, 76000)
    if not lower <= args.start < args.start + args.attempts < upper or not 0 < args.count <= args.attempts:
        parser.error(f"Use a positive count and attempts within the training seed range [{lower}, {upper}).")
    assert (args.prefix_checkpoint is not None) == (args.teacher == "goal-recovery")
    assert all(1 <= step < 300 for step in args.handoff_steps)
    assert not args.bottle_alignment or (args.teacher == "recover" and args.task == 4)
    idx = args.task - 1
    offset_cm = Y_CM[idx] if args.offset_cm is None else args.offset_cm
    task, _ = get_task(idx)
    goal = public_policy(args.checkpoint, args.checkpoint_key) if args.teacher != "script" else None
    prefix = public_policy(args.prefix_checkpoint, f"T{args.task}") if args.prefix_checkpoint else None
    for layout in args.layouts:
        dest = args.out / layout / f"T{args.task}"
        dest.mkdir(parents=True, exist_ok=True)
        env = Station(task, layout, offset_cm, 224)
        complete = 0
        try:
            for seed in range(args.start, args.start + args.attempts):
                if args.teacher == "script":
                    ok, rows, _ = episode(env, idx, seed, record=True, compact=True, encode_state=native_state)
                else:
                    ok, rows = goal_demonstration(
                        env, task, seed, goal, idx if args.teacher == "recover" else None, prefix,
                        args.handoff_steps, args.bottle_alignment,
                    )
                print(json.dumps(dict(task=args.task, layout=layout, teacher=args.teacher,
                                      offset_cm=offset_cm, seed=seed, success=int(ok), steps=len(rows))), flush=True)
                if ok:
                    path = dest / f"{args.teacher}-{seed}.h5"
                    partial = path.with_suffix(".partial")
                    with h5py.File(partial, "x") as file:
                        for col, name in enumerate(("front", "wrist", "proprio", "action")):
                            file.create_dataset(name, data=np.stack([row[col] for row in rows]), compression="lzf")
                        file.attrs.update(task=TASKS[idx], layout=layout, station=args.task, seed=seed,
                                          teacher=args.teacher, success=1, state_format="libero_goal",
                                          offset_cm=offset_cm,
                                          handoff_steps=np.asarray(args.handoff_steps),
                                          bottle_alignment=args.bottle_alignment)
                    partial.rename(path)
                    complete += 1
                    if complete == args.count:
                        break
        finally:
            env.close()
        if complete != args.count:
            raise RuntimeError(f"{layout} T{args.task}: only {complete}/{args.count} successful trajectories")


if __name__ == "__main__":
    main()
