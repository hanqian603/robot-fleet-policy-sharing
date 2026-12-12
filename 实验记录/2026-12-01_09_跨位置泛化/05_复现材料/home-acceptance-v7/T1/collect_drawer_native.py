"""Collect T1 native H8 trajectories and paired recovery branches on training seeds."""

import argparse
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "home-acceptance-v6/T1")]

from drawer_rollin import (
    Station, TASKS, Y_CM, get_task, initialize, native_state, predict, public_policy,
    stage_checkpoint, state_sha256, write_demo,
)
from experiments.robot.libero import run_libero_eval as ev
from experiments.robot import openvla_utils


HEAD = "action_head--checkpoint.pt"
SOURCE = ROOT / "home-acceptance-v6/T1/hook-strength/alpha-120/checkpoint/T1"
ALTERNATE = ROOT / "home-acceptance-v4/T1/round-1/checkpoint/T1"
FIXED = range(67600, 67648)
MOVING = range(67700, 67720)
HORIZON = 8
LIMIT = 300


def rollout(env, policy, language, seed, prefix=()):
    obs, initial = initialize(env, seed)
    for action in prefix:
        obs, _, done, _ = env.step(action.tolist())
        assert not done
    entry = state_sha256(env)
    rows, commands, queue = [], [], deque()
    with torch.inference_mode():
        for step in range(len(prefix), LIMIT):
            if not queue:
                queue.extend(predict(policy, obs, language))
            action = np.asarray(queue.popleft()).copy()
            assert action.shape == (7,) and np.isfinite(action).all()
            rows.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(),
                         native_state(obs), action))
            commands.append(action)
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
    assert bool(done) == bool(env.env.check_success())
    return bool(done), initial, entry, commands, rows


def store(out, layout, seed, teacher, run, cut=0):
    ok, initial, entry, commands, rows = run
    if ok:
        path = out / layout / f"{teacher}-{seed}-{cut}.h5"
        write_demo(path, rows, dict(
            task=TASKS[0], station=1, layout=layout, seed=seed, teacher=teacher,
            state_format="libero_goal", state_sha256=initial, entry_state_sha256=entry,
            handoff_step=cut, horizon=HORIZON, teacher_success=1, success=1,
        ))
    return dict(seed=seed, layout=layout, teacher=teacher, success=ok, start_step=cut,
                steps=len(commands), state_sha256=initial, entry_state_sha256=entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="paired-native")
    parser.add_argument("--fixed-count", type=int, default=40)
    parser.add_argument("--moving-count", type=int, default=20)
    parser.add_argument("--branches", type=int, nargs="*", default=(64, 80, 48, 96))
    parser.add_argument("--fixed-start", type=int, default=67600)
    config = parser.parse_args()
    fixed = range(config.fixed_start, config.fixed_start + config.fixed_count)
    moving = range(MOVING.start, MOVING.start + config.moving_count)
    assert set(fixed) <= set(FIXED) and set(moving) <= set(MOVING)
    assert all(0 < cut < LIMIT and cut % HORIZON == 0 for cut in config.branches)
    out = WORK / config.name
    out.mkdir()
    for layout in ("fixed_table", "moving_table"):
        (out / layout).mkdir()
    openvla_utils.update_auto_map = lambda _: None
    openvla_utils.check_model_logic_mismatch = lambda _: None
    view = out / "source-view/T1"
    stage_checkpoint(SOURCE, view)
    policy = public_policy(view, "T1", HORIZON)
    head = policy[2]
    base = {name: value.detach().clone() for name, value in head.state_dict().items()}
    raw = torch.load(ALTERNATE / HEAD, map_location="cpu", weights_only=True)
    alternate = {name.removeprefix("module."): value for name, value in raw.items()}
    assert base.keys() == alternate.keys()
    task, _ = get_task(0)
    with (out / "attempts.jsonl").open("x", encoding="utf-8") as audit:
        def report(row):
            line = json.dumps(row)
            audit.write(line + "\n")
            audit.flush()
            print(line, flush=True)

        for layout, seeds in (("moving_table", moving), ("fixed_table", fixed)):
            env = Station(task, layout, Y_CM[0], 224)
            try:
                for seed in seeds:
                    head.load_state_dict(base)
                    primary = rollout(env, policy, task.language, seed)
                    report(store(out, layout, seed, "hook", primary))
                    if layout == "moving_table":
                        continue
                    head.load_state_dict(alternate)
                    other = rollout(env, policy, task.language, seed)
                    assert other[1] == primary[1]
                    report(store(out, layout, seed, "source", other))
                    if primary[0] or not other[0]:
                        continue
                    for cut in config.branches:
                        recovery = rollout(env, policy, task.language, seed, primary[3][:cut])
                        assert recovery[1] == primary[1]
                        report(store(out, layout, seed, "branch", recovery, cut))
                        if recovery[0]:
                            break
            finally:
                env.close()


if __name__ == "__main__":
    main()
