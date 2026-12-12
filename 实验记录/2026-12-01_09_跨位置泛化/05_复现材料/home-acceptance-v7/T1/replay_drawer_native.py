"""Verify pose-guided replay of open-gripper T1 native trajectories on new scenes."""

import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from collect_drawer_native import HORIZON, ROOT, WORK
from drawer_rollin import (
    DRAWER_BODY, TIP, Station, TASKS, Y_CM, get_task, initialize, native_state, write_demo,
)
from experiments.robot.libero import run_libero_eval as ev


REPLAY = range(67800, 67864)
TEMPLATES = ROOT / "home-acceptance-v6/T1/hook-rollin"


def execute(env, seed, template, record):
    obs, initial = initialize(env, seed)
    sim = env.env.sim
    drawer = sim.data.get_body_xpos(DRAWER_BODY).copy()
    pose, matrices, commands = (template[name] for name in ("pose", "matrix", "commands"))
    rows = []
    for step in range(len(pose) + 24):
        index = min(step, len(pose) - 1)
        action = commands[index].copy()
        dp = drawer + pose[index] - sim.data.get_site_xpos(TIP)
        dr = Rotation.from_matrix(matrices[index] @ sim.data.get_site_xmat(TIP).T).as_rotvec()
        action[:6] = np.clip(action[:6] + np.r_[12 * dp, 2.0 * dr], -.8, .8)
        if record:
            rows.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(),
                         native_state(obs), action))
        obs, _, done, _ = env.step(action.tolist())
        if done:
            break
    assert bool(done) == bool(env.env.check_success())
    return bool(done), step + 1, initial, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", default=24, type=int)
    args = parser.parse_args()
    assert 0 < args.count <= len(REPLAY)
    output = WORK / "replay-native"
    output.mkdir()
    fixed = output / "fixed_table"
    fixed.mkdir()
    source = sorted(TEMPLATES.glob("template-*.npz"))
    models = []
    for path in source:
        seed = int(path.stem.split("-")[1])
        assert seed in range(66600, 66680)
        with np.load(path) as npz:
            models.append((seed, dict(npz)))
    assert len(models) >= 8

    task, _ = get_task(0)
    fast = Station(task, "fixed_table", Y_CM[0], 224, camera=False)
    render = Station(task, "fixed_table", Y_CM[0], 224)
    count = 0
    try:
        with (output / "attempts.jsonl").open("x", encoding="utf-8") as audit:
            for index, seed in enumerate(REPLAY):
                for offset in range(len(models)):
                    template_seed, model = models[(index + offset) % len(models)]
                    ok, steps, initial, _ = execute(fast, seed, model, False)
                    row = dict(seed=seed, template_seed=template_seed, success=ok,
                               steps=steps, state_sha256=initial)
                    audit.write(json.dumps(row) + "\n")
                    audit.flush()
                    print(json.dumps(row), flush=True)
                    if not ok:
                        continue
                    replayed, repeated, check, rows = execute(render, seed, model, True)
                    assert replayed and repeated == steps and check == initial
                    write_demo(fixed / f"replay-{seed}-0.h5", rows, dict(
                        task=TASKS[0], station=1, layout="fixed_table", seed=seed,
                        teacher="replay", template_seed=template_seed, state_format="libero_goal",
                        state_sha256=initial, handoff_step=0, horizon=HORIZON, teacher_success=1, success=1,
                    ))
                    count += 1
                    break
                if count == args.count:
                    break
    finally:
        fast.close()
        render.close()
    print("VERIFIED_REPLAYS", count, flush=True)
    return 0 if count >= args.count else 3


if __name__ == "__main__":
    raise SystemExit(main())
