"""Verify a local placement teacher and collect real training corrections."""
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(__file__).resolve().parent / "T4"
sys.path.insert(0, str(ROOT))
from collect_bottle_placement import reset, visit
from collect_bottle_transport import BOTTLE, RACK
from collect_home_demos import native_state
from experiments.robot.libero import run_libero_eval as ev
from qualify_experts import public_policy
from stations import Station, TASKS, Y_CM, get_task


TARGETS = ((0., -.012, .022), (-.025, -.01, .022), (.030, -.01, .022))


def place(env, seed, prefix, target):
    obs, initial, height = reset(env, seed)
    for item in prefix:
        obs, _, done, _ = env.step(item.tolist())
        assert not done
    data = env.env.sim.data
    rack, matrix = data.get_site_xpos(RACK).copy(), data.get_site_xmat(RACK).copy()
    center = rack + matrix @ target
    bottle = data.get_body_xpos(BOTTLE).copy()
    if bottle[2] - height < .08:
        return False, initial, []
    clearance = max(bottle[2], center[2] + .055)
    stages = ((np.r_[center[:2], clearance], 1., 38), (center, 1., 30), (center, -1., 22))
    samples = []
    for position, grip, limit in stages:
        for _ in range(limit):
            bottle = data.get_body_xpos(BOTTLE)
            delta = position - bottle
            action = np.r_[np.clip(12 * delta, -.55, .55), 0., 0., 0., grip]
            samples.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(), native_state(obs), action))
            obs, _, done, _ = env.step(action.tolist())
            if done:
                assert env.env.check_success()
                return True, initial, samples
            if grip > 0 and np.linalg.norm(delta) < .008:
                break
    return False, initial, []


def diagnostic(env):
    log = STAGE / "placement-audit.log"
    records = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"seed"')]
    failures = [r for r in records if r["seed"] in (65442, 65445, 65448, 65457)]
    assert len(failures) == 4
    successes = 0
    fields = ("x", "y", "z", "rx", "ry", "rz", "grip")
    for row in failures:
        seed = row["seed"]
        with (STAGE / f"development-failures/seed-{seed}.csv").open(newline="") as stream:
            prefix = np.asarray([[float(r[k]) for k in fields] for r in csv.DictReader(stream)])
        prefix = prefix[:row["release_step"] - 16]
        for target in TARGETS:
            success, digest, result = place(env, seed, prefix, np.asarray(target))
            assert digest == row["initial_sha256"]
            print(json.dumps({"development_diagnostic": seed, "goal_local_m": target,
                              "simulator_success": int(success), "prefix_steps": len(prefix)}), flush=True)
            if success:
                successes += 1
                break
    return successes


def main():
    task, _ = get_task(3)
    env = Station(task, "fixed_table", Y_CM[3], 224)
    try:
        successes = diagnostic(env)
        print("TEACHER_DIAGNOSTIC", successes, "/ 4", flush=True)
        if not successes:
            return
        source = ROOT / "home-acceptance-v6/T4/native-lora/model/T4"
        policy = public_policy(source, "T4", 8)
        output = STAGE / "rack-position-corrections/fixed_table/T4"
        output.mkdir(parents=True)
        completed = 0
        for seed in range(68400, 68490):
            initial, prefix, pose, phase = visit(env, seed, task, policy, True)
            if phase != "release":
                print(json.dumps({"seed": seed, "source_outcome": phase}), flush=True)
                continue
            for target in TARGETS:
                success, digest, result = place(env, seed, prefix, np.asarray(target))
                assert digest == initial
                print(json.dumps({"seed": seed, "goal_local_m": target, "success": int(success),
                                  "prefix_steps": len(prefix), "state_sha256": digest}), flush=True)
                if not success:
                    continue
                path = output / f"rack-{seed}.h5"
                with h5py.File(path.with_suffix(".partial"), "x") as demo:
                    for key, data in zip(("front", "wrist", "proprio", "action"), zip(*result)):
                        demo.create_dataset(key, data=np.stack(data), compression="lzf")
                    demo.attrs.update(task=TASKS[3], station=4, seed=seed, layout="fixed_table", success=1,
                                      state_format="libero_goal", teacher="rack-position-recovery",
                                      prefix_steps=len(prefix), state_sha256=initial)
                path.with_suffix(".partial").rename(path)
                completed += 1
                break
            if completed == 20:
                break
        print("VERIFIED_RACK_CORRECTIONS", completed, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
