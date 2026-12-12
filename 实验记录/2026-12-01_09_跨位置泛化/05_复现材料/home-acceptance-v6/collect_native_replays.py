"""Replay successful native T4 motions on new training scenes and retain verified demos."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(__file__).resolve().parent / "T4"
sys.path.insert(0, str(ROOT))
from collect_home_demos import native_state
from experiments.robot.libero import run_libero_eval as ev
from reference import waypoints
from stations import Station, TASKS, Y_CM, get_task


def execute(env, seed, actions, record, reference=None, prefix=()):
    obs = env.reset(seed=seed)
    digest = hashlib.sha256(np.asarray(env.env.get_sim_state()).tobytes()).hexdigest()
    for _ in range(12):
        obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
    if reference:
        template_waypoint, poses, close_step = reference
        offset = waypoints(env, 3)[0][0] - template_waypoint
        offset[2] = 0.
    rows = []
    success = False
    for action in prefix:
        obs, _, success, _ = env.step(action.tolist())
        assert not success
    for step, action in enumerate(actions[len(prefix):], start=len(prefix)):
        if reference:
            # Move the recorded approach with the bottle, then converge to the common rack.
            blend = min(step / 16., max(0., (close_step + 55 - step) / 40.), 1.)
            desired = poses[step, :3] + blend * offset
            correction = np.clip(12 * (desired - obs["robot0_eef_pos"]), -.45, .45)
            action = action.copy()
            action[:3] = np.clip(action[:3] + correction, -1., 1.)
            if prefix:
                from scipy.spatial.transform import Rotation

                target = Rotation.from_rotvec(poses[step, 3:6])
                actual = Rotation.from_rotvec(native_state(obs)[3:6])
                rotation = np.clip(2 * (target * actual.inv()).as_rotvec(), -.45, .45)
                action[3:6] = np.clip(action[3:6] + rotation, -1., 1.)
        if record:
            rows.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(),
                         native_state(obs), action.copy()))
        obs, _, success, _ = env.step(action.tolist())
        if success:
            break
    assert bool(success) == bool(env.env.check_success())
    return bool(success), digest, rows


def rollin(env, task, seed, policy):
    from qualify_experts import predict

    obs = env.reset(seed=seed)
    for _ in range(12):
        obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
    actions = []
    for _ in range((16, 24, 32, 40)[seed % 4] // 8):
        for action in predict(policy, obs, task.language):
            action = np.asarray(action).copy()
            obs, _, success, _ = env.step(action.tolist())
            assert not success
            actions.append(action)
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--track-pose", action="store_true")
    options.add_argument("--recover-prefix", action="store_true")
    args = parser.parse_args()
    track = args.track_pose or args.recover_prefix
    task, _ = get_task(3)
    paths = sorted((ROOT / "home-acceptance-v5/T4/data/fixed_table/T4").glob("goal-*.h5"))
    assert len(paths) == 8
    fast = Station(task, "fixed_table", Y_CM[3], 224, camera=False)
    render = Station(task, "fixed_table", Y_CM[3], 224)
    templates = []
    for path in paths:
        with h5py.File(path, "r") as demo:
            assert demo.attrs["success"] == 1 and demo.attrs["station"] == 4
            seed = int(demo.attrs["seed"])
            actions = demo["action"][:]
            reference = None
            if track:
                fast.reset(seed=seed)
                for _ in range(12):
                    fast.step(ev.get_libero_dummy_action("mergevla"))
                waypoint = waypoints(fast, 3)[0][0]
                close = int(np.flatnonzero(actions[:, 6] > 0)[0])
                reference = (waypoint, demo["proprio"][:, :6], close)
            templates.append((seed, actions, reference))
    if args.recover_prefix:
        from experiments.robot import openvla_utils
        from qualify_experts import public_policy

        openvla_utils.update_auto_map = lambda _: None
        openvla_utils.check_model_logic_mismatch = lambda _: None
        policy = public_policy(ROOT / "repaired-experts/T4", "T4", 8)
        run_name, start = "native-recovery", 67400
    elif track:
        run_name, start = "tracked-native-replays", 67100
    else:
        run_name, start = "native-replays", 67000
    dest = STAGE / run_name / "fixed_table/T4"
    dest.mkdir(parents=True)
    complete = 0
    try:
        for index, seed in enumerate(range(start, start + 48)):
            prefix = rollin(render, task, seed, policy) if args.recover_prefix else ()
            for attempt in range(len(templates)):
                source, actions, reference = templates[(index + attempt) % len(templates)]
                ok, initial, _ = execute(fast, seed, actions, False, reference, prefix)
                print(json.dumps({"seed": seed, "template_seed": source, "success": int(ok),
                                  "state_sha256": initial, "prefix_steps": len(prefix)}), flush=True)
                if not ok:
                    continue
                matched, second, rows = execute(render, seed, actions, True, reference, prefix)
                assert matched and initial == second, (seed, source)
                path = dest / f"replay-{seed}.h5"
                partial = path.with_suffix(".partial")
                with h5py.File(partial, "x") as demo:
                    for name, column in zip(("front", "wrist", "proprio", "action"), zip(*rows)):
                        demo.create_dataset(name, data=np.stack(column), compression="lzf")
                    demo.attrs.update(task=TASKS[3], station=4, layout="fixed_table", seed=seed,
                                      template_seed=source, state_sha256=initial, teacher=run_name,
                                      state_format="libero_goal", prefix_steps=len(prefix), success=1)
                partial.replace(path)
                complete += 1
                break
            if complete == 32:
                break
    finally:
        fast.close()
        render.close()
    print("VERIFIED_REPLAY_DEMOS", complete, flush=True)


if __name__ == "__main__":
    main()
