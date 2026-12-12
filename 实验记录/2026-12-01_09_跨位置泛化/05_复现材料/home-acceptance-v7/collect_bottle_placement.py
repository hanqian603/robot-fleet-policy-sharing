"""Collect native-style placement corrections after a physically confirmed lift."""
import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(__file__).resolve().parent / "T4"
sys.path.insert(0, str(ROOT))
from collect_bottle_transport import BOTTLE, TIP
from collect_home_demos import native_state
from experiments.robot.libero import run_libero_eval as ev
from qualify_experts import predict, public_policy
from stations import Station, TASKS, Y_CM, get_task


def reset(env, seed):
    obs = env.reset(seed=seed)
    digest = hashlib.sha256(np.asarray(env.env.get_sim_state()).tobytes()).hexdigest()
    for _ in range(12):
        obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
    data = env.env.sim.data
    return obs, digest, float(data.get_body_xpos(BOTTLE)[2])


def held(env, height, action):
    data = env.env.sim.data
    bottle = data.get_body_xpos(BOTTLE)
    return (action[-1] > 0 and bottle[2] - height >= .16
            and np.linalg.norm(bottle - data.get_site_xpos(TIP)) < .17)


def templates(env, files, failed_only):
    references = []
    for path in files:
        with h5py.File(path, "r") as demo:
            seed = int(demo.attrs["seed"])
            actions, poses = demo["action"][:], demo["proprio"][:, :6]
            assert demo.attrs["success"] == 1 and demo.attrs["layout"] == "fixed_table"
        _, _, height = reset(env, seed)
        start = None
        stable = 0
        for index, action in enumerate(actions):
            _, _, ok, _ = env.step(action.tolist())
            stable = stable + 1 if held(env, height, action) else 0
            if stable >= 4 and start is None:
                start = index + 1
            if ok:
                break
        assert ok, f"Source trajectory {seed} did not reproduce"
        if start is None or start + 8 >= len(actions):
            continue
        references.append(("transport", seed, actions[start:], poses[start:]))
        if failed_only:
            release = next((i for i in range(start, len(actions)) if actions[i, 6] < 0), None)
            if release is not None:
                cut = max(start, release - 16)
                references.append(("release", seed, actions[cut:], poses[cut:]))
            close = next((i for i, action in enumerate(actions) if action[-1] > 0), None)
            if close is not None:
                cut = max(0, close - 16)
                references.append(("grasp", seed, actions[cut:], poses[cut:]))
    return references


def visit(env, seed, task, policy, failed_only):
    obs, digest, height = reset(env, seed)
    prefix = []
    pending = deque()
    stable = 0
    poses = []
    lifted = False
    release = None
    close = None
    for step in range(300 if failed_only else 260):
        if not pending:
            pending.extend(predict(policy, obs, task.language))
        action = np.asarray(pending.popleft()).copy()
        if failed_only:
            poses.append(native_state(obs)[:6])
            if close is None and action[-1] > 0:
                close = step
            if lifted and release is None and action[-1] < 0:
                release = step
        obs, _, ok, _ = env.step(action.tolist())
        prefix.append(action)
        if ok:
            return digest, prefix, None, "policy_success"
        stable = stable + 1 if held(env, height, action) else 0
        if stable >= 4:
            lifted = True
            if not failed_only:
                return digest, prefix, native_state(obs)[:6], "transport"
    if failed_only:
        if release is not None:
            cut = max(0, release - 16)
            return digest, prefix[:cut], poses[cut], "release"
        if not lifted and close is not None:
            cut = max(0, close - 16)
            return digest, prefix[:cut], poses[cut], "grasp"
    return digest, prefix, None, "unclassified_failure"


def recover(env, seed, prefix, reference, record):
    obs, digest, _ = reset(env, seed)
    for action in prefix:
        obs, _, ok, _ = env.step(action.tolist())
        assert not ok
    phase, _, actions, poses = reference
    initial = native_state(obs)[:6]
    shift = initial[:3] - poses[0, :3]
    rotation_shift = (Rotation.from_rotvec(initial[3:]) * Rotation.from_rotvec(poses[0, 3:]).inv()).as_rotvec()
    rows = []
    for step, action in enumerate(actions):
        current = native_state(obs)
        blend = max(0., 1 - step / (12. if phase == "release" else 28.))
        desired_position = poses[step, :3] + blend * shift
        desired_rotation = Rotation.from_rotvec(blend * rotation_shift) * Rotation.from_rotvec(poses[step, 3:])
        turn = (desired_rotation * Rotation.from_rotvec(current[3:6]).inv()).as_rotvec()
        action = action.copy()
        action[:3] = np.clip(action[:3] + np.clip(12 * (desired_position - current[:3]), -.45, .45), -1., 1.)
        action[3:6] = np.clip(action[3:6] + np.clip(2 * turn, -.35, .35), -1., 1.)
        if record:
            rows.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(), current, action))
        obs, _, success, _ = env.step(action.tolist())
        if success:
            break
    assert bool(success) == bool(env.env.check_success())
    return bool(success), digest, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-only", action="store_true")
    failed_only = parser.parse_args().failed_only
    data = sorted((STAGE / "fresh-native/fixed_table/T4").glob("goal-*.h5"))[:16]
    assert len(data) == 16
    target = STAGE / ("failed-native-corrections" if failed_only else "placement-recovery") / "fixed_table/T4"
    target.mkdir(parents=True)
    task, _ = get_task(3)
    checkpoint = ROOT / "home-acceptance-v6/T4/native-lora/model/T4"
    policy = public_policy(checkpoint, "T4", 8)
    fast = Station(task, "fixed_table", Y_CM[3], 224, camera=False)
    render = Station(task, "fixed_table", Y_CM[3], 224)
    completed = 0
    try:
        pool = templates(fast, data, failed_only)
        assert len(pool) >= 8, len(pool)
        for seed in (range(68100, 68196) if failed_only else range(67800, 67860)):
            initial, prefix, pose, phase = visit(render, seed, task, policy, failed_only)
            if pose is None:
                print(json.dumps({"seed": seed, "status": phase, "prefix_steps": len(prefix)}), flush=True)
                continue
            def distance(item):
                reference = item[3][0]
                turn = (Rotation.from_rotvec(reference[3:]) * Rotation.from_rotvec(pose[3:]).inv()).magnitude()
                return np.linalg.norm(pose[:3] - reference[:3]) + .07 * turn
            matches = [template for template in pool if template[0] == phase]
            for template in sorted(matches, key=distance)[:5]:
                success, digest, _ = recover(fast, seed, prefix, template, False)
                assert digest == initial
                print(json.dumps({"seed": seed, "template_seed": template[1], "success": int(success), "phase": phase,
                                  "prefix_steps": len(prefix), "state_sha256": initial}), flush=True)
                if not success:
                    continue
                true, digest, rows = recover(render, seed, prefix, template, True)
                assert true and digest == initial and rows
                path = target / f"placement-{seed}.h5"
                with h5py.File(path.with_suffix(".partial"), "x") as demo:
                    for key, column in zip(("front", "wrist", "proprio", "action"), zip(*rows)):
                        demo.create_dataset(key, data=np.stack(column), compression="lzf")
                    demo.attrs.update(task=TASKS[3], station=4, seed=seed, layout="fixed_table", success=1,
                                      state_format="libero_goal", teacher="native-placement-recovery",
                                      template_seed=template[1], prefix_steps=len(prefix), state_sha256=initial,
                                      correction_phase=phase)
                path.with_suffix(".partial").replace(path)
                completed += 1
                break
            if completed >= 24:
                break
    finally:
        fast.close()
        render.close()
    print("VERIFIED_PLACEMENT_CORRECTIONS", completed, flush=True)


if __name__ == "__main__":
    main()
