"""Replay a verified demonstration prefix, then hand control to the frozen policy."""
import csv
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from eval_stations import ev, load_policy
from stations import LAYOUTS, Station, Y_CM, get_task

DRAWER = "wooden_cabinet_1_middle_level"
PHASES = {"reset": 0, "aligned": 105, "after_grip": 125, "during_pull": 135}


def predict(policy, obs, language):
    cfg, model, head, projector, processor = policy
    if getattr(cfg,"raw_rgb",False):
        prepared = {
            "full_image": np.ascontiguousarray(ev.get_libero_image(obs)),
            "wrist_image": np.ascontiguousarray(ev.get_libero_wrist_image(obs)),
            "state": np.r_[obs["robot0_eef_pos"],np.zeros(3),obs["robot0_gripper_qpos"]],
        }
    else:
        prepared, _ = ev.prepare_observation(obs, 224)
    prepared["state"][1] -= Y_CM[0] / 100
    prepared["state"][3:6] = Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec()
    return ev.get_action(cfg, model, prepared, language, processor, head, projector, True)


def opening(env):
    return abs(float(env.env.sim.data.get_joint_qpos(DRAWER)))


def probe(env, demo, seed, frame, language, policy, capture):
    obs = env.reset(seed)
    for _ in range(12):
        obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
    for action in demo["action"][:frame]:
        obs, _, done, _ = env.step(action)
        assert not done
    np.testing.assert_array_equal(demo["front"][frame], obs["agentview_image"][::-1, ::-1])
    np.testing.assert_array_equal(demo["wrist"][frame], obs["robot0_eye_in_hand_image"][::-1, ::-1])
    start = opening(env)
    high = start
    initial_fingers = float(np.ptp(obs["robot0_gripper_qpos"]))
    steps = 0
    first_grip = None
    frames = []
    while steps < 300:
        actions = predict(policy, obs, language)
        if first_grip is None:
            first_grip = float(ev.process_action(actions[0], "mergevla")[-1])
        for action in actions:
            if capture:
                frames.append(ev.get_libero_image(obs))
            obs, _, done, _ = env.step(ev.process_action(action, "mergevla").tolist())
            steps += 1
            high = max(high, opening(env))
            if done or steps == 300:
                break
        if done:
            break
    success = int(env.env.check_success())
    assert success == bool(done)
    return (start, initial_fingers, first_grip, high, opening(env), success, steps), frames


def main():
    policy = load_policy(Path("prior-expert-long"), "T1", "dual", False)
    task, _ = get_task(0)
    clip_dir = Path("probe-clips")
    clip_dir.mkdir(exist_ok=True)
    with open("handoff.csv", "x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layout","seed","phase","demo_frame","initial_opening_m","initial_gripper_span",
                         "first_command_grip","peak_opening_m","final_opening_m","success","policy_steps"])
        for layout in LAYOUTS:
            env = Station(task, layout, Y_CM[0], 224)
            try:
                for seed in (1510, 1511):
                    with h5py.File(f"prior-demonstrations/{layout}/T1/seed-{seed}.h5","r") as demo:
                        for phase, frame in PHASES.items():
                            stats, frames = probe(env, demo, seed, frame, task.language, policy, seed==1510)
                            row = [layout, seed, phase, frame, *stats]
                            writer.writerow(row)
                            stream.flush()
                            print(row, flush=True)
                            if frames:
                                imageio.mimsave(clip_dir / f"{layout}-{phase}.mp4", frames, fps=20)
            finally:
                env.close()


if __name__ == "__main__":
    main()
