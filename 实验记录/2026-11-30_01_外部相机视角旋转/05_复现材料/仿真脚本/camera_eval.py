"""Paired LIBERO evaluation with a single external camera perturbation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from libero.libero import benchmark

from experiments.robot.libero import run_libero_eval as ev

SUITES = {"libero_spatial": "Spatial", "libero_object": "Object"}
CHECKPOINTS = Path.cwd() / "checkpoint-links"
MERGED = CHECKPOINTS / "merged_4_libero_TATallMask_VLM_weighted_average_AQ_PP_AH_MoE_ALL_AHnum_1_k_8"


class CameraOrbit:
    def __init__(self, env, yaw_degrees):
        self.env = env
        angle = np.deg2rad(yaw_degrees) / 2
        self.yaw = np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)])
        self.yaw_degrees = yaw_degrees
        self.pose = None

    def reset(self):
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    def set_init_state(self, state):
        sim = self.env.sim
        model = sim.model
        agent = model.camera_name2id("agentview")
        wrist = model.camera_name2id("robot0_eye_in_hand")
        assert model.cam_bodyid[agent] == 0, "agentview must be world-fixed"
        position = model.cam_pos[agent].copy()
        orientation = model.cam_quat[agent].copy()
        direction = np.zeros(3)
        mujoco.mju_rotVecQuat(direction, np.array([0.0, 0.0, -1.0]), orientation)
        assert direction[2] < 0, "expected a downward-facing camera"
        surface_z = self.env.env.workspace_offset[2]
        target = position + direction * ((surface_z - position[2]) / direction[2])
        if self.yaw_degrees:
            offset = np.zeros(3)
            rotated = np.zeros(4)
            mujoco.mju_rotVecQuat(offset, position - target, self.yaw)
            mujoco.mju_mulQuat(rotated, self.yaw, orientation)
            model.cam_pos[agent] = target + offset
            model.cam_quat[agent] = rotated
        self.pose = {
            "agentview_pos": model.cam_pos[agent].tolist(),
            "agentview_quat_wxyz": model.cam_quat[agent].tolist(),
            "agentview_fovy_deg": float(model.cam_fovy[agent]),
            "orbit_target": target.tolist(),
            "wrist_relative_pos": model.cam_pos[wrist].tolist(),
            "wrist_relative_quat_wxyz": model.cam_quat[wrist].tolist(),
        }
        return self.env.set_init_state(state)


def probe(task, states, out, yaw):
    snapshots = {}
    for degrees in (0, yaw):
        ev.set_seed_everywhere(7)
        env, description = ev.get_libero_env(task, "mergevla")
        try:
            camera = CameraOrbit(env, degrees)
            camera.reset()
            obs = camera.set_init_state(states[0])
            for _ in range(10):
                obs, _, _, _ = camera.step(ev.get_libero_dummy_action("mergevla"))
            agent = ev.get_libero_image(obs)
            wrist = ev.get_libero_wrist_image(obs)
            imageio.imwrite(out / f"agentview-{degrees}deg.png", agent)
            imageio.imwrite(out / f"wrist-{degrees}deg.png", wrist)
            snapshots[degrees] = (camera.pose, agent, wrist, env.get_sim_state())
        finally:
            env.close()
    nominal, shifted = snapshots[0], snapshots[yaw]
    assert np.array_equal(nominal[3], shifted[3]), "camera motion changed simulation state"
    assert np.array_equal(nominal[2], shifted[2]), "wrist image changed"
    assert not np.array_equal(nominal[1], shifted[1]), "external image did not change"
    print(description, flush=True)
    (out / "camera-poses.json").write_text(json.dumps(
        {"task": description, "yaw_deg": yaw, "nominal": nominal[0], "shifted": shifted[0],
         "same_physics_state": True, "same_wrist_image": True}, indent=2) + "\n")


def evaluate(task, states, suite, out, policy, trials, yaw):
    merged = policy == "merged"
    ckpt = MERGED if merged else CHECKPOINTS / SUITES[suite]
    cfg = ev.GenerateConfig(
        task_suite_name=suite, pretrained_checkpoint=str(ckpt),
        pretrained_vlm_checkpoint=str(CHECKPOINTS / "Pretrained-VLM"),
        load_moe=merged, num_trials_per_task=trials, seed=7,
    )
    cfg.expert_name = suite
    cfg.use_router = False
    if merged:
        indexes = torch.load(MERGED / "task2idx.pt")
        cfg.num_experts = len(indexes)
        cfg.expert_idx = indexes[suite]
    ev.validate_config(cfg)
    ev.set_seed_everywhere(cfg.seed)
    initialize = ev.initialize_moe_model if merged else ev.initialize_model
    model, action_head, projector, processor = initialize(cfg)
    resize = ev.get_image_resize_size(cfg)
    fields = ("suite", "task_index", "policy", "yaw_deg", "state_index", "state_sha256", "success", "policy_steps")
    for degrees in (0, yaw):
        ev.set_seed_everywhere(cfg.seed)
        env, description = ev.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
        camera = CameraOrbit(env, degrees)
        saved_outcomes = set()
        try:
            with (out / f"{policy}-{degrees}deg.csv").open("x", newline="") as log:
                writer = csv.DictWriter(log, fieldnames=fields)
                writer.writeheader()
                for i, state in enumerate(states[:trials]):
                    success, frames = ev.run_episode(
                        cfg, camera, description, model, resize, processor,
                        action_head, projector, state,
                    )
                    row = dict(suite=suite, task_index=0, policy=policy, yaw_deg=degrees,
                               state_index=i, state_sha256=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
                               success=int(success), policy_steps=len(frames))
                    writer.writerow(row)
                    log.flush()
                    print("RESULT " + json.dumps(row), flush=True)
                    if success not in saved_outcomes:
                        stem = f"{policy}-{degrees}deg-state{i}-success{int(success)}"
                        imageio.mimsave(out / f"{stem}.mp4", frames, fps=30)
                        saved_outcomes.add(success)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "expert", "merged"])
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--yaw", type=int, default=25)
    args = parser.parse_args()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(0)
    states = suite.get_task_init_states(0)
    assert 0 < args.trials <= len(states)
    out = Path(args.suite)
    out.mkdir(exist_ok=True)
    if args.mode == "probe":
        probe(task, states, out, args.yaw)
    else:
        evaluate(task, states, args.suite, out, args.mode, args.trials, args.yaw)


if __name__ == "__main__":
    main()
