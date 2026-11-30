"""LIBERO paired rollouts with a translated robot base and fixed external scene."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from libero.libero import benchmark

from camera_eval import CHECKPOINTS, MERGED, SUITES, ev

POSITIONS_CM = (0, 10, -10)


class ShiftedBase:
    def __init__(self, env, shift_cm):
        self.env = env
        self.translation = np.array([0.0, shift_cm / 100, 0.0])
        self.domain = env.env
        assert self.domain.hard_reset and not self.domain.deterministic_reset
        self.reset_internal = self.domain._reset_internal
        self.domain._reset_internal = self.reset_with_base_shift
        self.geometry = None

    def reset_with_base_shift(self):
        sim = self.env.sim
        robot = self.env.robots[0]
        root = sim.model.body_name2id(robot.robot_model.root_body)
        assert sim.model.body_parentid[root] == 0 and sim.model.body_jntnum[root] == 0
        if np.any(self.translation):
            sim.model.body_pos[root] += self.translation
            sim.forward()
        self.reset_internal()

    def reset(self):
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    def set_init_state(self, state):
        obs = self.env.set_init_state(state)
        sim = self.env.sim
        model = sim.model
        robot = self.env.robots[0]
        root = model.body_name2id(robot.robot_model.root_body)
        external = model.camera_name2id("agentview")
        wrist = model.camera_name2id("robot0_eye_in_hand")
        assert model.cam_bodyid[external] == 0
        object_names = sorted(self.domain.obj_body_id)
        object_ids = [self.domain.obj_body_id[name] for name in object_names]
        self.geometry = {
            "base": sim.data.body_xpos[root].tolist(),
            "front": sim.data.cam_xpos[external].tolist(),
            "front_matrix": sim.data.cam_xmat[external].tolist(),
            "wrist": sim.data.cam_xpos[wrist].tolist(),
            "wrist_matrix": sim.data.cam_xmat[wrist].tolist(),
            "eef": obs["robot0_eef_pos"].tolist(),
            "joint_positions": robot._joint_positions.tolist(),
            "objects": {name: np.r_[sim.data.body_xpos[i], sim.data.body_xquat[i]].tolist()
                        for name, i in zip(object_names, object_ids)},
        }
        return obs


def snapshots(task, states, out):
    ev.set_seed_everywhere(7)
    measurements = {}
    for shift in POSITIONS_CM:
        env, description = ev.get_libero_env(task, "mergevla")
        try:
            shifted = ShiftedBase(env, shift)
            shifted.reset()
            obs = shifted.set_init_state(states[0])
            measurements[shift] = shifted.geometry
            imageio.imwrite(out / f"front-{shift:+d}cm.png", ev.get_libero_image(obs))
            imageio.imwrite(out / f"wrist-{shift:+d}cm.png", ev.get_libero_wrist_image(obs))
        finally:
            env.close()
    nominal = measurements[0]
    for shift in POSITIONS_CM[1:]:
        moved = measurements[shift]
        for key in ("base", "wrist", "eef"):
            np.testing.assert_allclose(np.array(moved[key]) - nominal[key],
                                       [0, shift / 100, 0], atol=1e-8)
        for key in ("front", "front_matrix", "wrist_matrix", "joint_positions"):
            np.testing.assert_allclose(moved[key], nominal[key], atol=1e-8)
        assert nominal["objects"].keys() == moved["objects"].keys()
        for name in nominal["objects"]:
            np.testing.assert_allclose(moved["objects"][name], nominal["objects"][name], atol=1e-8)
    payload = dict(task=description, shift_axis="world_y", checks="passed", conditions=measurements)
    (out / "base-poses.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(description, flush=True)


def evaluate(task, states, suite, out, trials):
    cfg = ev.GenerateConfig(
        task_suite_name=suite, pretrained_checkpoint=str(MERGED),
        pretrained_vlm_checkpoint=str(CHECKPOINTS / "Pretrained-VLM"),
        load_moe=True, num_trials_per_task=trials, seed=7,
    )
    cfg.expert_name = suite
    cfg.use_router = False
    indexes = torch.load(MERGED / "task2idx.pt")
    cfg.num_experts = len(indexes)
    cfg.expert_idx = indexes[suite]
    ev.validate_config(cfg)
    ev.set_seed_everywhere(cfg.seed)
    model, action_head, projector, processor = ev.initialize_moe_model(cfg)
    resize = ev.get_image_resize_size(cfg)
    fields = ("suite", "task_index", "base_y_cm", "state_index",
              "state_sha256", "success", "policy_steps", "geometry")
    for shift in POSITIONS_CM:
        ev.set_seed_everywhere(cfg.seed)
        env, description = ev.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
        shifted = ShiftedBase(env, shift)
        saved = set()
        try:
            with (out / f"merged-{shift:+d}cm.csv").open("x", newline="") as log:
                writer = csv.DictWriter(log, fieldnames=fields)
                writer.writeheader()
                for i, state in enumerate(states[:trials]):
                    success, frames = ev.run_episode(
                        cfg, shifted, description, model, resize, processor,
                        action_head, projector, state,
                    )
                    row = dict(suite=suite, task_index=0, base_y_cm=shift, state_index=i,
                               state_sha256=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
                               success=int(success), policy_steps=len(frames))
                    writer.writerow(dict(row, geometry=json.dumps(shifted.geometry, separators=(",", ":"))))
                    log.flush()
                    print("RESULT " + json.dumps(row), flush=True)
                    if success not in saved:
                        imageio.mimsave(out / f"merged-{shift:+d}cm-state{i}-success{int(success)}.mp4",
                                        frames, fps=30)
                        saved.add(success)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "eval"])
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(0)
    states = suite.get_task_init_states(0)
    assert 0 < args.trials <= len(states)
    out = Path(args.suite)
    out.mkdir(exist_ok=True)
    if args.mode == "probe":
        snapshots(task, states, out)
    else:
        evaluate(task, states, args.suite, out, args.trials)


if __name__ == "__main__":
    main()
