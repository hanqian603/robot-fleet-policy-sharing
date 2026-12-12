"""Probe the first H8 action chunk at paired real initial states and camera swaps."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from experiments.robot import openvla_utils
from experiments.robot.libero import run_libero_eval as ev
from qualify_experts import public_policy
from reference import waypoints
from stations import Station, Y_CM, get_task


def rounded(values):
    return np.asarray(values, dtype=np.float64).round(4).tolist()


def pair_observations(task, layout, seeds, size):
    env = Station(task, layout, Y_CM[3], size)
    prepared = {}
    try:
        for seed in seeds:
            ev.set_seed_everywhere(seed)
            obs = env.reset(seed=seed)
            for _ in range(12):
                obs, *_ = env.step(ev.get_libero_dummy_action("mergevla"))
            goal = waypoints(env, 3)[0][0]
            tip = env.env.sim.data.get_site_xpos("gripper0_grip_site").copy()
            prepared[seed] = (ev.prepare_observation(obs, size)[0], goal - tip)
    finally:
        env.close()
    return prepared


openvla_utils.model_is_on_hf_hub = lambda _: False
openvla_utils.update_auto_map = lambda _: None
openvla_utils.check_model_logic_mismatch = lambda _: None
torch.set_grad_enabled(False)
torch.cuda.reset_peak_memory_stats()
cfg, model, head, projector, processor = public_policy(Path("repaired-experts/T4"), "T4", horizon=8)
task, _ = get_task(3)
size = ev.get_image_resize_size(cfg)
seeds = range(65440, 65446)
fixed = pair_observations(task, "fixed_table", seeds, size)
moving = pair_observations(task, "moving_table", seeds, size)
for seed in seeds:
    fixed_obs, fixed_delta = fixed[seed]
    moving_obs, moving_delta = moving[seed]
    assert np.array_equal(fixed_obs["state"], moving_obs["state"])
    variants = {}
    for front_label, front in (("fixed", fixed_obs), ("moving", moving_obs)):
        for wrist_label, wrist in (("fixed", fixed_obs), ("moving", moving_obs)):
            obs = {**fixed_obs, "full_image": front["full_image"], "wrist_image": wrist["wrist_image"]}
            predicted = ev.get_action(cfg, model, obs, task.language, processor, head, projector, True)
            motion = np.asarray([ev.process_action(action.copy(), cfg.model_family) for action in predicted])
            variants[f"{front_label}_front_{wrist_label}_wrist"] = motion
    fixed_motion = variants["fixed_front_fixed_wrist"]
    summary = {
        "seed": seed,
        "fixed_wp_delta": rounded(fixed_delta),
        "moving_wp_delta": rounded(moving_delta),
        "pixel_mae": {key: round(float(np.abs(fixed_obs[key].astype(float) - moving_obs[key]).mean()), 4)
                      for key in ("full_image", "wrist_image")},
        "variants": {},
    }
    for name, motion in variants.items():
        xy = motion[:, :2].mean(axis=0)
        summary["variants"][name] = {
            "first_xyz": rounded(motion[0, :3]),
            "first_rot": rounded(motion[0, 3:6]),
            "mean_xyz": rounded(motion[:, :3].mean(axis=0)),
            "mean_rot": rounded(motion[:, 3:6].mean(axis=0)),
            "xy_projection_fixed": round(float(xy @ fixed_delta[:2] / np.linalg.norm(fixed_delta[:2])), 4),
            "xy_projection_moving": round(float(xy @ moving_delta[:2] / np.linalg.norm(moving_delta[:2])), 4),
            "grip_close_actions": int((motion[:, 6] > 0).sum()),
            "motion_mae_from_real_fixed": round(float(np.abs(motion[:, :6] - fixed_motion[:, :6]).mean()), 4),
        }
    print(json.dumps(summary), flush=True)
print(json.dumps({"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                  "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}), flush=True)
