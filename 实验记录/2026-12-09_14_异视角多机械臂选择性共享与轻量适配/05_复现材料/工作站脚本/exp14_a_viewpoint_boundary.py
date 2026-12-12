"""Exp 14-A: Quantifying Camera Viewpoint Failure Boundary & Offline Retrain Trigger."""
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch.nn.functional as F

ROOT_CROSS = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = Path("/workspace/outputs/exp14-viewpoint-20261209")
STAGED_BASE = EXP / "staged_base/goal"

sys.path.insert(0, "/workspace/MergeVLA")
sys.path.insert(0, str(ROOT_CROSS))

from experiments.robot.libero import run_libero_eval as ev
from experiments.robot.openvla_utils import center_crop_image
from qualify_experts import public_policy, predict
from stations import get_task

# (label, yaw_deg, pitch_deg, dist_scale, ext_only)
POSES = [
    ("nom_0", 0.0, 0.0, 1.0, False),
    ("yaw_p30", 30.0, 0.0, 1.0, False),
    ("yaw_m30", -30.0, 0.0, 1.0, False),
    ("yaw_p60", 60.0, 0.0, 1.0, False),
    ("yaw_m60", -60.0, 0.0, 1.0, False),
    ("yaw_p90", 90.0, 0.0, 1.0, False),
    ("yaw_m90", -90.0, 0.0, 1.0, False),
    ("yaw_p135", 135.0, 0.0, 1.0, False),
    ("yaw_180", 180.0, 0.0, 1.0, False),
    ("comp_p45_up", 45.0, 20.0, 0.85, False),
    ("comp_m45_dn", -45.0, -12.0, 1.20, False),
    ("comp_p75_up", 75.0, 18.0, 1.15, False),
    ("comp_m75_dn", -75.0, 12.0, 0.85, False),
    ("comp_p120_up", 120.0, 15.0, 0.90, False),
    ("ext_0", 0.0, 0.0, 1.0, True),
    ("ext_p30", 30.0, 0.0, 1.0, True),
    ("ext_p60", 60.0, 0.0, 1.0, True),
    ("ext_p90", 90.0, 0.0, 1.0, True),
    ("ext_m90", -90.0, 0.0, 1.0, True),
]


class MultiViewCameraWrapper:
    """Applies exact (yaw, pitch, dist_scale) orbit to MuJoCo world-fixed 'agentview'."""

    def __init__(self, env):
        self.env = env
        sim = self.env.sim
        model = sim.model
        self.agent_id = model.camera_name2id("agentview")
        self.wrist_id = model.camera_name2id("robot0_eye_in_hand")
        assert model.cam_bodyid[self.agent_id] == 0
        self.nom_pos = model.cam_pos[self.agent_id].copy()
        self.nom_quat = model.cam_quat[self.agent_id].copy()

        direction = np.zeros(3)
        mujoco.mju_rotVecQuat(direction, np.array([0.0, 0.0, -1.0]), self.nom_quat)
        assert direction[2] < 0
        surface_z = self.env.env.workspace_offset[2]
        self.surface_z = float(surface_z)
        self.target = self.nom_pos + direction * ((surface_z - self.nom_pos[2]) / direction[2])
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.dist_scale = 1.0
        self.ext_only = False
        self.current_pose = None
        self._apply_pose()

    def set_pose(self, yaw_deg=0.0, pitch_deg=0.0, dist_scale=1.0, ext_only=False):
        self.yaw_deg = float(yaw_deg)
        self.pitch_deg = float(pitch_deg)
        self.dist_scale = float(dist_scale)
        self.ext_only = bool(ext_only)
        self._apply_pose()

    def _apply_pose(self):
        sim = self.env.sim
        model = sim.model
        v0 = (self.nom_pos - self.target) * self.dist_scale

        z_axis = np.array([0.0, 0.0, 1.0])
        right = np.cross(z_axis, v0)
        rn = np.linalg.norm(right)
        right = right / rn if rn > 1e-6 else np.array([0.0, 1.0, 0.0])

        q_pitch = np.zeros(4)
        q_yaw = np.zeros(4)
        q_tot = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q_pitch, right, np.deg2rad(self.pitch_deg))
        mujoco.mju_axisAngle2Quat(q_yaw, z_axis, np.deg2rad(self.yaw_deg))
        mujoco.mju_mulQuat(q_tot, q_yaw, q_pitch)

        v_rot = np.zeros(3)
        q_new = np.zeros(4)
        mujoco.mju_rotVecQuat(v_rot, v0, q_tot)
        mujoco.mju_mulQuat(q_new, q_tot, self.nom_quat)
        new_pos = self.target + v_rot
        assert new_pos[2] > self.surface_z + 0.12, f"Camera too low: {new_pos[2]}"
        model.cam_pos[self.agent_id] = new_pos
        model.cam_quat[self.agent_id] = q_new
        sim.forward()
        self.current_pose = {
            "yaw_deg": self.yaw_deg,
            "pitch_deg": self.pitch_deg,
            "dist_scale": self.dist_scale,
            "ext_only": self.ext_only,
            "pos": new_pos.tolist(),
            "quat_wxyz": q_new.tolist(),
        }

    def _mask_obs(self, obs):
        if self.ext_only and "robot0_eye_in_hand_image" in obs:
            obs = dict(obs)
            obs["robot0_eye_in_hand_image"] = np.zeros_like(obs["robot0_eye_in_hand_image"])
        return obs

    def reset(self, seed=None):
        if seed is not None:
            self.env.seed(seed)
        obs = self.env.reset()
        self._apply_pose()
        return self._mask_obs(obs)

    def set_init_state(self, state):
        self._apply_pose()
        obs = self.env.set_init_state(state)
        self._apply_pose()
        obs = self.env.regenerate_obs_from_state(self.env.get_sim_state())
        return self._mask_obs(obs)

    def step(self, action):
        obs, r, d, info = self.env.step(action)
        return self._mask_obs(obs), r, d, info

    def close(self):
        self.env.close()


def run_episode(cam_env, state, seed, policy, language):
    obs = cam_env.reset(seed=seed)
    obs = cam_env.set_init_state(state)
    sha = hashlib.sha256(np.asarray(cam_env.env.get_sim_state()).tobytes()).hexdigest()
    for _ in range(10):
        obs, _, _, _ = cam_env.step(ev.get_libero_dummy_action("mergevla"))
    # Runtime assertion ensuring hard_reset never reverted non-nominal camera pose
    cam_delta = float(np.linalg.norm(cam_env.env.sim.model.cam_pos[cam_env.agent_id] - cam_env.nom_pos))
    if abs(cam_env.yaw_deg) > 1e-3 or abs(cam_env.pitch_deg) > 1e-3 or abs(cam_env.dist_scale - 1.0) > 1e-3:
        assert cam_delta > 0.05, f"Camera pose silently reset to nominal! delta={cam_delta}"
    actions = deque()
    for step in range(1, 301):
        if not actions:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                actions.extend(predict(policy, obs, language))
        action = actions.popleft()
        obs, _, done, _ = cam_env.step(np.asarray(action).tolist())
        if done:
            break
    ok = bool(done and cam_env.env.check_success())
    return ok, step, sha


@torch.no_grad()
def compute_offline_probe(policy, obs_by_pose):
    cfg, model, head, projector, processor = policy
    resize = ev.get_image_resize_size(cfg)

    def feat_and_act(obs, language):
        inputs, _ = ev.prepare_observation(obs, resize)
        img_proc = processor.image_processor
        from PIL import Image
        p_front = center_crop_image(Image.fromarray(inputs["full_image"]).convert("RGB"))
        p_wrist = center_crop_image(Image.fromarray(inputs["wrist_image"]).convert("RGB"))
        pv1 = img_proc.apply_transform(p_front).unsqueeze(0).to("cuda", dtype=torch.bfloat16)
        pv2 = img_proc.apply_transform(p_wrist).unsqueeze(0).to("cuda", dtype=torch.bfloat16)
        pv = torch.cat([pv1, pv2], dim=1)  # dual-img channel cat per OpenVLA
        vis_toks = model.vision_backbone(pv).float()  # [1, 512, 2176]
        ext_vis = vis_toks[:, :256, :].flatten(1)
        vis_feat = vis_toks.flatten(1)
        proj_feat = model.projector(vis_toks.to(torch.bfloat16)).float()[:, :256, :].flatten(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            norm_act = ev.get_action(cfg, model, inputs, language, processor, head, projector, True)
        phys = np.stack([ev.process_action(a, cfg.model_family) for a in norm_act], axis=0)
        return ext_vis, vis_feat, proj_feat, phys

    # Precompute nominal references
    nom_refs = {}
    for tidx, (obs, lang) in enumerate(obs_by_pose["nom_0"]):
        nom_refs[tidx] = feat_and_act(obs, lang)

    probe_out = {}
    for pname, items in obs_by_pose.items():
        ev_dists, v_dists, p_dists, maes = [], [], [], []
        for idx, (obs, lang) in enumerate(items):
            evf, vf, pf, pa = feat_and_act(obs, lang)
            nevf, nvf, npf, npa = nom_refs[idx]
            ev_dists.append(float(1.0 - F.cosine_similarity(evf, nevf).item()))
            v_dists.append(float(1.0 - F.cosine_similarity(vf, nvf).item()))
            p_dists.append(float(1.0 - F.cosine_similarity(pf, npf).item()))
            maes.append(float(np.abs(pa[:, :6] - npa[:, :6]).mean()))
        probe_out[pname] = {
            "ext_vision_cos_dist": round(float(np.mean(ev_dists)), 6),
            "vision_cos_dist": round(float(np.mean(v_dists)), 6),
            "proj_cos_dist": round(float(np.mean(p_dists)), 6),
            "openloop_mae_6d": round(float(np.mean(maes)), 6),
        }
    return probe_out


def auc_score(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return wins / (len(pos) * len(neg))


def main():
    t0 = time.time()
    torch.cuda.set_device(0)
    policy = public_policy(STAGED_BASE, expert_name="libero_goal", horizon=8, center_crop=True)
    ev.set_seed_everywhere(7)

    tasks_data = [get_task(i) for i in range(4)]
    cam_envs = {}
    for tidx, (task, states) in enumerate(tasks_data):
        raw_env, _ = ev.get_libero_env(task, "mergevla", resolution=224)
        cam_envs[tidx] = MultiViewCameraWrapper(raw_env)

    # 1. Physics & Wrist invariance assertion + render snapshots on T1 init=20
    c0 = cam_envs[0]
    st0 = tasks_data[0][1][20]
    snap_states = {}
    for pname, y, p, d, eo in POSES:
        if eo:
            continue
        c0.reset(seed=7)
        c0.set_pose(y, p, d, ext_only=False)
        obs = c0.set_init_state(st0)
        for _ in range(10):
            obs, _, _, _ = c0.step(ev.get_libero_dummy_action("mergevla"))
        agent = ev.get_libero_image(obs)
        wrist = ev.get_libero_wrist_image(obs)
        imageio.imwrite(EXP / "frames" / f"pose_{pname}.png", agent)
        snap_states[pname] = (agent, wrist, c0.env.get_sim_state().copy())
    nom_a, nom_w, nom_s = snap_states["nom_0"]
    for pname, (ag, wr, ss) in snap_states.items():
        assert np.array_equal(nom_s, ss), f"Sim state changed on {pname}"
        assert np.array_equal(nom_w, wr), f"Wrist changed on {pname}"
        if pname != "nom_0":
            assert not np.array_equal(nom_a, ag), f"Agentview unchanged on {pname}"
    print("POSE INVARIANCE ASSERTIONS PASSED (14 dual-cam poses)", flush=True)

    # 2. Collect offline calibration observations across all 19 poses (init_id 30..33 -> 16 frames total)
    obs_by_pose = {p[0]: [] for p in POSES}
    for tidx, (task, states) in enumerate(tasks_data):
        ce = cam_envs[tidx]
        for iid in range(30, 34):
            ce.set_pose(0.0, 0.0, 1.0, ext_only=False)
            ce.reset(seed=7)
            ce.set_init_state(states[iid])
            for _ in range(10):
                ce.step(ev.get_libero_dummy_action("mergevla"))
            settled_state = ce.env.get_sim_state().copy()
            for pname, y, p, d, eo in POSES:
                ce.set_pose(y, p, d, ext_only=eo)
                raw_obs = ce.env.regenerate_obs_from_state(settled_state)
                obs_by_pose[pname].append((ce._mask_obs(raw_obs), task.language))
    probes = compute_offline_probe(policy, obs_by_pose)
    print("OFFLINE PROBES COMPUTED", flush=True)

    # 3. Closed-loop zero-shot boundary sweep on dev states 20..24 (5 states x 4 tasks = 20 eps/pose)
    rows = []
    pose_summaries = []
    dev_ids = [20, 21, 22, 23, 24]
    for pname, y, p, d, eo in POSES:
        t_ok = {}
        tot_ok = 0
        for tidx, (task, states) in enumerate(tasks_data):
            ce = cam_envs[tidx]
            ce.set_pose(y, p, d, ext_only=eo)
            tk_ok = 0
            for iid in dev_ids:
                ok, steps, sha = run_episode(ce, states[iid], 7, policy, task.language)
                tk_ok += int(ok)
                tot_ok += int(ok)
                rows.append({
                    "pose": pname, "yaw_deg": y, "pitch_deg": p, "dist_scale": d, "ext_only": int(eo),
                    "task_label": f"T{tidx+1}", "init_id": iid, "init_sha256": sha,
                    "success": int(ok), "steps": steps,
                })
            t_ok[f"T{tidx+1}"] = tk_ok
        rate = tot_ok / 20.0
        ps = {
            "pose": pname, "yaw_deg": y, "pitch_deg": p, "dist_scale": d, "ext_only": eo,
            "successes": tot_ok, "n": 20, "rate": rate, "tasks": t_ok, **probes[pname],
        }
        pose_summaries.append(ps)
        print(f"[BOUNDARY] {pname:14s} (y={y:+5.0f},p={p:+4.0f},d={d:.2f},ext={int(eo)}): {tot_ok:2d}/20 ({rate*100:5.1f}%) | vis_cos={probes[pname]['vision_cos_dist']:.4f} mae6={probes[pname]['openloop_mae_6d']:.4f} | {t_ok}", flush=True)

    for ce in cam_envs.values():
        ce.close()

    with open(EXP / "results/exp14_a_boundary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Probe predictive stats for failure (<50% success)
    y_fail = [1 if s["rate"] < 0.50 else 0 for s in pose_summaries]
    vis_scores = [s["vision_cos_dist"] for s in pose_summaries]
    proj_scores = [s["proj_cos_dist"] for s in pose_summaries]
    mae_scores = [s["openloop_mae_6d"] for s in pose_summaries]
    rates = [s["rate"] for s in pose_summaries]

    # Select 4 diverse hard dual-cam viewpoints (covering +yaw, -yaw, steep/near, far/opposite)
    dual_hard = [s for s in pose_summaries if not s["ext_only"] and s["pose"] != "nom_0"]
    # Pick 4 complementary poses with distinct yaw signs & rate < 0.50 (fallback lowest rate per quadrant)
    quadrants = [
        lambda s: s["yaw_deg"] > 0 and abs(s["pitch_deg"]) < 1e-3,
        lambda s: s["yaw_deg"] < 0 and abs(s["pitch_deg"]) < 1e-3,
        lambda s: s["yaw_deg"] > 0 and s["pitch_deg"] > 0,
        lambda s: s["yaw_deg"] < 0 and abs(s["pitch_deg"]) > 0,
    ]
    selected_views = []
    for qi, qfn in enumerate(quadrants):
        cands = sorted([s for s in dual_hard if qfn(s)], key=lambda s: (s["rate"], -abs(s["yaw_deg"])))
        selected_views.append({"view_id": f"V{qi+1}", **cands[0]})

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "poses": pose_summaries,
        "probe_diagnostics": {
            "pearson_r_vis_cos_vs_rate": round(float(np.corrcoef(vis_scores, rates)[0, 1]), 4),
            "pearson_r_proj_cos_vs_rate": round(float(np.corrcoef(proj_scores, rates)[0, 1]), 4),
            "pearson_r_mae6d_vs_rate": round(float(np.corrcoef(mae_scores, rates)[0, 1]), 4),
            "auroc_vis_cos_fail_lt50": round(auc_score(y_fail, vis_scores), 4),
            "auroc_proj_cos_fail_lt50": round(auc_score(y_fail, proj_scores), 4),
            "auroc_mae6d_fail_lt50": round(auc_score(y_fail, mae_scores), 4),
        },
        "selected_views": selected_views,
    }
    with open(EXP / "results/exp14_a_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(EXP / "results/exp14_a_selected_views.json", "w") as f:
        json.dump(selected_views, f, indent=2)
    print("DONE EXP14_A SELECTED:", json.dumps(selected_views, indent=2))


if __name__ == "__main__":
    main()
