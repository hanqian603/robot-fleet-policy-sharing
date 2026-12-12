"""Exp 14-B1: Exact Multi-View Demo Rendering, Independent Full-FT (T1@V1..T4@V4), and Module Compatibility Audit."""
import copy
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F

ROOT_CROSS = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = Path("/workspace/outputs/exp14-viewpoint-20261209")
STAGED_BASE = EXP / "staged_base/goal"

sys.path.insert(0, "/workspace/MergeVLA")
sys.path.insert(0, str(ROOT_CROSS))
sys.path.insert(0, str(EXP / "scripts"))

from experiments.robot.libero import run_libero_eval as ev
from experiments.robot.libero.libero_utils import quat2axisangle
from experiments.robot.openvla_utils import normalize_proprio
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import NUM_ACTIONS_CHUNK
from prismatic.vla.datasets import RLDSBatchTransform
from qualify_experts import public_policy, predict
from stations import get_task
from exp14_a_viewpoint_boundary import MultiViewCameraWrapper

UPDATES = 480
EVAL_INTERVAL = 160
BATCH_SIZE = 4


def native_state(obs):
    return np.r_[
        obs["robot0_eef_pos"],
        quat2axisangle(obs["robot0_eef_quat"].copy()),
        obs["robot0_gripper_qpos"],
    ].astype(np.float32)


def use_physical_motion_outputs(head, stats):
    layer = head.model.fc2
    motion_low = torch.as_tensor(stats["action"]["q01"][:6], device=layer.weight.device, dtype=layer.weight.dtype)
    motion_high = torch.as_tensor(stats["action"]["q99"][:6], device=layer.weight.device, dtype=layer.weight.dtype)
    scale, offset = (motion_high - motion_low) / 2, (motion_high + motion_low) / 2
    with torch.no_grad():
        layer.weight[:6].mul_(scale[:, None])
        layer.bias[:6].mul_(scale).add_(offset)
    stats = copy.deepcopy(stats)
    stats["action"] = {"q01": [-1.0] * 6 + [0.0], "q99": [1.0] * 7, "mask": [True] * 6 + [False]}
    return stats


def collect_multiview_demos(selected_views, policy):
    tasks_data = [get_task(i) for i in range(4)]
    poses = [("V0", 0.0, 0.0, 1.0)] + [
        (v["view_id"], float(v["yaw_deg"]), float(v["pitch_deg"]), float(v["dist_scale"]))
        for v in selected_views
    ]
    manifest = {}

    for tidx, (task, states) in enumerate(tasks_data):
        t_lbl = f"T{tidx+1}"
        train_path = EXP / "demos" / f"train_{t_lbl}.h5"
        calib_path = EXP / "demos" / f"calib_{t_lbl}.h5"
        if train_path.exists() and calib_path.exists():
            print(f"[DEMO] {t_lbl} already cached, skipping.", flush=True)
            continue

        raw_env, _ = ev.get_libero_env(task, "mergevla", resolution=224)
        ce = MultiViewCameraWrapper(raw_env)

        def collect_split(split_name, init_pool, target_count, seed_base, out_h5):
            eps = []
            attempt = 0
            while len(eps) < target_count and attempt < target_count * 4:
                iid = init_pool[attempt % len(init_pool)]
                seed = seed_base + attempt
                ce.set_pose(0.0, 0.0, 1.0, ext_only=False)
                obs = ce.reset(seed=seed)
                obs = ce.set_init_state(states[iid])
                for _ in range(10):
                    obs, _, _, _ = ce.step(ev.get_libero_dummy_action("mergevla"))
                actions = deque()
                traj = []
                done = False
                for step in range(300):
                    sim_st = ce.env.get_sim_state().copy()
                    wrist = ev.get_libero_wrist_image(obs).copy()
                    prop = native_state(obs)
                    if not actions:
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                            preds = predict(policy, obs, task.language)
                        if attempt >= len(init_pool):
                            # Add tiny jitter on retry if deterministic base missed an init state
                            rng_j = np.random.default_rng(seed)
                            preds = [
                                np.r_[a[:6] + rng_j.normal(0, 0.02, 6), a[6:7]]
                                for a in preds
                            ]
                        actions.extend(preds)
                    act = np.asarray(actions.popleft(), dtype=np.float32)
                    traj.append((sim_st, wrist, prop, act))
                    obs, _, done, _ = ce.step(act.tolist())
                    if done:
                        break
                ok = bool(done and ce.env.check_success())
                attempt += 1
                if not ok:
                    continue

                # Replay physics states cleanly across V0..V4 for identical multi-view observations
                views_rgb = {vp[0]: [] for vp in poses}
                for sim_st, _, _, _ in traj:
                    for v_lbl, y, p, d in poses:
                        ce.set_pose(y, p, d, ext_only=False)
                        v_obs = ce.env.regenerate_obs_from_state(sim_st)
                        views_rgb[v_lbl].append(ev.get_libero_image(v_obs).copy())
                eps.append({
                    "init_id": iid,
                    "steps": len(traj),
                    "wrist": np.stack([x[1] for x in traj], axis=0),
                    "proprio": np.stack([x[2] for x in traj], axis=0),
                    "action": np.stack([x[3] for x in traj], axis=0),
                    **{f"front_{v_lbl}": np.stack(views_rgb[v_lbl], axis=0) for v_lbl, _, _, _ in poses},
                })
                print(f"[DEMO] {t_lbl} {split_name}: {len(eps)}/{target_count} (init={iid}, steps={len(traj)})", flush=True)

            assert len(eps) == target_count, f"Failed {t_lbl} {split_name}: {len(eps)}/{target_count}"
            tmp_h5 = out_h5.with_suffix(".partial")
            with h5py.File(tmp_h5, "w") as hf:
                hf.attrs["task_label"] = t_lbl
                hf.attrs["language"] = task.language
                for ei, ep in enumerate(eps):
                    g = hf.create_group(f"ep_{ei}")
                    g.attrs["init_id"] = ep["init_id"]
                    for k, arr in ep.items():
                        if isinstance(arr, np.ndarray):
                            comp = "lzf" if arr.ndim >= 3 else None
                            g.create_dataset(k, data=arr, compression=comp)
            tmp_h5.rename(out_h5)
            return sum(e["steps"] for e in eps)

        tr_steps = collect_split("train", list(range(34, 50)), 16, 51000 + tidx * 100, train_path)
        ca_steps = collect_split("calib", list(range(30, 34)), 4, 52000 + tidx * 100, calib_path)
        ce.close()
        manifest[t_lbl] = {"train_steps": tr_steps, "calib_steps": ca_steps}

    with open(EXP / "results/exp14_b1_demo_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def load_episodes(h5_path, view_key, max_eps=None):
    eps = []
    with h5py.File(h5_path, "r") as hf:
        keys = sorted(hf.keys(), key=lambda x: int(x.split("_")[1]))
        if max_eps is not None:
            keys = keys[:max_eps]
        for k in keys:
            g = hf[k]
            act = g["action"][:]
            grip = act[:, 6] > 0
            switches = np.flatnonzero(grip[1:] != grip[:-1]) + 1
            window = np.arange(-8, 9)
            near_sw = np.flatnonzero(np.isin(np.arange(len(grip)), (switches[:, None] + window).ravel()))
            eps.append({
                "front": g[f"front_{view_key}"][:],
                "wrist": g["wrist"][:],
                "proprio": g["proprio"][:],
                "action": act,
                "near_switch": near_sw,
            })
    return eps


def sample_batch(eps, rng, transform, collator, stats, key, language, size):
    rows = []
    for _ in range(size):
        ep = eps[int(rng.integers(len(eps)))]
        ns = ep["near_switch"]
        if len(ns) and rng.random() < 0.35:
            frame = int(rng.choice(ns))
        else:
            frame = int(rng.integers(len(ep["action"])))
        action = ep["action"][frame : frame + NUM_ACTIONS_CHUNK].astype(np.float32).copy()
        missing = NUM_ACTIONS_CHUNK - len(action)
        if missing:
            action = np.pad(action, ((0, missing), (0, 0)), mode="edge")
        action[:, 6] = (1.0 - action[:, 6]) / 2.0
        state = normalize_proprio(ep["proprio"][frame], stats["proprio"]).astype(np.float32)
        rows.append(
            transform(
                dict(
                    dataset_name=key,
                    action=action,
                    observation=dict(
                        image_primary=[ep["front"][frame]],
                        image_wrist=[ep["wrist"][frame]],
                        proprio=state,
                    ),
                    task={"language_instruction": language.encode()},
                )
            )
        )
    return {
        name: value.cuda() if isinstance(value, torch.Tensor) else value
        for name, value in collator(rows).items()
    }


def eval_on_dev(policy, tidx, view_cfg, dev_ids=range(20, 30)):
    task, states = get_task(tidx)
    raw_env, _ = ev.get_libero_env(task, "mergevla", resolution=224)
    ce = MultiViewCameraWrapper(raw_env)
    ce.set_pose(view_cfg["yaw_deg"], view_cfg["pitch_deg"], view_cfg["dist_scale"], ext_only=False)
    rows = []
    succs = 0
    steps_sum = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for iid in dev_ids:
            obs = ce.reset(seed=7)
            obs = ce.set_init_state(states[iid])
            sha = hashlib.sha256(np.asarray(ce.env.get_sim_state()).tobytes()).hexdigest()
            for _ in range(10):
                obs, _, _, _ = ce.step(ev.get_libero_dummy_action("mergevla"))
            cam_delta = float(np.linalg.norm(ce.env.sim.model.cam_pos[ce.agent_id] - ce.nom_pos))
            assert cam_delta > 0.05, f"Pose lost on dev eval! delta={cam_delta}"
            actions = deque()
            done = False
            for step in range(1, 301):
                if not actions:
                    actions.extend(predict(policy, obs, task.language))
                act = actions.popleft()
                obs, _, done, _ = ce.step(np.asarray(act).tolist())
                if done:
                    break
            ok = bool(done and ce.env.check_success())
            succs += int(ok)
            steps_sum += step
            rows.append({
                "task_label": f"T{tidx+1}", "view_id": view_cfg["view_id"],
                "init_id": iid, "init_sha256": sha, "success": int(ok), "steps": step,
            })
    ce.close()
    return (succs, -steps_sum), rows


def lr_cos(step, total, warmup=40):
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def train_fullft_specialists(selected_views):
    spec = importlib.util.spec_from_file_location("native_finetune", "/workspace/MergeVLA/vla-scripts/finetune.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)

    all_dev_rows = []
    train_summary = {}

    for tidx in range(4):
        t_lbl = f"T{tidx+1}"
        v_cfg = selected_views[tidx]
        v_lbl = v_cfg["view_id"]
        out_dir = EXP / "models" / f"fullft_{t_lbl}_{v_lbl}"
        if (out_dir / "model.safetensors").exists():
            print(f"[FULLFT] {t_lbl}@{v_lbl} already exists, evaluating dev.", flush=True)
            pol = public_policy(out_dir, expert_name=t_lbl, horizon=8, center_crop=True)
            sc, d_rows = eval_on_dev(pol, tidx, v_cfg)
            all_dev_rows.extend(d_rows)
            train_summary[t_lbl] = {"view_id": v_lbl, "dev_successes": sc[0], "dev_episodes": 10}
            del pol
            gc.collect()
            torch.cuda.empty_cache()
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        seed = 400 + tidx
        np.random.seed(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        task, _ = get_task(tidx)

        cfg, backbone, head, projector, processor = public_policy(STAGED_BASE, "libero_goal", horizon=8)
        head, projector = head.float(), projector.float()
        stats = use_physical_motion_outputs(head, backbone.norm_stats[cfg.unnorm_key])
        backbone.norm_stats[t_lbl] = stats
        cfg.unnorm_key = t_lbl
        processor.save_pretrained(out_dir)

        model = get_peft_model(
            backbone,
            LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", init_lora_weights="gaussian"),
        )
        model.base_model.model.action_queries.weight.requires_grad_(True)

        lora_params = [p for p in model.parameters() if p.requires_grad]
        head_params = list(head.parameters()) + list(projector.parameters())
        optimizer = torch.optim.AdamW([
            {"params": lora_params, "lr": 5e-5},
            {"params": head_params, "lr": 1e-4},
        ], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=[lambda s: lr_cos(s, UPDATES), lambda s: lr_cos(s, UPDATES)]
        )

        tokenizer = ActionTokenizer(processor.tokenizer)
        transform = RLDSBatchTransform(
            tokenizer, processor.tokenizer, processor.image_processor.apply_transform,
            PurePromptBuilder, use_wrist_image=True, use_minivlm=True,
        )
        collator = PaddedCollatorForActionPrediction(
            processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
        )
        captured = {}

        def predict_fn(*inputs, **kwargs):
            captured["action"] = head.predict_action(*inputs, **kwargs)
            return captured["action"]

        fit_args = dict(
            vla=model,
            action_head=SimpleNamespace(module=SimpleNamespace(predict_action=predict_fn)),
            proprio_projector=projector,
            action_tokenizer=tokenizer,
            device_id=0,
            use_l1_regression=True,
            use_proprio=True,
            use_film=False,
            num_patches=head.num_task_tokens,
            cfg=SimpleNamespace(phase="Inference"),
        )

        eps = load_episodes(EXP / "demos" / f"train_{t_lbl}.h5", v_lbl)
        best_score = None
        best_step = 0
        t_s = time.time()

        for step in range(1, UPDATES + 1):
            model.train()
            head.train()
            projector.train()
            values = sample_batch(eps, rng, transform, collator, stats, t_lbl, task.language, BATCH_SIZE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native.run_forward_pass(batch=values, **fit_args)
                pred = captured.pop("action").float()
                target = values["actions"].float()
                motion = F.l1_loss(pred[..., :6], target[..., :6])
                gripper = F.binary_cross_entropy_with_logits(4 * (pred[..., 6] - 0.5), target[..., 6])
                loss = motion + 0.18 * gripper + 0.12 * F.l1_loss(pred[..., 6], target[..., 6])
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            optimizer.step()
            sched.step()
            if step == 1 or step % 80 == 0:
                print(f"[FULLFT {t_lbl}@{v_lbl}] step {step:3d}/{UPDATES} l1={motion.item():.4f} bce={gripper.item():.4f} ({time.time()-t_s:.1f}s)", flush=True)

            if step % EVAL_INTERVAL == 0 or step == UPDATES:
                model.eval()
                head.eval()
                projector.eval()
                sc, _ = eval_on_dev((cfg, model.base_model.model, head, projector, processor), tidx, v_cfg)
                print(f"[FULLFT-DEV {t_lbl}@{v_lbl}] step={step} dev={sc[0]}/10", flush=True)
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_step = step
                    model.save_pretrained(out_dir / "selected-adapter")
                    torch.save({k: v.bfloat16().cpu() for k, v in head.state_dict().items()}, out_dir / "action_head--checkpoint.pt")
                    torch.save({k: v.bfloat16().cpu() for k, v in projector.state_dict().items()}, out_dir / "proprio_projector--checkpoint.pt")
                    torch.save(model.base_model.model.action_queries.weight.detach().cpu(), out_dir / "action_queries.pt")
                if sc[0] == 10:
                    break

        train_sec = time.time() - t_s
        del model, backbone, optimizer, sched, fit_args, head, projector
        gc.collect()
        torch.cuda.empty_cache()

        # Merge LoRA cleanly and save full specialist checkpoint
        _, backbone, _, _, _ = public_policy(STAGED_BASE, "libero_goal")
        backbone.norm_stats[t_lbl] = stats
        queries = torch.load(out_dir / "action_queries.pt", weights_only=True)
        with torch.no_grad():
            backbone.action_queries.weight.copy_(queries.to(backbone.action_queries.weight.dtype))
        merged = PeftModel.from_pretrained(backbone, out_dir / "selected-adapter").merge_and_unload(safe_merge=True)
        merged.save_pretrained(out_dir)
        del merged, backbone
        gc.collect()
        torch.cuda.empty_cache()

        (out_dir / "dataset_statistics.json").write_text(json.dumps({t_lbl: stats}, indent=2))
        # Final dev verification from exported checkpoint
        pol = public_policy(out_dir, expert_name=t_lbl, horizon=8, center_crop=True)
        sc, d_rows = eval_on_dev(pol, tidx, v_cfg)
        all_dev_rows.extend(d_rows)
        train_summary[t_lbl] = {
            "view_id": v_lbl,
            "best_step": best_step,
            "train_sec": round(train_sec, 1),
            "dev_successes": sc[0],
            "dev_episodes": 10,
            "dev_rate": sc[0] / 10.0,
        }
        print(f"[FULLFT EXPORTED] {t_lbl}@{v_lbl}: dev={sc[0]}/10 in {train_sec:.1f}s", flush=True)
        del pol
        gc.collect()
        torch.cuda.empty_cache()

    with open(EXP / "results/exp14_b1_fullft_dev.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_dev_rows[0].keys()))
        w.writeheader()
        w.writerows(all_dev_rows)
    return train_summary


def classify_backbone_key(k):
    if k.startswith("vision_backbone.featurizer."):
        return "vision_featurizer"
    if k.startswith("vision_backbone.fused_featurizer."):
        return "vision_fused"
    if k.startswith("projector."):
        return "vision_projector"
    if k.startswith("action_queries."):
        return "action_queries"
    if k.startswith("language_model.model.layers."):
        idx = int(k.split("language_model.model.layers.")[1].split(".")[0])
        if idx < 8:
            return "lm_early"
        if idx < 16:
            return "lm_mid"
        return "lm_late"
    if k.startswith("language_model."):
        return "lm_late"
    raise ValueError(f"Unmapped backbone key: {k}")


def classify_head_key(k):
    if k.startswith("model.mlp_resnet_blocks."):
        idx = int(k.split("model.mlp_resnet_blocks.")[1].split(".")[0])
        return "head_0_19" if idx <= 19 else "head_20_23"
    if k.startswith("model.layer_norm2.") or k.startswith("model.fc2."):
        return "head_ln2_fc2"
    return "head_0_19"  # layer_norm1 + fc1


MODULE_GROUPS = [
    "vision_featurizer",
    "vision_fused",
    "vision_projector",
    "lm_early",
    "lm_mid",
    "lm_late",
    "action_queries",
    "proprio_projector",
    "head_0_19",
    "head_20_23",
    "head_ln2_fc2",
]


@torch.no_grad()
def run_module_compatibility_audit(selected_views):
    base_cfg, base_bb, base_head_raw, base_prop_raw, _ = public_policy(STAGED_BASE, "libero_goal")
    base_bb_sd = {k: v.detach().float().cpu() for k, v in base_bb.state_dict().items()}
    # Match physical motion stats on base_head_raw too so comparison is 100% scale-aligned
    base_stats = use_physical_motion_outputs(base_head_raw.float(), base_bb.norm_stats[base_cfg.unnorm_key])
    base_hd_sd = {k: v.detach().float().cpu() for k, v in base_head_raw.state_dict().items()}
    base_pr_sd = {k: v.detach().float().cpu() for k, v in base_prop_raw.state_dict().items()}
    del base_bb, base_head_raw, base_prop_raw
    gc.collect()
    torch.cuda.empty_cache()

    sp_sds = {}
    sp_pols = {}
    for tidx in range(4):
        t_lbl = f"T{tidx+1}"
        v_lbl = selected_views[tidx]["view_id"]
        d_path = EXP / "models" / f"fullft_{t_lbl}_{v_lbl}"
        pol = public_policy(d_path, expert_name=t_lbl, horizon=8, center_crop=True)
        cfg, m, hd, pr, proc = pol
        sp_pols[t_lbl] = pol
        sp_sds[t_lbl] = {
            "bb": {k: v.detach().float().cpu().clone() for k, v in m.state_dict().items()},
            "hd": {k: v.detach().float().cpu().clone() for k, v in hd.state_dict().items()},
            "pr": {k: v.detach().float().cpu().clone() for k, v in pr.state_dict().items()},
        }

    # Build 4-station Mean-All
    mean_sd = {
        part: {
            k: torch.stack([sp_sds[f"T{i+1}"][part][k] for i in range(4)], dim=0).mean(dim=0)
            for k in sp_sds["T1"][part]
        }
        for part in ("bb", "hd", "pr")
    }

    # Load 16 calibration frames per task at its assigned viewpoint
    calib_obs = {}
    for tidx in range(4):
        t_lbl = f"T{tidx+1}"
        v_lbl = selected_views[tidx]["view_id"]
        task, _ = get_task(tidx)
        eps = load_episodes(EXP / "demos" / f"calib_{t_lbl}.h5", v_lbl)
        frames = []
        for fi in range(16):
            ep = eps[fi % len(eps)]
            t = int((fi // len(eps)) * (len(ep["action"]) // 4))
            obs = {
                "agentview_image": ep["front"][t],
                "robot0_eye_in_hand_image": ep["wrist"][t],
                "robot0_eef_pos": ep["proprio"][t][:3],
                # We already stored 8D proprio -> pass directly into prepare-compatible dict
            }
            frames.append((ep["front"][t], ep["wrist"][t], ep["proprio"][t], task.language))
        calib_obs[t_lbl] = frames

    def eval_calib(pol, frames, ref_preds=None):
        cfg, m, hd, pr, proc = pol
        rsz = ev.get_image_resize_size(cfg)
        preds = []
        maes = []
        flips = []
        for idx, (front, wrist, prop, lang) in enumerate(frames):
            inp = {
                "full_image": ev.resize_image_for_policy(front, rsz),
                "wrist_image": ev.resize_image_for_policy(wrist, rsz),
                "state": prop,
            }
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                na = ev.get_action(cfg, m, inp, lang, proc, hd, pr, True)
            pa = np.stack([ev.process_action(a, cfg.model_family) for a in na], axis=0)
            preds.append(pa)
            if ref_preds is not None:
                diff = np.abs(pa[:, :6] - ref_preds[idx][:, :6]).mean()
                fl = ((pa[:, 6] > 0) != (ref_preds[idx][:, 6] > 0)).mean()
                maes.append(float(diff))
                flips.append(float(fl))
        if ref_preds is None:
            return preds
        return float(np.mean(maes)), float(np.mean(flips))

    refs = {t_lbl: eval_calib(sp_pols[t_lbl], calib_obs[t_lbl]) for t_lbl in ("T1", "T2", "T3", "T4")}

    def compute_rel_f(ref_part_sd, sp_part_sd, keys):
        num = sum(float((sp_part_sd[k] - ref_part_sd[k]).pow(2).sum().item()) for k in keys)
        den = sum(float(ref_part_sd[k].pow(2).sum().item()) for k in keys)
        return math.sqrt(num / max(1e-12, den))

    audit_rows = []
    for g in MODULE_GROUPS:
        maes_mean, flips_mean, maes_base, flips_base, rf_mean, rf_base, params_n = [], [], [], [], [], [], 0
        for tidx in range(4):
            t_lbl = f"T{tidx+1}"
            cfg, m, hd, pr, proc = sp_pols[t_lbl]
            if g == "proprio_projector":
                keys = list(sp_sds[t_lbl]["pr"].keys())
                params_n = sum(sp_sds[t_lbl]["pr"][k].numel() for k in keys)
                rf_mean.append(compute_rel_f(mean_sd["pr"], sp_sds[t_lbl]["pr"], keys))
                rf_base.append(compute_rel_f(base_pr_sd, sp_sds[t_lbl]["pr"], keys))
                # Swap to Mean
                pr.load_state_dict({k: mean_sd["pr"][k].to(pr.fc1.weight.dtype) for k in keys}, strict=True)
                mm, fm = eval_calib(sp_pols[t_lbl], calib_obs[t_lbl], refs[t_lbl])
                # Swap to Base
                pr.load_state_dict({k: base_pr_sd[k].to(pr.fc1.weight.dtype) for k in keys}, strict=True)
                mb, fb = eval_calib(sp_pols[t_lbl], calib_obs[t_lbl], refs[t_lbl])
                # Restore
                pr.load_state_dict({k: sp_sds[t_lbl]["pr"][k].to(pr.fc1.weight.dtype) for k in keys}, strict=True)
            elif g.startswith("head_"):
                keys = [k for k in sp_sds[t_lbl]["hd"] if classify_head_key(k) == g]
                params_n = sum(sp_sds[t_lbl]["hd"][k].numel() for k in keys)
                rf_mean.append(compute_rel_f(mean_sd["hd"], sp_sds[t_lbl]["hd"], keys))
                rf_base.append(compute_rel_f(base_hd_sd, sp_sds[t_lbl]["hd"], keys))
                cur = hd.state_dict()
                for k in keys:
                    cur[k] = mean_sd["hd"][k].to(cur[k].dtype)
                hd.load_state_dict(cur, strict=True)
                mm, fm = eval_calib(sp_pols[t_lbl], calib_obs[t_lbl], refs[t_lbl])
                for k in keys:
                    cur[k] = base_hd_sd[k].to(cur[k].dtype)
                hd.load_state_dict(cur, strict=True)
                mb, fb = eval_calib(sp_pols[t_lbl], calib_obs[t_lbl], refs[t_lbl])
                for k in keys:
                    cur[k] = sp_sds[t_lbl]["hd"][k].to(cur[k].dtype)
                hd.load_state_dict(cur, strict=True)
            else:
                keys = [k for k in sp_sds[t_lbl]["bb"] if classify_backbone_key(k) == g]
                params_n = sum(sp_sds[t_lbl]["bb"][k].numel() for k in keys)
                rf_mean.append(compute_rel_f(mean_sd["bb"], sp_sds[t_lbl]["bb"], keys))
                rf_base.append(compute_rel_f(base_bb_sd, sp_sds[t_lbl]["bb"], keys))
                # Swap only targeted keys in place cleanly
                with torch.no_grad():
                    sd_live = m.state_dict()
                    for k in keys:
                        sd_live[k].copy_(mean_sd["bb"][k].to(sd_live[k].dtype))
                    mm, fm = eval_calib(sp_pols[t_lbl], calib_obs[t_lbl], refs[t_lbl])
                    for k in keys:
                        sd_live[k].copy_(base_bb_sd[k].to(sd_live[k].dtype))
                    mb, fb = eval_calib(sp_pols[t_lbl], calib_obs[t_lbl], refs[t_lbl])
                    for k in keys:
                        sd_live[k].copy_(sp_sds[t_lbl]["bb"][k].to(sd_live[k].dtype))

            maes_mean.append(mm); flips_mean.append(fm)
            maes_base.append(mb); flips_base.append(fb)

        row = {
            "module": g,
            "params_M": round(params_n / 1e6, 4),
            "mib_bf16": round(params_n * 2 / (1024 ** 2), 3),
            "rel_F_vs_mean": round(float(np.mean(rf_mean)), 6),
            "rel_F_vs_base": round(float(np.mean(rf_base)), 6),
            "swap_mean_mae6d": round(float(np.mean(maes_mean)), 6),
            "swap_mean_flip": round(float(np.mean(flips_mean)), 6),
            "swap_base_mae6d": round(float(np.mean(maes_base)), 6),
            "swap_base_flip": round(float(np.mean(flips_base)), 6),
        }
        audit_rows.append(row)
        print(f"[AUDIT] {g:20s} mib={row['mib_bf16']:6.2f} relF_base={row['rel_F_vs_base']:.5f} swap_base_mae6={row['swap_base_mae6d']:.5f} swap_mean_mae6={row['swap_mean_mae6d']:.5f}", flush=True)

    with open(EXP / "results/exp14_b1_module_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    for p in sp_pols.values():
        del p
    gc.collect()
    torch.cuda.empty_cache()
    return audit_rows


def main():
    t0 = time.time()
    torch.cuda.set_device(0)
    with open(EXP / "results/exp14_a_selected_views.json") as f:
        selected_views = json.load(f)

    # 1. Exact Multi-View Demo Collection (using staged nominal Goal policy)
    base_pol = public_policy(STAGED_BASE, expert_name="libero_goal", horizon=8, center_crop=True)
    collect_multiview_demos(selected_views, base_pol)
    del base_pol
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Full-FT Specialists on (T1@V1, T2@V2, T3@V3, T4@V4)
    train_summary = train_fullft_specialists(selected_views)

    # 3. Module Compatibility Audit
    audit_rows = run_module_compatibility_audit(selected_views)

    r_mean = float(np.corrcoef([r["rel_F_vs_mean"] for r in audit_rows], [r["swap_mean_mae6d"] for r in audit_rows])[0, 1])
    r_base = float(np.corrcoef([r["rel_F_vs_base"] for r in audit_rows], [r["swap_base_mae6d"] for r in audit_rows])[0, 1])
    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "selected_views": selected_views,
        "fullft_dev_summary": train_summary,
        "overall_fullft_dev_rate": round(sum(v["dev_successes"] for v in train_summary.values()) / 40.0, 4),
        "pearson_r_relF_vs_mae6_mean": round(r_mean, 4),
        "pearson_r_relF_vs_mae6_base": round(r_base, 4),
    }
    with open(EXP / "results/exp14_b1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE EXP14_B1:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
