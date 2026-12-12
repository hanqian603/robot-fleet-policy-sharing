"""Exp 12-B: High-drift cross-suite stress test (LIBERO Spatial/Object/Goal/Long10) testing Hypothesis H3."""
import csv
import gc
import hashlib
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = ROOT / "exp12-20261207"
OUT = EXP / "exp12b"
SUITES_DIR = EXP / "inputs_suites"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/workspace/MergeVLA")
from experiments.robot.libero import run_libero_eval as ev
from libero.libero import benchmark

SUITES = (
    ("Spatial", "libero_spatial"),
    ("Object", "libero_object"),
    ("Goal", "libero_goal"),
    ("Long10", "libero_10"),
)
PROBE_EPISODE_IDX = 5       # Strictly disjoint from eval episodes [0, 1, 2]
EVAL_TASK_IDS = tuple(range(10))
EVAL_EPISODE_IDS = (0, 1, 2)  # 10 tasks x 3 paired init states = 30/suite (120 total/arm)

VLM_GROUPS = (
    "vision_featurizer",
    "vision_fused",
    "vision_projector",
    "lm_early",
    "lm_mid",
    "lm_late",
    "other",
    "action_queries",
)

# Cumulative prefix stages across VLM + Head
PREFIX_STAGES = (
    ("1_v_feat", {"vision_featurizer"}, False),
    ("2_v_fused", {"vision_featurizer", "vision_fused"}, False),
    ("3_v_proj", {"vision_featurizer", "vision_fused", "vision_projector"}, False),
    ("4_lm_early", {"vision_featurizer", "vision_fused", "vision_projector", "lm_early", "other"}, False),
    ("5_lm_mid", {"vision_featurizer", "vision_fused", "vision_projector", "lm_early", "other", "lm_mid"}, False),
    ("6_full_vlm_no_aq", {"vision_featurizer", "vision_fused", "vision_projector", "lm_early", "other", "lm_mid", "lm_late"}, False),
    ("7_full_vlm_aq", set(VLM_GROUPS), False),
    ("8_vlm_head_kstar", set(VLM_GROUPS), True),
)


def strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def clean_to_dev(sd, dev):
    return {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in strip_module(sd).items()}


def group_of(k: str) -> str:
    if k == "action_queries.weight":
        return "action_queries"
    if k.startswith("vision_backbone.featurizer."):
        return "vision_featurizer"
    if k.startswith("vision_backbone.fused_featurizer."):
        return "vision_fused"
    if k.startswith("projector."):
        return "vision_projector"
    if k.startswith("language_model.model.layers."):
        lid = int(k.split(".")[3])
        if lid < 8:
            return "lm_early"
        if lid < 16:
            return "lm_mid"
        return "lm_late"
    return "other"


def head_prefixes(k_end: int):
    return (
        "model.layer_norm1.",
        "model.fc1.",
        *(f"model.mlp_resnet_blocks.{i}." for i in range(k_end + 1)),
    )


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n) * 2.0)


def make_cfg(ckpt_dir: Path, suite_name: str):
    cfg = ev.GenerateConfig(
        model_family="mergevla",
        pretrained_checkpoint=str(ckpt_dir),
        use_minivlm=True,
        num_images_in_input=2,
        center_crop=True,
        num_open_loop_steps=8,
        task_suite_name=suite_name,
        unnorm_key=suite_name,
        env_img_res=256,
    )
    cfg.expert_name = suite_name
    cfg.use_router = False
    ev.validate_config(cfg)
    return cfg


def build_mean_weights():
    """Compute uniform FP32 elementwise average of VLM and ActionHead across the 4 LIBERO suite specialists."""
    suite_names = [s[0] for s in SUITES]
    mean_vlm = {}
    with safe_open(SUITES_DIR / suite_names[0] / "model.safetensors", framework="pt") as f0:
        keys = list(f0.keys())
        for k in keys:
            t0 = f0.get_tensor(k)
            if t0.is_floating_point():
                mean_vlm[k] = t0.float().clone()
            else:
                mean_vlm[k] = t0.clone()

    for sname in suite_names[1:]:
        with safe_open(SUITES_DIR / sname / "model.safetensors", framework="pt") as fs:
            for k in keys:
                if mean_vlm[k].is_floating_point():
                    mean_vlm[k].add_(fs.get_tensor(k).float())

    for k in keys:
        if mean_vlm[k].is_floating_point():
            mean_vlm[k].div_(len(suite_names))
            # Cast back to bf16 to match stored checkpoint precision
            mean_vlm[k] = mean_vlm[k].to(torch.bfloat16)

    mean_head = {}
    h0 = strip_module(torch.load(SUITES_DIR / suite_names[0] / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
    for k, v in h0.items():
        mean_head[k] = v.float().clone() if v.is_floating_point() else v.clone()
    for sname in suite_names[1:]:
        hs = strip_module(torch.load(SUITES_DIR / sname / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
        for k in h0:
            if mean_head[k].is_floating_point():
                mean_head[k].add_(hs[k].float())
    for k in h0:
        if mean_head[k].is_floating_point():
            mean_head[k] = (mean_head[k] / len(suite_names)).to(h0[k].dtype)

    return mean_vlm, mean_head


def sha256_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def run_libero_episode(cfg, env, task_description, model, resize_size, processor, head, projector,
                       initial_state, seed=92000, collect_frames=0, capture_video=False):
    ev.set_seed_everywhere(seed)
    env.reset()
    if initial_state is not None:
        obs = env.set_init_state(initial_state)
        state_hash = sha256_arr(np.asarray(initial_state, dtype=np.float64))
    else:
        obs = env.get_observation()
        state_hash = "none"

    action_queue = deque(maxlen=cfg.num_open_loop_steps)
    max_steps = ev.TASK_MAX_STEPS[cfg.task_suite_name]
    t = 0
    success = False
    collected_obs = []
    replay_images = []

    while t < max_steps + cfg.num_steps_wait:
        if t < cfg.num_steps_wait:
            obs, reward, done, info = env.step(ev.get_libero_dummy_action(cfg.model_family))
            t += 1
            continue
        observation, img = ev.prepare_observation(obs, resize_size)
        if capture_video:
            replay_images.append(img)
        if len(action_queue) == 0:
            if collect_frames > 0:
                collected_obs.append((
                    observation["full_image"].copy(),
                    observation["wrist_image"].copy(),
                    observation["state"].copy(),
                ))
            actions = ev.get_action(
                cfg, model, observation, task_description,
                processor=processor, action_head=head, proprio_projector=projector,
                use_minivlm=cfg.use_minivlm,
            )
            action_queue.extend(actions)
        action = action_queue.popleft()
        action = ev.process_action(action, cfg.model_family)
        obs, reward, done, info = env.step(action.tolist())
        if done:
            success = True
            break
        t += 1

    if collect_frames > 0 and len(collected_obs) > collect_frames:
        idx = np.linspace(0, len(collected_obs) - 1, collect_frames, dtype=int)
        collected_obs = [collected_obs[i] for i in idx]

    return success, t, state_hash, collected_obs, replay_images


def collect_suite_probe_frames(bdict):
    """Collect 64 real frames per suite from task 0..9 episode_idx=5 (disjoint from eval [0,1,2])."""
    npz_path = OUT / "suite_probe_frames.npz"
    if npz_path.is_file():
        print("Reusing existing suite_probe_frames.npz", flush=True)
        return

    payload = {}
    for sname, suite_id in SUITES:
        suite = bdict[suite_id]()
        cfg = make_cfg(SUITES_DIR / sname, suite_id)
        model, head, projector, processor = ev.initialize_model(cfg)
        resize_size = ev.get_image_resize_size(cfg)

        suite_obs = []
        # Run 2 sanity checks first + collect 6-7 frames/task across all 10 tasks on episode_idx=5
        sanity_wins = 0
        for tid in range(suite.n_tasks):
            task = suite.get_task(tid)
            init_states = suite.get_task_init_states(tid)
            init_st = init_states[PROBE_EPISODE_IDX % len(init_states)]
            env, task_desc = ev.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
            try:
                with torch.inference_mode():
                    ok, steps, _, obs_list, _ = run_libero_episode(
                        cfg, env, task_desc, model, resize_size, processor, head, projector,
                        init_st, seed=91000 + tid, collect_frames=8, capture_video=False,
                    )
                sanity_wins += int(ok)
                for f_im, w_im, st in obs_list:
                    suite_obs.append((tid, task_desc, f_im, w_im, st))
                print(f"[Sanity+Probe][{sname}][T{tid}] ok={int(ok)} steps={steps} frames={len(obs_list)}", flush=True)
            finally:
                env.close()

        # Uniformly subsample exact 64 frames across the 10 tasks
        idx = np.linspace(0, len(suite_obs) - 1, 64, dtype=int)
        sel = [suite_obs[i] for i in idx]
        payload[f"{sname}_front"] = np.stack([x[2] for x in sel], axis=0)
        payload[f"{sname}_wrist"] = np.stack([x[3] for x in sel], axis=0)
        payload[f"{sname}_proprio"] = np.stack([x[4] for x in sel], axis=0)
        payload[f"{sname}_desc"] = np.array([x[1] for x in sel])
        print(f"[Sanity Summary][{sname}] ep5 pass={sanity_wins}/{suite.n_tasks}", flush=True)
        assert sanity_wins >= 4, f"Sanity check too low on {sname}: {sanity_wins}/{suite.n_tasks}"

        del model, head, projector, processor
        gc.collect()
        torch.cuda.empty_cache()

    np.savez_compressed(npz_path, **payload)
    print(f"Saved {npz_path}", flush=True)


def run_offline_cross_suite_probe(mean_vlm, mean_head, k_end: int, tau_mae: float, tau_norm_mae: float):
    """Evaluate single-module and prefix stages for Pretrained-VLM, Goal, and Mean-VLM against Independent."""
    probe_npz = np.load(OUT / "suite_probe_frames.npz", allow_pickle=False)
    pre_vlm = {}
    with safe_open(SUITES_DIR / "Pretrained-VLM/model.safetensors", framework="pt") as fp:
        for k in fp.keys():
            pre_vlm[k] = fp.get_tensor(k).clone()

    goal_vlm = {}
    with safe_open(SUITES_DIR / "Goal/model.safetensors", framework="pt") as fg:
        for k in fg.keys():
            goal_vlm[k] = fg.get_tensor(k).clone()
    goal_head = strip_module(torch.load(SUITES_DIR / "Goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True))

    bases = {"Pretrained-VLM": pre_vlm, "Goal": goal_vlm, "Mean-VLM": mean_vlm}
    mod_rows = []
    pref_rows = []
    # Keep track of group param counts
    group_params = {g: 0 for g in VLM_GROUPS}
    for k, v in pre_vlm.items():
        group_params[group_of(k)] += v.numel()
    total_vlm_params = sum(group_params.values())

    for sname, suite_id in SUITES:
        cfg = make_cfg(SUITES_DIR / sname, suite_id)
        model, head, projector, processor = ev.initialize_model(cfg)
        model.eval()
        head.eval()
        projector.eval()

        spec_vlm = {}
        with safe_open(SUITES_DIR / sname / "model.safetensors", framework="pt") as fs:
            for k in fs.keys():
                spec_vlm[k] = fs.get_tensor(k).clone()
        spec_head = strip_module(torch.load(SUITES_DIR / sname / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
        head_tot_params = sum(v.numel() for v in spec_head.values())
        head_pfx = head_prefixes(k_end)
        head_early_params = sum(v.numel() for k, v in spec_head.items() if k.startswith(head_pfx))

        # Encode 64 frames once cleanly via ev.get_action path equivalent
        fronts = probe_npz[f"{sname}_front"]
        wrists = probe_npz[f"{sname}_wrist"]
        proprios = probe_npz[f"{sname}_proprio"]
        descs = [str(x) for x in probe_npz[f"{sname}_desc"]]

        def eval_obs_64():
            phys_list, norm_list = [], []
            with torch.inference_mode():
                for i in range(64):
                    obs_dict = {"full_image": fronts[i], "wrist_image": wrists[i], "state": proprios[i]}
                    act_phys = np.asarray(ev.get_action(
                        cfg, model, obs_dict, descs[i],
                        processor=processor, action_head=head, proprio_projector=projector,
                        use_minivlm=cfg.use_minivlm,
                    ), dtype=np.float64)
                    # Also get normalized action cleanly by inverting _unnormalize_actions or calling stats
                    stats = model.norm_stats[cfg.unnorm_key]["action"]
                    q01 = np.array(stats["q01"])
                    q99 = np.array(stats["q99"])
                    mask = stats.get("mask", np.ones_like(q01, dtype=bool))
                    act_norm = np.where(mask, 2.0 * (act_phys - q01) / (q99 - q01 + 1e-8) - 1.0, act_phys)
                    phys_list.append(act_phys)
                    norm_list.append(act_norm)
            return np.stack(phys_list, axis=0), np.stack(norm_list, axis=0)

        # Reference predictions (Independent)
        ref_phys, ref_norm = eval_obs_64()
        sd = model.state_dict()
        dev = next(head.parameters()).device

        # Compute single-module leave-one-shared against Mean-VLM and Pretrained-VLM
        for bname in ("Pretrained-VLM", "Mean-VLM"):
            b_vlm = bases[bname]
            for g in VLM_GROUPS:
                if bname == "Pretrained-VLM" and g == "action_queries":
                    continue
                if g == "other":
                    continue
                keys_g = [k for k in spec_vlm if group_of(k) == g]
                diff2 = sum(float(((spec_vlm[k].float() - b_vlm[k].float()) ** 2).sum()) for k in keys_g)
                base2 = sum(float((b_vlm[k].float() ** 2).sum()) for k in keys_g)
                rel_f = 100.0 * math.sqrt(diff2 / max(base2, 1e-12))

                with torch.no_grad():
                    for k in keys_g:
                        sd[k].copy_(b_vlm[k].to(device=sd[k].device, dtype=sd[k].dtype))
                p_phys, p_norm = eval_obs_64()
                with torch.no_grad():
                    for k in keys_g:
                        sd[k].copy_(spec_vlm[k].to(device=sd[k].device, dtype=sd[k].dtype))

                mae_p = float(np.abs(p_phys[:, :, :6] - ref_phys[:, :, :6]).mean())
                mae_n = float(np.abs(p_norm[:, :, :6] - ref_norm[:, :, :6]).mean())
                flip = float(((p_phys[:, :, 6] > 0.5) != (ref_phys[:, :, 6] > 0.5)).mean())
                mod_rows.append({
                    "suite": sname, "base": bname, "module": g,
                    "rel_f_pct": round(rel_f, 4),
                    "motion_mae_6d": round(mae_p, 6), "norm_mae_6d": round(mae_n, 6),
                    "gripper_flip_rate": round(flip, 6),
                })

        # Cumulative prefix sweep across all 3 bases
        for bname, b_vlm in bases.items():
            for st_name, grp_set, share_head_kstar in PREFIX_STAGES:
                if bname == "Pretrained-VLM" and ("action_queries" in grp_set or share_head_kstar):
                    continue
                v_diff2 = v_base2 = 0.0
                shared_vlm_p = 0
                with torch.no_grad():
                    for k, ts in spec_vlm.items():
                        if group_of(k) in grp_set:
                            tb = b_vlm[k]
                            sd[k].copy_(tb.to(device=sd[k].device, dtype=sd[k].dtype))
                            v_diff2 += float(((ts.float() - tb.float()) ** 2).sum())
                            v_base2 += float((tb.float() ** 2).sum())
                            shared_vlm_p += ts.numel()
                        else:
                            sd[k].copy_(ts.to(device=sd[k].device, dtype=sd[k].dtype))

                if share_head_kstar:
                    h_base = goal_head if bname == "Goal" else mean_head
                    hsd = {k: (h_base[k] if k.startswith(head_pfx) else spec_head[k]) for k in spec_head}
                    shared_head_p = head_early_params
                else:
                    hsd = spec_head
                    shared_head_p = 0
                head.load_state_dict(clean_to_dev(hsd, dev), strict=True)

                p_phys, p_norm = eval_obs_64()
                mae_p = float(np.abs(p_phys[:, :, :6] - ref_phys[:, :, :6]).mean())
                mae_n = float(np.abs(p_norm[:, :, :6] - ref_norm[:, :, :6]).mean())
                flip = float(((p_phys[:, :, 6] > 0.5) != (ref_phys[:, :, 6] > 0.5)).mean())
                rel_f = 100.0 * math.sqrt(v_diff2 / max(v_base2, 1e-12))
                row = {
                    "suite": sname, "base": bname, "stage": st_name,
                    "share_head_kstar": int(share_head_kstar),
                    "shared_params": shared_vlm_p + shared_head_p,
                    "vlm_rel_f_pct": round(rel_f, 4),
                    "motion_mae_6d": round(mae_p, 6),
                    "norm_mae_6d": round(mae_n, 6),
                    "gripper_flip_rate": round(flip, 6),
                    "pass_tau_norm_mae": int(mae_n <= tau_norm_mae),
                    "pass_tau_mae": int(mae_p <= tau_mae),
                }
                pref_rows.append(row)
                print(f"[SuiteOffline][{sname}][{bname}][{st_name}] relF={rel_f:.2f}% mae={mae_p:.4f} norm={mae_n:.4f} pass_norm={row['pass_tau_norm_mae']}", flush=True)

            # Restore native spec weights
            with torch.no_grad():
                for k, ts in spec_vlm.items():
                    sd[k].copy_(ts.to(device=sd[k].device, dtype=sd[k].dtype))
            head.load_state_dict(clean_to_dev(spec_head, dev), strict=True)

        del model, head, projector, processor
        gc.collect()
        torch.cuda.empty_cache()

    with (OUT / "cross_suite_module_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mod_rows[0].keys()))
        w.writeheader()
        w.writerows(mod_rows)
    with (OUT / "cross_suite_prefix_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pref_rows[0].keys()))
        w.writeheader()
        w.writerows(pref_rows)

    # Select common shared base maximizing total shared params across the 4 suites while passing tau_norm_mae!
    sample_head = strip_module(torch.load(SUITES_DIR / "Goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True))
    head_early_p = sum(v.numel() for k, v in sample_head.items() if k.startswith(head_prefixes(k_end)))
    best_plan = None
    for bname in ("Mean-VLM", "Pretrained-VLM", "Goal"):
        suite_sel = {}
        for sname, _ in SUITES:
            cands = [r for r in pref_rows if r["suite"] == sname and r["base"] == bname]
            chosen = None
            for r in cands:
                if r["pass_tau_norm_mae"] == 1:
                    chosen = r["stage"]
                else:
                    break
            suite_sel[sname] = chosen or "0_independent"
        grp_counts = {g: 0 for g in VLM_GROUPS}
        stage_lookup = {name: (gset, hflag) for name, gset, hflag in PREFIX_STAGES}
        head_cnt = 0
        for sname, st in suite_sel.items():
            gset, hflag = stage_lookup.get(st, (set(), False))
            for g in gset:
                grp_counts[g] += 1
            if hflag:
                head_cnt += 1
        saved_params = sum((cnt - 1) * group_params[g] for g, cnt in grp_counts.items() if cnt >= 2)
        if head_cnt >= 2:
            saved_params += (head_cnt - 1) * head_early_p
        if best_plan is None or saved_params > best_plan["saved_params"]:
            best_plan = {"base": bname, "suite_stages": suite_sel, "saved_params": saved_params, "group_counts": grp_counts, "head_shared_count": head_cnt}

    return pref_rows, best_plan, group_params, total_vlm_params


def evaluate_closed_loop(bdict, mean_vlm, mean_head, adaptive_plan, k_end: int):
    """Run 4 arms x 4 suites x 10 tasks x 3 paired init states = 480 rollouts."""
    pre_vlm = {}
    with safe_open(SUITES_DIR / "Pretrained-VLM/model.safetensors", framework="pt") as fp:
        for k in fp.keys():
            pre_vlm[k] = fp.get_tensor(k).clone()
    goal_vlm = {}
    with safe_open(SUITES_DIR / "Goal/model.safetensors", framework="pt") as fg:
        for k in fg.keys():
            goal_vlm[k] = fg.get_tensor(k).clone()
    goal_head = strip_module(torch.load(SUITES_DIR / "Goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True))

    bases = {"Pretrained-VLM": pre_vlm, "Goal": goal_vlm, "Mean-VLM": mean_vlm}
    stage_lookup = {name: (gset, hflag) for name, gset, hflag in PREFIX_STAGES}
    head_pfx = head_prefixes(k_end)

    arms = ("independent", "fixed_deep_mean", "fixed_full_vlm_mean", "adaptive_selective")
    out_csv = OUT / "cross_suite_rollouts.csv"
    vid_dir = OUT / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    results = []
    pairing = {}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=(
            "suite", "arm", "selected_stage", "task_id", "episode_idx",
            "initial_state_sha256", "success", "steps",
        ))
        w.writeheader()

        for sname, suite_id in SUITES:
            suite = bdict[suite_id]()
            cfg = make_cfg(SUITES_DIR / sname, suite_id)
            model, head, projector, processor = ev.initialize_model(cfg)
            model.eval()
            head.eval()
            projector.eval()
            resize_size = ev.get_image_resize_size(cfg)

            spec_vlm = {}
            with safe_open(SUITES_DIR / sname / "model.safetensors", framework="pt") as fs:
                for k in fs.keys():
                    spec_vlm[k] = fs.get_tensor(k).clone()
            spec_head = strip_module(torch.load(SUITES_DIR / sname / "action_head--checkpoint.pt", map_location="cpu", weights_only=True))
            sd = model.state_dict()
            dev = next(head.parameters()).device

            # Preload suite init states and run all 4 arms per task (avoid closing/reopening env needlessly? No, close cleanly per task!)
            ind_cache = {}
            for arm in arms:
                if arm == "independent":
                    grp_set, share_h, b_vlm = set(), False, spec_vlm
                    st_label = "0_independent"
                elif arm == "fixed_deep_mean":
                    grp_set, share_h, b_vlm = set(VLM_GROUPS), True, mean_vlm
                    st_label = f"Mean-VLM+GoalHead0-{k_end}"
                elif arm == "fixed_full_vlm_mean":
                    grp_set, share_h, b_vlm = set(VLM_GROUPS), False, mean_vlm
                    st_label = "Mean-VLM+SpecHead"
                else:
                    st_label = adaptive_plan["suite_stages"][sname]
                    if st_label == "0_independent":
                        # Exact mathematical identity to Independent (0 swapped tensors); reuse cached paired episodes
                        for (tid, ep_i), row in ind_cache.items():
                            r_copy = dict(row, arm=arm, selected_stage="0_independent_fallback")
                            w.writerow(r_copy)
                            results.append(r_copy)
                        f.flush()
                        print(f"[CrossSuite][{sname}][{arm}] exact fallback -> reused Independent ({sum(r['success'] for r in ind_cache.values())}/{len(ind_cache)})", flush=True)
                        continue
                    grp_set, share_h = stage_lookup[st_label]
                    b_vlm = bases[adaptive_plan["base"]]

                with torch.no_grad():
                    for k, ts in spec_vlm.items():
                        src_t = b_vlm[k] if group_of(k) in grp_set else ts
                        sd[k].copy_(src_t.to(device=sd[k].device, dtype=sd[k].dtype))
                h_base = goal_head if (arm == "fixed_deep_mean" or adaptive_plan["base"] == "Goal") else mean_head
                hsd = {k: (h_base[k] if (share_h and k.startswith(head_pfx)) else spec_head[k]) for k in spec_head}
                head.load_state_dict(clean_to_dev(hsd, dev), strict=True)

                wins = 0
                for tid in EVAL_TASK_IDS:
                    task = suite.get_task(tid)
                    init_states = suite.get_task_init_states(tid)
                    env, task_desc = ev.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
                    try:
                        with torch.inference_mode():
                            for ep_i in EVAL_EPISODE_IDS:
                                ist = init_states[ep_i]
                                cap = (tid == 0 and ep_i == 0 and arm in ("fixed_deep_mean", "adaptive_selective", "independent"))
                                ok, steps, shash, _, frames = run_libero_episode(
                                    cfg, env, task_desc, model, resize_size, processor, head, projector,
                                    ist, seed=92000 + tid * 10 + ep_i, collect_frames=0, capture_video=cap,
                                )
                                pkey = (sname, tid, ep_i)
                                if pkey in pairing:
                                    assert pairing[pkey] == shash, f"Pairing mismatch {pkey}"
                                else:
                                    pairing[pkey] = shash
                                row = {
                                    "suite": sname, "arm": arm, "selected_stage": st_label,
                                    "task_id": tid, "episode_idx": ep_i,
                                    "initial_state_sha256": shash, "success": int(ok), "steps": int(steps),
                                }
                                w.writerow(row)
                                f.flush()
                                results.append(row)
                                wins += int(ok)
                                if arm == "independent":
                                    ind_cache[(tid, ep_i)] = row
                                if cap and frames:
                                    imageio.mimsave(vid_dir / f"12b-{sname}-{arm}-t0-ep0-s{int(ok)}.mp4", frames, fps=20)
                    finally:
                        env.close()
                print(f"[CrossSuite][{sname}][{arm} ({st_label})] {wins}/{len(EVAL_TASK_IDS) * len(EVAL_EPISODE_IDS)}", flush=True)

            del model, head, projector, processor
            gc.collect()
            torch.cuda.empty_cache()

    return results


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    exp12a_sum = json.loads((EXP / "exp12a/exp12a_summary.json").read_text())
    k_end = int(exp12a_sum["selected_k_end"])
    tau_mae = float(exp12a_sum["loto_motion_mae_tau"])
    tau_norm_mae = float(exp12a_sum["loto_norm_mae_tau"])
    print(f"Loaded Exp 12-A frozen params: k_end={k_end}, tau_MAE={tau_mae:.6f}, tau_normMAE={tau_norm_mae:.6f}", flush=True)

    bdict = benchmark.get_benchmark_dict()
    print("=== Stage 1: Sanity + 64-Frame Probe Collection ===", flush=True)
    collect_suite_probe_frames(bdict)

    print("=== Stage 2: Mean-VLM & Cross-Suite Offline Probe ===", flush=True)
    mean_vlm, mean_head = build_mean_weights()
    pref_rows, adaptive_plan, group_params, total_vlm_params = run_offline_cross_suite_probe(
        mean_vlm, mean_head, k_end, tau_mae, tau_norm_mae
    )
    print("Auto-selected Adaptive-Selective plan:", json.dumps(adaptive_plan, indent=2), flush=True)

    print("=== Stage 3: Paired Closed-Loop 4-Suite Evaluation (480 rollouts) ===", flush=True)
    results = evaluate_closed_loop(bdict, mean_vlm, mean_head, adaptive_plan, k_end)

    # Compute exact statistical summary + fleet weights
    sample_head = torch.load(SUITES_DIR / "Goal/action_head--checkpoint.pt", map_location="cpu", weights_only=True)
    sample_proj = torch.load(SUITES_DIR / "Goal/proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)
    head_p = sum(v.numel() for v in sample_head.values())
    proj_p = sum(v.numel() for v in sample_proj.values())
    single_p = total_vlm_params + head_p + proj_p
    head_kstar_p = sum(v.numel() for k, v in strip_module(sample_head).items() if k.startswith(head_prefixes(k_end)))

    fleet_gib = {
        "independent": round(4 * single_p * 2 / (1024 ** 3), 4),
        "fixed_deep_mean": round((total_vlm_params + head_kstar_p + 4 * (head_p - head_kstar_p + proj_p)) * 2 / (1024 ** 3), 4),
        "fixed_full_vlm_mean": round((total_vlm_params + 4 * (head_p + proj_p)) * 2 / (1024 ** 3), 4),
        "adaptive_selective": round((4 * single_p - adaptive_plan["saved_params"]) * 2 / (1024 ** 3), 4),
    }

    ind_map = {(r["suite"], int(r["task_id"]), int(r["episode_idx"])): int(r["success"]) for r in results if r["arm"] == "independent"}
    arms_summary = {}
    for arm in ("independent", "fixed_deep_mean", "fixed_full_vlm_mean", "adaptive_selective"):
        arows = [r for r in results if r["arm"] == arm]
        tot_k = sum(int(r["success"]) for r in arows)
        tot_n = len(arows)
        both = only_ind = only_a = neither = 0
        suite_stats = {}
        for sname, _ in SUITES:
            srows = [r for r in arows if r["suite"] == sname]
            sk = sum(int(r["success"]) for r in srows)
            sn = len(srows)
            sb = so_i = so_a = sne = 0
            for r in srows:
                a = ind_map[(r["suite"], int(r["task_id"]), int(r["episode_idx"]))]
                b = int(r["success"])
                if a and b:
                    sb += 1; both += 1
                elif a and not b:
                    so_i += 1; only_ind += 1
                elif not a and b:
                    so_a += 1; only_a += 1
                else:
                    sne += 1; neither += 1
            suite_stats[sname] = {
                "successes": sk, "n": sn, "rate": round(sk / sn, 4),
                "wilson_95": wilson_ci(sk, sn),
                "mcnemar_p_vs_ind": round(exact_mcnemar_p(so_i, so_a), 4),
                "selected_stage": srows[0]["selected_stage"],
            }
        arms_summary[arm] = {
            "successes": tot_k, "n": tot_n, "rate": round(tot_k / tot_n, 4),
            "wilson_95": wilson_ci(tot_k, tot_n),
            "fleet_4_bf16_gib": fleet_gib[arm],
            "paired_vs_ind": {"both": both, "only_ind": only_ind, "only_arm": only_a, "neither": neither, "mcnemar_p": round(exact_mcnemar_p(only_ind, only_a), 4)},
            "suites": suite_stats,
        }

    out_sum = {
        "k_end": k_end, "tau_mae": tau_mae, "tau_norm_mae": tau_norm_mae,
        "adaptive_plan": adaptive_plan,
        "arms": arms_summary,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (OUT / "cross_suite_summary.json").write_text(json.dumps(out_sum, indent=2) + "\n")
    print("Exp 12-B Complete:", json.dumps(out_sum, indent=2), flush=True)


if __name__ == "__main__":
    main()
