"""P0: Zero-training 2x2 module swap diagnostic on T1-T4."""
import csv
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from safetensors import safe_open
import torch

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = ROOT / "selective-sharing-20261206"
DEMOS_ROOT = ROOT / "shared-experts-20261204/demos"
FROZEN_ROOT = ROOT / "shared-experts-20261204/frozen/selected"

sys.path.insert(0, str(ROOT))
from experiments.robot.libero import run_libero_eval as ev
from experiments.robot.openvla_utils import get_vla_action
from qualify_experts import public_policy, run as run_episode
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task

TASK_KEYS = ("T1", "T2", "T3", "T4")
SEEDS = tuple(range(81000, 81010))
VARIANTS = (
    ("spec_vlm__spec_aq__spec_head", "spec", "spec", "spec"),
    ("spec_vlm__goal_aq__spec_head", "spec", "goal", "spec"),
    ("goal_vlm__spec_aq__spec_head", "goal", "spec", "spec"),
    ("goal_vlm__goal_aq__spec_head", "goal", "goal", "spec"),
    ("goal_vlm__goal_aq__exp10_frozen_head", "goal", "goal", "exp10"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config_audit():
    goal_dir = EXP / "inputs/goal"
    goal_cfg = json.loads((goal_dir / "config.json").read_text())
    audit = {"goal": {"norm_stats_keys": sorted(goal_cfg.get("norm_stats", {}).keys())}, "tasks": {}}
    with safe_open(goal_dir / "model.safetensors", framework="pt") as fg:
        g_keys = set(fg.keys())
        g_aq_shape = list(fg.get_tensor("action_queries.weight").shape)
    audit["goal"]["num_tensors"] = len(g_keys)
    audit["goal"]["aq_shape"] = g_aq_shape

    for key in TASK_KEYS:
        sdir = EXP / "inputs" / key
        scfg = json.loads((sdir / "config.json").read_text())
        sstats = json.loads((sdir / "dataset_statistics.json").read_text())
        with safe_open(sdir / "model.safetensors", framework="pt") as fs:
            s_keys = set(fs.keys())
            s_aq_shape = list(fs.get_tensor("action_queries.weight").shape)
        spec_head = torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
        exp10_head = torch.load(FROZEN_ROOT / key / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
        spec_proj = torch.load(sdir / "proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)
        assert s_keys == g_keys, f"{key} tensor keys mismatch with goal"
        assert s_aq_shape == g_aq_shape, f"{key} AQ shape mismatch"
        assert set(spec_head.keys()) == set(exp10_head.keys()), f"{key} head keys mismatch"
        audit["tasks"][key] = {
            "num_tensors": len(s_keys),
            "aq_shape": s_aq_shape,
            "stats_keys": sorted(sstats.keys()),
            "action_stats_match_goal_schema": set(sstats[key]["action"].keys()) >= {"q01", "q99", "mask"},
            "head_tensors": len(spec_head),
            "projector_tensors": len(spec_proj),
            "hidden_size": scfg.get("text_config", {}).get("hidden_size"),
        }
    (EXP / "p0/config_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def sample_offline_frames(key: str, task_idx: int, per_layout: int = 32):
    rng = np.random.default_rng(11000 + task_idx)
    frames = []
    for layout in LAYOUTS:
        paths = sorted((DEMOS_ROOT / layout / key).glob("teacher-*.h5"))
        picks = rng.choice(len(paths), size=per_layout, replace=True)
        # Deterministic unique (episode, frame) samples
        chosen = []
        for idx in picks:
            with h5py.File(paths[int(idx)], "r") as ep:
                n = ep["action"].shape[0]
                t = int(rng.integers(0, n))
                chosen.append((
                    paths[int(idx)].name,
                    t,
                    ep["front"][t].copy(),
                    ep["wrist"][t].copy(),
                    ep["proprio"][t].copy(),
                    ep["action"][t].copy(),
                ))
        frames.extend([(layout, *c) for c in chosen])
    return frames


def load_diff_tensors(goal_st: Path, spec_st: Path):
    goal_vlm, spec_vlm = {}, {}
    goal_aq = spec_aq = None
    with safe_open(goal_st, framework="pt") as fg, safe_open(spec_st, framework="pt") as fs:
        for k in fg.keys():
            tg = fg.get_tensor(k)
            ts = fs.get_tensor(k)
            if not torch.equal(tg, ts):
                if k == "action_queries.weight":
                    goal_aq = tg.clone()
                    spec_aq = ts.clone()
                else:
                    goal_vlm[k] = tg.clone()
                    spec_vlm[k] = ts.clone()
    return goal_vlm, spec_vlm, goal_aq, spec_aq


def apply_variant(model, head, vlm_src, aq_src, head_src, goal_vlm, spec_vlm, goal_aq, spec_aq, spec_head_sd, exp10_head_sd):
    sd = model.state_dict()
    src_vlm = spec_vlm if vlm_src == "spec" else goal_vlm
    src_aq = spec_aq if aq_src == "spec" else goal_aq
    with torch.no_grad():
        for k, tensor in src_vlm.items():
            sd[k].copy_(tensor.to(device=sd[k].device, dtype=sd[k].dtype))
        sd["action_queries.weight"].copy_(src_aq.to(device=sd["action_queries.weight"].device, dtype=sd["action_queries.weight"].dtype))
    target_head = spec_head_sd if head_src == "spec" else exp10_head_sd
    head.load_state_dict({k: v.to(device=next(head.parameters()).device, dtype=torch.bfloat16) for k, v in target_head.items()}, strict=True)


def run_offline_probe(key, task_idx, cfg, model, head, projector, processor, language,
                      goal_vlm, spec_vlm, goal_aq, spec_aq, spec_head_sd, exp10_head_sd, writer):
    samples = sample_offline_frames(key, task_idx, per_layout=32)
    ref_actions = []
    ref_hiddens = []
    summary_rows = {}

    for vname, vlm_src, aq_src, head_src in VARIANTS:
        apply_variant(model, head, vlm_src, aq_src, head_src,
                      goal_vlm, spec_vlm, goal_aq, spec_aq, spec_head_sd, exp10_head_sd)
        model.eval()
        head.eval()
        projector.eval()
        maes, maxs, flips, cos_sims = [], [], [], []
        with torch.inference_mode():
            for i, (layout, ep_name, t_idx, front, wrist, proprio, _) in enumerate(samples):
                obs = {"full_image": front, "wrist_image": wrist, "state": proprio.copy()}
                # Build inputs identically to get_vla_action so we can capture hidden states
                prompt = f"In: What action should the robot take to {language.lower()}?\nOut:"
                from PIL import Image
                from experiments.robot.openvla_utils import center_crop_image, normalize_proprio
                primary = Image.fromarray(obs["full_image"]).convert("RGB")
                wrist_im = Image.fromarray(obs["wrist_image"]).convert("RGB")
                if cfg.center_crop:
                    primary = center_crop_image(primary)
                    wrist_im = center_crop_image(wrist_im)
                inputs = processor(prompt, primary).to("cuda:0", dtype=torch.bfloat16)
                w_inputs = processor(prompt, wrist_im).to("cuda:0", dtype=torch.bfloat16)
                inputs["pixel_values"] = torch.cat([inputs["pixel_values"], w_inputs["pixel_values"]], dim=1)
                norm_prop = normalize_proprio(obs["state"], model.norm_stats[cfg.unnorm_key]["proprio"])
                actions, h_states = model.predict_action(
                    **inputs,
                    unnorm_key=cfg.unnorm_key,
                    do_sample=False,
                    proprio=norm_prop,
                    proprio_projector=projector,
                    action_head=head,
                )
                h_vec = h_states.reshape(-1).float().cpu()
                if vname == VARIANTS[0][0]:
                    ref_actions.append(actions.copy())
                    ref_hiddens.append(h_vec)
                    mae6 = max6 = flip = 0.0
                    cos = 1.0
                else:
                    ra = ref_actions[i]
                    diff6 = np.abs(actions[:, :6] - ra[:, :6])
                    mae6 = float(diff6.mean())
                    max6 = float(diff6.max())
                    flip = float(((actions[:, 6] > 0.5) != (ra[:, 6] > 0.5)).mean())
                    rh = ref_hiddens[i]
                    cos = float(torch.nn.functional.cosine_similarity(h_vec.unsqueeze(0), rh.unsqueeze(0)).item())
                maes.append(mae6)
                maxs.append(max6)
                flips.append(flip)
                cos_sims.append(cos)
                writer.writerow({
                    "task": key, "variant": vname, "layout": layout,
                    "episode": ep_name, "frame": t_idx,
                    "motion_mae_6d": f"{mae6:.6f}", "motion_max_6d": f"{max6:.6f}",
                    "gripper_flip_rate": f"{flip:.4f}", "aq_hidden_cosine": f"{cos:.6f}",
                })
        summary_rows[vname] = {
            "motion_mae_6d": float(np.mean(maes)),
            "motion_max_6d_mean": float(np.mean(maxs)),
            "gripper_flip_rate": float(np.mean(flips)),
            "aq_hidden_cosine": float(np.mean(cos_sims)),
        }
    return summary_rows


def main():
    started = time.monotonic()
    print("Starting P0 config audit...", flush=True)
    audit = config_audit()
    goal_st = EXP / "inputs/goal/model.safetensors"

    offline_path = EXP / "p0/offline_probe.csv"
    rollout_path = EXP / "p0/closed_loop_rollouts.csv"
    video_dir = EXP / "p0/videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    summary = {"seeds": list(SEEDS), "variants": [v[0] for v in VARIANTS], "tasks": {}}
    pairing_hashes = {}

    with offline_path.open("w", newline="", encoding="utf-8") as off_f, \
         rollout_path.open("w", newline="", encoding="utf-8") as rol_f:
        off_writer = csv.DictWriter(off_f, fieldnames=(
            "task", "variant", "layout", "episode", "frame",
            "motion_mae_6d", "motion_max_6d", "gripper_flip_rate", "aq_hidden_cosine",
        ))
        off_writer.writeheader()
        rol_writer = csv.DictWriter(rol_f, fieldnames=(
            "task", "variant", "vlm_src", "aq_src", "head_src",
            "layout", "offset_cm", "reset_seed", "initial_state_sha256", "success", "steps",
        ))
        rol_writer.writeheader()

        for task_idx, key in enumerate(TASK_KEYS):
            t_start = time.monotonic()
            task_num = task_idx + 1
            task, _ = get_task(task_idx)
            sdir = EXP / "inputs" / key
            cfg, model, head, projector, processor = public_policy(sdir, key, horizon=8, center_crop=True)
            goal_vlm, spec_vlm, goal_aq, spec_aq = load_diff_tensors(goal_st, sdir / "model.safetensors")
            spec_head_sd = torch.load(sdir / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
            exp10_head_sd = torch.load(FROZEN_ROOT / key / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
            print(f"[{key}] Diff tensors vs Goal: vlm_noAQ={len(goal_vlm)}, aq=1", flush=True)

            off_sum = run_offline_probe(
                key, task_idx, cfg, model, head, projector, processor, task.language,
                goal_vlm, spec_vlm, goal_aq, spec_aq, spec_head_sd, exp10_head_sd, off_writer,
            )
            off_f.flush()
            print(f"[{key}] Offline probe done: {json.dumps(off_sum)}", flush=True)

            closed_sum = {v[0]: {"moving_table": 0, "fixed_table": 0, "total": 0} for v in VARIANTS}
            for layout in LAYOUTS:
                env = Station(task, layout, Y_CM[task_idx], 224)
                try:
                    for vname, vlm_src, aq_src, head_src in VARIANTS:
                        apply_variant(model, head, vlm_src, aq_src, head_src,
                                      goal_vlm, spec_vlm, goal_aq, spec_aq, spec_head_sd, exp10_head_sd)
                        model.eval()
                        head.eval()
                        projector.eval()
                        with torch.inference_mode():
                            for seed in SEEDS:
                                ev.set_seed_everywhere(seed)
                                init_hashes = []
                                capture = (seed == SEEDS[0] and key in ("T1", "T4") and vname in (
                                    "spec_vlm__spec_aq__spec_head",
                                    "goal_vlm__spec_aq__spec_head",
                                    "goal_vlm__goal_aq__spec_head",
                                    "goal_vlm__goal_aq__exp10_frozen_head",
                                ))
                                ok, steps, frames = run_episode(
                                    env, task_idx, task, None, seed,
                                    (cfg, model, head, projector, processor),
                                    "specialist", video=capture, record_initial=init_hashes,
                                )
                                shash = init_hashes[0]
                                pkey = (key, layout, seed)
                                if pkey in pairing_hashes:
                                    assert pairing_hashes[pkey] == shash, f"Hash mismatch at {pkey} {vname}"
                                else:
                                    pairing_hashes[pkey] = shash
                                rol_writer.writerow({
                                    "task": key, "variant": vname, "vlm_src": vlm_src, "aq_src": aq_src,
                                    "head_src": head_src, "layout": layout, "offset_cm": Y_CM[task_idx],
                                    "reset_seed": seed, "initial_state_sha256": shash,
                                    "success": int(ok), "steps": int(steps),
                                })
                                rol_f.flush()
                                closed_sum[vname][layout] += int(ok)
                                closed_sum[vname]["total"] += int(ok)
                                if capture and frames:
                                    imageio.mimsave(
                                        video_dir / f"{key}-{layout}-{vname}-seed{seed}-s{int(ok)}.mp4",
                                        frames, fps=20,
                                    )
                        print(f"[{key}][{layout}][{vname}] {closed_sum[vname][layout]}/{len(SEEDS)}", flush=True)
                finally:
                    env.close()

            summary["tasks"][key] = {
                "diff_vlm_noaq_tensors": len(goal_vlm),
                "offline": off_sum,
                "closed_loop": closed_sum,
                "elapsed_sec": round(time.monotonic() - t_start, 1),
            }
            del model, head, projector, processor, goal_vlm, spec_vlm, goal_aq, spec_aq
            gc.collect()
            torch.cuda.empty_cache()

    summary["total_elapsed_sec"] = round(time.monotonic() - started, 1)
    summary["paired_keys_verified"] = len(pairing_hashes)
    (EXP / "p0/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("P0 COMPLETE in", summary["total_elapsed_sec"], "sec", flush=True)


if __name__ == "__main__":
    main()
