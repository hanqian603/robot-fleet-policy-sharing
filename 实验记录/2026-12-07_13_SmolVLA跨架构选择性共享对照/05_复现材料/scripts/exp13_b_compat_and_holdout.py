import csv, hashlib, json, math, os, time
from collections import OrderedDict
import numpy as np
from PIL import Image
import torch
from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import policy_output_to_transition, transition_to_policy_action
from lerobot.utils.constants import ACTION

ROOT = "/data/user2/smolvla-fresh-20261104"
OUT = f"{ROOT}/outputs/exp13-smolvla-control-20261207"
BASE_MODEL = f"{ROOT}/outputs/smolvla-libero-20261130-160604/checkpoint/a24f1f380461b665158d52acd140152c79e8b36d"

TASKS = [
    ("T1", "libero_goal", 0),
    ("T2", "libero_goal", 5),
    ("T3", "libero_goal", 8),
    ("T4", "libero_goal", 9),
]

GROUP_ORDER = [
    "vision_embed", "vision_layers_0_5", "vision_layers_6_11", "vision_norm",
    "connector",
    "text_embed", "text_layers_0_5", "text_layers_6_10", "text_layers_11_15", "text_norm",
    "state_proj", "action_in_proj", "action_time_mlp",
] + [f"lm_expert_layer_{i}" for i in range(16)] + [
    "lm_expert_norm", "action_out_proj"
]

def classify_key(k):
    if k.startswith("model.vlm_with_expert.vlm.model.vision_model.embeddings."):
        return "vision_embed"
    if k.startswith("model.vlm_with_expert.vlm.model.vision_model.encoder.layers."):
        idx = int(k.split("encoder.layers.")[1].split(".")[0])
        return "vision_layers_0_5" if idx < 6 else "vision_layers_6_11"
    if k.startswith("model.vlm_with_expert.vlm.model.vision_model.post_layernorm."):
        return "vision_norm"
    if k.startswith("model.vlm_with_expert.vlm.model.connector."):
        return "connector"
    if k.startswith("model.vlm_with_expert.vlm.model.text_model.embed_tokens.") or k == "model.vlm_with_expert.vlm.lm_head.weight":
        return "text_embed"
    if k.startswith("model.vlm_with_expert.vlm.model.text_model.layers."):
        idx = int(k.split("text_model.layers.")[1].split(".")[0])
        if idx <= 5: return "text_layers_0_5"
        if idx <= 10: return "text_layers_6_10"
        return "text_layers_11_15"
    if k.startswith("model.vlm_with_expert.vlm.model.text_model.norm."):
        return "text_norm"
    if k.startswith("model.vlm_with_expert.lm_expert.layers."):
        idx = int(k.split("lm_expert.layers.")[1].split(".")[0])
        return f"lm_expert_layer_{idx}"
    if k.startswith("model.vlm_with_expert.lm_expert.norm."):
        return "lm_expert_norm"
    if k.startswith("model.state_proj."):
        return "state_proj"
    if k.startswith("model.action_in_proj."):
        return "action_in_proj"
    if k.startswith("model.action_time_mlp_"):
        return "action_time_mlp"
    if k.startswith("model.action_out_proj."):
        return "action_out_proj"
    raise ValueError(f"Unmapped key: {k}")

def is_vlm_group(g):
    return g.startswith("vision_") or g == "connector" or g.startswith("text_")

def cut_shared_groups(cut_name):
    vlm_groups = {g for g in GROUP_ORDER if is_vlm_group(g)}
    if cut_name == "independent":
        return set()
    if cut_name == "vlm_only":
        return set(vlm_groups)
    if cut_name.startswith("vlm_exp_0_"):
        m = int(cut_name.split("vlm_exp_0_")[1])
        return set(vlm_groups) | {f"lm_expert_layer_{i}" for i in range(m + 1)}
    if cut_name == "vlm_exp_all_no_out":
        return (set(GROUP_ORDER) - {"action_out_proj"})
    if cut_name == "full_mean":
        return set(GROUP_ORDER)
    raise ValueError(cut_name)

SWEEP_CUTS = [
    "independent",
    "vlm_only",
    "vlm_exp_0_3",
    "vlm_exp_0_7",
    "vlm_exp_0_11",
    "vlm_exp_0_13",
    "vlm_exp_0_14",
    "vlm_exp_0_15",
    "vlm_exp_all_no_out",
    "full_mean",
]

DEV_CUTS = [
    "independent",
    "vlm_only",
    "vlm_exp_0_3",
    "vlm_exp_0_7",
    "vlm_exp_0_11",
    "vlm_exp_0_13",
    "vlm_exp_0_15",
    "vlm_exp_all_no_out",
    "full_mean",
]

def extract_success(info):
    if "final_info" in info:
        fi = info["final_info"]
        if isinstance(fi, dict) and "is_success" in fi:
            val = fi["is_success"]
            return bool(val[0] if hasattr(val, "__len__") else val)
        if isinstance(fi, (list, tuple)) and len(fi) > 0 and isinstance(fi[0], dict):
            return bool(fi[0].get("is_success", False))
    if "is_success" in info:
        val = info["is_success"]
        return bool(val[0] if hasattr(val, "__len__") else val)
    return False

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]

def mcnemar_exact_p(only_a, only_b):
    b_val = only_a + only_b
    if b_val == 0:
        return 1.0
    m = min(only_a, only_b)
    # exact two-sided binomial p with p=0.5
    p_one = sum(math.comb(b_val, i) for i in range(m + 1)) * (0.5 ** b_val)
    return float(min(1.0, 2.0 * p_one))

def pearson_r(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])

def spearman_rho(x, y):
    def rankdata(a):
        order = np.argsort(a)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        return ranks
    return pearson_r(rankdata(x), rankdata(y))

def prepare_calib_batches(pre, cfg_chunk_size, n_frames=16):
    calib = {}
    for label, _, _ in TASKS:
        d = np.load(f"{OUT}/demos/calib_{label}.npz")
        n = len(d["state"])
        idxs = np.linspace(0, n - 1, n_frames, dtype=int)
        task_desc = str(d["task_description"])
        frames = []
        for fi, idx in enumerate(idxs):
            b = {
                "observation.images.image": torch.from_numpy(d["image1"][idx:idx+1]).permute(0, 3, 1, 2).float() / 255.0,
                "observation.images.image2": torch.from_numpy(d["image2"][idx:idx+1]).permute(0, 3, 1, 2).float() / 255.0,
                "observation.state": torch.from_numpy(d["state"][idx:idx+1]).float(),
                "task": [task_desc],
            }
            bp = pre(b)
            gen = torch.Generator(device="cuda").manual_seed(12345 + fi)
            noise = torch.randn((1, cfg_chunk_size, 32), generator=gen, device="cuda", dtype=torch.float32)
            frames.append((bp, noise))
        calib[label] = frames
    return calib

@torch.no_grad()
def eval_openloop_task(policy, post, frames, ref_chunks=None):
    preds = []
    maes_6d = []
    maes_7d = []
    grip_flips = []
    for fi, (bp, noise) in enumerate(frames):
        policy.reset()
        inp = {k: (v.clone() if isinstance(v, torch.Tensor) else (list(v) if isinstance(v, list) else v)) for k, v in bp.items()}
        chunk = policy.predict_action_chunk(inp, noise=noise)
        # Unnormalize each step in the chunk cleanly via postprocessor
        c7 = chunk[0, :, :7]  # (50, 7)
        c7_un = post(c7).cpu().numpy()
        preds.append(c7_un)
        if ref_chunks is not None:
            ref = ref_chunks[fi]
            diff = np.abs(c7_un - ref)
            maes_6d.append(float(diff[:, :6].mean()))
            maes_7d.append(float(diff.mean()))
            flips = ((c7_un[:, 6] > 0.0) != (ref[:, 6] > 0.0)).mean()
            grip_flips.append(float(flips))
    if ref_chunks is None:
        return preds
    return float(np.mean(maes_6d)), float(np.mean(maes_7d)), float(np.mean(grip_flips))

def apply_cut_to_policy(policy, sp_sd, mean_sd, shared_groups):
    target = {}
    for k in sp_sd:
        g = classify_key(k)
        target[k] = mean_sd[k] if g in shared_groups else sp_sd[k]
    policy.load_state_dict(target, strict=True)

def run_rollout_episode(env, policy, env_pre, env_post, pre, post, desc, init_id, seed, noise_seed, capture_frames=False):
    policy.reset()
    pre.reset()
    post.reset()
    sub = env.envs[0].unwrapped
    sub.init_state_id = init_id % len(sub._init_states)
    obs, _ = env.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    init_sha = hashlib.sha256(sub._env.sim.get_state().flatten().tobytes()).hexdigest()
    max_steps = env.call("_max_episode_steps")[0]
    done = False
    ok = False
    step = 0
    gen = torch.Generator(device="cuda").manual_seed(noise_seed)
    frames_buf = [] if capture_frames else None
    while not done and step < max_steps:
        obs_t = preprocess_observation(obs)
        obs_t["task"] = [desc]
        obs_env = env_pre(obs_t)
        if capture_frames:
            img = (obs_env["observation.images.image"][0].clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            frames_buf.append(img)
        obs_in = pre(obs_env)
        with torch.inference_mode():
            if len(policy._queues[ACTION]) == 0:
                shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
                noise = torch.randn(shape, generator=gen, device="cuda", dtype=torch.float32)
            else:
                noise = None
            act = transition_to_policy_action(
                policy_output_to_transition(policy.select_action(obs_in, noise=noise))
            )
        act = post(act)
        act = env_post({ACTION: act})[ACTION]
        obs, rew, term, trunc, info = env.step(act.to("cpu").numpy())
        if extract_success(info):
            ok = True
        done = bool(term[0] or trunc[0])
        step += 1
    return ok, step, init_sha, frames_buf

def main():
    t0 = time.time()
    ref_dir = f"{OUT}/specialists/T1"
    policy = SmolVLAPolicy.from_pretrained(ref_dir).to("cuda")
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ref_dir)

    # Deduplicate tied weights using named_parameters() names
    unique_param_names = [n for n, _ in policy.named_parameters()]
    sp_sds = {}
    for label, _, _ in TASKS:
        p_tmp = SmolVLAPolicy.from_pretrained(f"{OUT}/specialists/{label}")
        sp_sds[label] = {k: v.detach().cpu().clone() for k, v in p_tmp.state_dict().items()}
        del p_tmp

    # Build Mean-All
    mean_sd = {}
    for k in sp_sds["T1"]:
        stack = torch.stack([sp_sds[lbl][k].float() for lbl, _, _ in TASKS], dim=0)
        mean_sd[k] = stack.mean(dim=0).to(sp_sds["T1"][k].dtype)

    # Compute exact group sizes and per-group rel_F
    group_unique_params = {g: 0 for g in GROUP_ORDER}
    for n in unique_param_names:
        group_unique_params[classify_key(n)] += sp_sds["T1"][n].numel()
    total_unique_params = sum(group_unique_params.values())

    group_rel_f = {}
    for g in GROUP_ORDER:
        keys_g = [n for n in unique_param_names if classify_key(n) == g]
        den = sum(float(mean_sd[k].float().pow(2).sum().item()) for k in keys_g)
        task_rf = []
        for label, _, _ in TASKS:
            num = sum(float((sp_sds[label][k].float() - mean_sd[k].float()).pow(2).sum().item()) for k in keys_g)
            task_rf.append(math.sqrt(num / max(1e-12, den)))
        group_rel_f[g] = float(np.mean(task_rf))

    # Open-loop reference outputs
    calib = prepare_calib_batches(pre, policy.config.chunk_size, n_frames=16)
    ref_chunks = {}
    for label, _, _ in TASKS:
        policy.load_state_dict(sp_sds[label], strict=True)
        ref_chunks[label] = eval_openloop_task(policy, post, calib[label])

    # Phase 2.1: Single-module sensitivity audit
    module_rows = []
    for g in GROUP_ORDER:
        maes6, maes7, flips = [], [], []
        for label, _, _ in TASKS:
            apply_cut_to_policy(policy, sp_sds[label], mean_sd, {g})
            m6, m7, fl = eval_openloop_task(policy, post, calib[label], ref_chunks[label])
            maes6.append(m6); maes7.append(m7); flips.append(fl)
        row = {
            "group": g,
            "is_vlm": int(is_vlm_group(g)),
            "params_M": round(group_unique_params[g] / 1e6, 4),
            "mib_bf16": round(group_unique_params[g] * 2 / (1024 ** 2), 4),
            "mean_rel_F": round(group_rel_f[g], 6),
            "mae_6d": round(float(np.mean(maes6)), 6),
            "mae_7d": round(float(np.mean(maes7)), 6),
            "grip_flip_rate": round(float(np.mean(flips)), 6),
        }
        module_rows.append(row)
        print(f"[AUDIT] {g:20s} rel_F={row['mean_rel_F']:.5f} mae_6d={row['mae_6d']:.5f} flip={row['grip_flip_rate']:.4f}", flush=True)

    with open(f"{OUT}/results/exp13_b_module_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(module_rows[0].keys()))
        w.writeheader()
        w.writerows(module_rows)

    all_rf = [r["mean_rel_F"] for r in module_rows]
    all_mae = [r["mae_6d"] for r in module_rows]
    exp_rows = [r for r in module_rows if not r["is_vlm"]]
    corr_out = {
        "total_unique_params_M": round(total_unique_params / 1e6, 4),
        "all_modules": {
            "n": len(module_rows),
            "pearson_r_relF_vs_mae6d": round(pearson_r(all_rf, all_mae), 4),
            "spearman_rho_relF_vs_mae6d": round(spearman_rho(all_rf, all_mae), 4),
        },
        "expert_modules_only": {
            "n": len(exp_rows),
            "pearson_r_relF_vs_mae6d": round(pearson_r([r["mean_rel_F"] for r in exp_rows], [r["mae_6d"] for r in exp_rows]), 4),
            "spearman_rho_relF_vs_mae6d": round(spearman_rho([r["mean_rel_F"] for r in exp_rows], [r["mae_6d"] for r in exp_rows]), 4),
        },
    }
    with open(f"{OUT}/results/exp13_b_corr.json", "w") as f:
        json.dump(corr_out, f, indent=2)
    print("CORR:", json.dumps(corr_out, indent=2), flush=True)

    # Phase 2.2A: Open-loop progressive cumulative sweep
    sweep_ol_rows = []
    cut_meta = {}
    for cut in SWEEP_CUTS:
        sg = cut_shared_groups(cut)
        shared_p = sum(group_unique_params[g] for g in sg)
        priv_p = total_unique_params - shared_p
        fleet4_p = shared_p + 4 * priv_p
        per_task_mae6 = {}
        per_task_flip = {}
        for label, _, _ in TASKS:
            apply_cut_to_policy(policy, sp_sds[label], mean_sd, sg)
            m6, m7, fl = eval_openloop_task(policy, post, calib[label], ref_chunks[label])
            per_task_mae6[label] = m6
            per_task_flip[label] = fl
            sweep_ol_rows.append({
                "cut": cut,
                "task_label": label,
                "shared_params_M": round(shared_p / 1e6, 4),
                "private_params_M": round(priv_p / 1e6, 4),
                "private_mib_bf16": round(priv_p * 2 / (1024 ** 2), 4),
                "fleet4_gib_bf16": round(fleet4_p * 2 / (1024 ** 3), 4),
                "sharing_ratio": round(1.0 - fleet4_p / (4 * total_unique_params), 4),
                "mae_6d": round(m6, 6),
                "mae_7d": round(m7, 6),
                "grip_flip_rate": round(fl, 6),
            })
        cut_meta[cut] = {
            "shared_params_M": round(shared_p / 1e6, 4),
            "private_mib_bf16": round(priv_p * 2 / (1024 ** 2), 4),
            "fleet4_gib_bf16": round(fleet4_p * 2 / (1024 ** 3), 4),
            "sharing_ratio": round(1.0 - fleet4_p / (4 * total_unique_params), 4),
            "mean_mae_6d": round(float(np.mean(list(per_task_mae6.values()))), 6),
            "mean_grip_flip": round(float(np.mean(list(per_task_flip.values()))), 6),
            "per_task_mae_6d": {k: round(v, 6) for k, v in per_task_mae6.items()},
        }
        print(f"[SWEEP-OL] {cut:18s} priv={cut_meta[cut]['private_mib_bf16']:7.2f} MiB fleet4={cut_meta[cut]['fleet4_gib_bf16']:.3f} GiB mae6={cut_meta[cut]['mean_mae_6d']:.5f}", flush=True)

    with open(f"{OUT}/results/exp13_b_sweep_openloop.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_ol_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_ol_rows)

    # Create persistent LIBERO envs for Phase 2.2B (dev) & Phase 2.3 (holdout)
    envs = {}
    env_procs = {}
    descs = {}
    for label, suite, tid in TASKS:
        cfg = LiberoEnvConfig(task=suite, task_ids=[tid], fps=20, control_mode="relative", init_states=True, hard_reset=True, max_parallel_tasks=1)
        envs[label] = make_env(cfg, n_envs=1, use_async_envs=False)[suite][tid]
        env_procs[label] = make_env_pre_post_processors(cfg, policy.config)
        descs[label] = list(envs[label].call("task_description"))[0]

    # Phase 2.2B: Closed-loop dev sweep (init_id 20..29)
    dev_rows = []
    dev_cut_acc = {}
    for cut in DEV_CUTS:
        sg = cut_shared_groups(cut)
        cut_ok = 0
        task_ok_map = {}
        for label, suite, tid in TASKS:
            apply_cut_to_policy(policy, sp_sds[label], mean_sd, sg)
            ep_pre, ep_post = env_procs[label]
            t_ok = 0
            for k in range(10):
                iid = 20 + k
                ok, st, sha, _ = run_rollout_episode(envs[label], policy, ep_pre, ep_post, pre, post, descs[label], iid, 81000 + k, 90000 + k)
                t_ok += int(ok)
                cut_ok += int(ok)
                dev_rows.append({
                    "cut": cut, "task_label": label, "task_id": tid, "init_id": iid,
                    "seed": 81000 + k, "init_sha256": sha, "success": int(ok), "steps": st,
                })
            task_ok_map[label] = t_ok
        dev_cut_acc[cut] = {"successes": cut_ok, "n": 40, "rate": cut_ok / 40.0, "tasks": task_ok_map}
        print(f"[SWEEP-DEV] {cut:18s}: {cut_ok}/40 ({cut_ok/40.0*100:.1f}%) tasks={task_ok_map}", flush=True)

    with open(f"{OUT}/results/exp13_b_sweep_dev.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dev_rows[0].keys()))
        w.writeheader()
        w.writerows(dev_rows)

    # 4-fold LOTO calibration matching Exp 12-A logic:
    # For each held-out task T_h, use the other 3 tasks' dev success drop vs independent (<= 5 pp tolerance / 0 net loss)
    # to select tau_MAE (largest MAE threshold on safe cuts), then evaluate predicted deepest safe cut on T_h.
    ind_dev_rate = dev_cut_acc["independent"]["rate"]
    loto_folds = []
    safe_cuts_non_ind = [c for c in DEV_CUTS if c != "independent"]
    for held_lbl, _, _ in TASKS:
        train_lbls = [l for l, _, _ in TASKS if l != held_lbl]
        # On train tasks, find cuts whose combined success >= independent - 1 episode (out of 30)
        train_ind_ok = sum(dev_cut_acc["independent"]["tasks"][l] for l in train_lbls)
        safe_on_train = []
        unsafe_maes = []
        for c in safe_cuts_non_ind:
            c_ok = sum(dev_cut_acc[c]["tasks"][l] for l in train_lbls)
            mean_train_mae = float(np.mean([cut_meta[c]["per_task_mae_6d"][l] for l in train_lbls]))
            if c_ok >= train_ind_ok - 1:
                safe_on_train.append((c, mean_train_mae, c_ok))
            else:
                unsafe_maes.append(mean_train_mae)
        max_safe_mae = max([x[1] for x in safe_on_train], default=0.0)
        min_unsafe_mae = min(unsafe_maes) if unsafe_maes else max_safe_mae * 1.5
        tau = 0.5 * (max_safe_mae + min_unsafe_mae) if unsafe_maes else max_safe_mae * 1.1
        # Select deepest cut whose held_lbl open-loop MAE <= tau (or deepest safe cut overall)
        eligible = [c for c in safe_cuts_non_ind if cut_meta[c]["per_task_mae_6d"][held_lbl] <= tau]
        pred_cut = eligible[-1] if eligible else "vlm_only"
        loto_folds.append({
            "held_out_task": held_lbl,
            "tau_mae": round(tau, 6),
            "safe_cuts_on_train": [x[0] for x in safe_on_train],
            "predicted_cut_for_held": pred_cut,
            "held_pred_dev_ok": dev_cut_acc[pred_cut]["tasks"][held_lbl],
            "held_ind_dev_ok": dev_cut_acc["independent"]["tasks"][held_lbl],
        })

    # Choose selective_best = deepest cut in DEV_CUTS achieving >= independent dev successes (or within 1 episode = 2.5 pp)
    eligible_sel = [c for c in DEV_CUTS if c != "independent" and dev_cut_acc[c]["successes"] >= dev_cut_acc["independent"]["successes"] - 1]
    selective_best = eligible_sel[-1] if eligible_sel else "vlm_only"

    loto_summary = {
        "independent_dev_rate": ind_dev_rate,
        "selected_selective_best": selective_best,
        "dev_sweep_summary": dev_cut_acc,
        "cut_meta": cut_meta,
        "loto_folds": loto_folds,
        "mean_tau_mae": round(float(np.mean([x["tau_mae"] for x in loto_folds])), 6),
    }
    with open(f"{OUT}/results/exp13_b_loto.json", "w") as f:
        json.dump(loto_summary, f, indent=2)
    print(f"SELECTED selective_best = {selective_best} (dev {dev_cut_acc[selective_best]['successes']}/40 vs ind {dev_cut_acc['independent']['successes']}/40)", flush=True)

    # Phase 2.3: Paired 20-seed holdout validation (init_id 0..19)
    holdout_arms = ["independent", "vlm_only", selective_best, "full_mean"]
    # Deduplicate if selective_best == vlm_only, keeping order
    holdout_arms = list(OrderedDict.fromkeys(holdout_arms))
    holdout_rows = []
    holdout_vectors = {arm: [] for arm in holdout_arms}
    holdout_task_vectors = {arm: {lbl: [] for lbl, _, _ in TASKS} for arm in holdout_arms}
    sha_registry = {}

    for arm in holdout_arms:
        sg = cut_shared_groups(arm)
        for label, suite, tid in TASKS:
            apply_cut_to_policy(policy, sp_sds[label], mean_sd, sg)
            ep_pre, ep_post = env_procs[label]
            captured = False
            for k in range(20):
                iid = k
                want_cap = (arm == selective_best and not captured)
                ok, st, sha, fbuf = run_rollout_episode(envs[label], policy, ep_pre, ep_post, pre, post, descs[label], iid, 82000 + k, 95000 + k, capture_frames=want_cap)
                key_sha = (label, iid)
                if key_sha not in sha_registry:
                    sha_registry[key_sha] = sha
                else:
                    assert sha_registry[key_sha] == sha, f"SHA mismatch on {key_sha}!"
                if want_cap and ok and fbuf and len(fbuf) >= 3:
                    mid = len(fbuf) // 2
                    Image.fromarray(fbuf[0]).save(f"{OUT}/frames/{label}_start.png")
                    Image.fromarray(fbuf[mid]).save(f"{OUT}/frames/{label}_mid.png")
                    Image.fromarray(fbuf[-1]).save(f"{OUT}/frames/{label}_end.png")
                    captured = True
                holdout_rows.append({
                    "arm": arm, "task_label": label, "task_id": tid, "init_id": iid,
                    "seed": 82000 + k, "init_sha256": sha, "success": int(ok), "steps": st,
                })
                holdout_vectors[arm].append(int(ok))
                holdout_task_vectors[arm][label].append(int(ok))
            t_ok = sum(holdout_task_vectors[arm][label])
            print(f"[HOLDOUT] arm={arm:18s} {label}: {t_ok}/20 ({t_ok*5}%)", flush=True)

    with open(f"{OUT}/results/exp13_b_holdout.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(holdout_rows[0].keys()))
        w.writeheader()
        w.writerows(holdout_rows)

    for env in envs.values():
        env.close()

    ind_vec = holdout_vectors["independent"]
    arm_summaries = {}
    for arm in holdout_arms:
        vec = holdout_vectors[arm]
        k_ok = sum(vec)
        n_tot = len(vec)
        both = sum(1 for a, b in zip(ind_vec, vec) if a == 1 and b == 1)
        only_ind = sum(1 for a, b in zip(ind_vec, vec) if a == 1 and b == 0)
        only_arm = sum(1 for a, b in zip(ind_vec, vec) if a == 0 and b == 1)
        neither = sum(1 for a, b in zip(ind_vec, vec) if a == 0 and b == 0)
        per_t = {}
        for label, _, _ in TASKS:
            tv = holdout_task_vectors[arm][label]
            per_t[label] = {"successes": sum(tv), "n": len(tv), "rate": round(sum(tv) / len(tv), 4)}
        arm_summaries[arm] = {
            "successes": k_ok,
            "n": n_tot,
            "rate": round(k_ok / n_tot, 4),
            "wilson_95": wilson_ci(k_ok, n_tot),
            "private_mib_bf16": cut_meta[arm]["private_mib_bf16"],
            "fleet4_gib_bf16": cut_meta[arm]["fleet4_gib_bf16"],
            "sharing_ratio": cut_meta[arm]["sharing_ratio"],
            "paired_vs_ind": {
                "both": both, "only_ind": only_ind, "only_arm": only_arm, "neither": neither,
                "mcnemar_p": round(mcnemar_exact_p(only_ind, only_arm), 4),
            },
            "tasks": per_t,
        }

    holdout_summary = {
        "elapsed_s": time.time() - t0,
        "selective_best_cut": selective_best,
        "sha_verified_pairs": len(sha_registry),
        "arms": arm_summaries,
    }
    with open(f"{OUT}/results/exp13_b_holdout_summary.json", "w") as f:
        json.dump(holdout_summary, f, indent=2)
    print("DONE EXP13_B:", json.dumps(holdout_summary, indent=2))

if __name__ == "__main__":
    main()
