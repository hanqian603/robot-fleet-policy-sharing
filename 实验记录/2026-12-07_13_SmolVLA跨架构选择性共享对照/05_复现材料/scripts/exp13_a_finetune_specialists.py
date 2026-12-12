import csv, hashlib, json, math, os, shutil, time
import numpy as np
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
    ("T1", "libero_goal", 0, 101),
    ("T2", "libero_goal", 5, 202),
    ("T3", "libero_goal", 8, 303),
    ("T4", "libero_goal", 9, 404),
]

STEPS = 400
BATCH_SIZE = 16
WARMUP = 30
VLM_LR = 3e-5
EXPERT_LR = 1e-4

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

class DemoSampler:
    def __init__(self, npz_path, chunk_size=50):
        d = np.load(npz_path)
        self.task_desc = str(d["task_description"])
        self.img1 = d["image1"]
        self.img2 = d["image2"]
        self.state = d["state"]
        self.action = d["action"]
        self.ep_id = d["episode_id"]
        self.step_id = d["step_id"]
        self.chunk_size = chunk_size
        self.n = len(self.state)
        # Precompute episode end index for every frame
        self.ep_end = np.zeros(self.n, dtype=np.int32)
        for ep in np.unique(self.ep_id):
            idxs = np.where(self.ep_id == ep)[0]
            self.ep_end[idxs] = idxs[-1]

    def sample(self, rng, batch_size):
        idxs = rng.integers(0, self.n, size=batch_size)
        i1 = torch.from_numpy(self.img1[idxs]).permute(0, 3, 1, 2).float() / 255.0
        i2 = torch.from_numpy(self.img2[idxs]).permute(0, 3, 1, 2).float() / 255.0
        st = torch.from_numpy(self.state[idxs]).float()
        acts = np.zeros((batch_size, self.chunk_size, self.action.shape[1]), dtype=np.float32)
        pads = np.zeros((batch_size, self.chunk_size), dtype=bool)
        for b, idx in enumerate(idxs):
            end = self.ep_end[idx]
            for t in range(self.chunk_size):
                src = idx + t
                if src <= end:
                    acts[b, t] = self.action[src]
                    pads[b, t] = False
                else:
                    acts[b, t] = self.action[end]
                    pads[b, t] = True
        return {
            "observation.images.image": i1,
            "observation.images.image2": i2,
            "observation.state": st,
            "action": torch.from_numpy(acts),
            "action_is_pad": torch.from_numpy(pads),
            "task": [self.task_desc] * batch_size,
        }

def lr_lambda(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

def copy_processor_artifacts(src_dir, dst_dir):
    for fn in os.listdir(src_dir):
        if fn.startswith("policy_pre") or fn.startswith("policy_post") or fn == "config.json":
            shutil.copy2(os.path.join(src_dir, fn), os.path.join(dst_dir, fn))

def run_dev_eval(label, suite, tid, sp_dir):
    policy = SmolVLAPolicy.from_pretrained(sp_dir).to("cuda")
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=sp_dir)
    cfg = LiberoEnvConfig(
        task=suite,
        task_ids=[tid],
        fps=20,
        control_mode="relative",
        init_states=True,
        hard_reset=True,
        max_parallel_tasks=1,
    )
    env_dict = make_env(cfg, n_envs=1, use_async_envs=False)
    env = env_dict[suite][tid]
    env_pre, env_post = make_env_pre_post_processors(cfg, policy.config)
    desc = list(env.call("task_description"))[0]
    rows = []
    succs = 0
    for k in range(10):
        iid = 20 + k
        policy.reset()
        pre.reset()
        post.reset()
        sub = env.envs[0].unwrapped
        sub.init_state_id = iid % len(sub._init_states)
        obs, _ = env.reset(seed=[81000 + k], options={NEW_ROLLOUT_OPTION: True})
        init_sha = hashlib.sha256(sub._env.sim.get_state().flatten().tobytes()).hexdigest()
        max_steps = env.call("_max_episode_steps")[0]
        done = False
        ok = False
        step = 0
        gen = torch.Generator(device="cuda").manual_seed(90000 + k)
        while not done and step < max_steps:
            obs_t = preprocess_observation(obs)
            obs_t["task"] = [desc]
            obs_env = env_pre(obs_t)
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
        succs += int(ok)
        rows.append({
            "task_label": label,
            "suite": suite,
            "task_id": tid,
            "init_id": iid,
            "seed": 81000 + k,
            "init_sha256": init_sha,
            "success": int(ok),
            "steps": step,
        })
        print(f"[{label}] DEV init={iid}: success={ok} steps={step}", flush=True)
    env.close()
    del policy
    torch.cuda.empty_cache()
    return succs, rows

def main():
    t0 = time.time()
    base_policy = SmolVLAPolicy.from_pretrained(BASE_MODEL)
    base_sd = {k: v.detach().float().cpu().clone() for k, v in base_policy.state_dict().items()}
    del base_policy

    train_stats = {}
    all_dev_rows = []
    drift_summary = {}

    for label, suite, tid, seed in TASKS:
        t_start = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        policy = SmolVLAPolicy.from_pretrained(BASE_MODEL).to("cuda")
        pre, post = make_pre_post_processors(policy.config, pretrained_path=BASE_MODEL)
        for p in policy.parameters():
            p.requires_grad_(True)
        policy.train()

        vlm_params, exp_params = [], []
        for n, p in policy.named_parameters():
            if ".vlm." in n:
                vlm_params.append(p)
            else:
                exp_params.append(p)

        opt = torch.optim.AdamW(
            [
                {"params": vlm_params, "lr": VLM_LR},
                {"params": exp_params, "lr": EXPERT_LR},
            ],
            weight_decay=1e-4,
            betas=(0.9, 0.95),
        )
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=[
                lambda s: lr_lambda(s, STEPS, WARMUP),
                lambda s: lr_lambda(s, STEPS, WARMUP),
            ],
        )

        sampler = DemoSampler(f"{OUT}/demos/train_{label}.npz", chunk_size=policy.config.chunk_size)
        losses = []
        for step in range(1, STEPS + 1):
            batch = sampler.sample(rng, BATCH_SIZE)
            bp = pre(batch)
            bp["action_is_pad"] = batch["action_is_pad"].to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy.forward(bp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            if step == 1 or step % 100 == 0 or step == STEPS:
                avg_l = float(np.mean(losses[-20:]))
                print(f"[{label}] step {step:3d}/{STEPS} loss={avg_l:.5f} (elapsed {time.time()-t_start:.1f}s)", flush=True)

        sp_dir = f"{OUT}/specialists/{label}"
        os.makedirs(sp_dir, exist_ok=True)
        policy.eval()
        policy.save_pretrained(sp_dir)
        copy_processor_artifacts(BASE_MODEL, sp_dir)

        # Compute drift vs base across VLM vs Expert vs OutProj
        vlm_num, vlm_den, exp_num, exp_den, out_num, out_den = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for n, p in policy.named_parameters():
            cur = p.detach().float().cpu()
            ref = base_sd[n]
            d2 = float((cur - ref).pow(2).sum().item())
            r2 = float(ref.pow(2).sum().item())
            if ".vlm." in n:
                vlm_num += d2; vlm_den += r2
            elif "action_out_proj" in n:
                out_num += d2; out_den += r2
            else:
                exp_num += d2; exp_den += r2
        drift_summary[label] = {
            "vlm_rel_F": math.sqrt(vlm_num / max(1e-12, vlm_den)),
            "expert_rel_F": math.sqrt(exp_num / max(1e-12, exp_den)),
            "out_proj_rel_F": math.sqrt(out_num / max(1e-12, out_den)),
        }
        train_stats[label] = {
            "init_loss_20": float(np.mean(losses[:20])),
            "final_loss_20": float(np.mean(losses[-20:])),
            "train_sec": time.time() - t_start,
            "drift": drift_summary[label],
        }
        del policy, opt, sched
        torch.cuda.empty_cache()

        succs, rows = run_dev_eval(label, suite, tid, sp_dir)
        train_stats[label]["dev_successes"] = succs
        train_stats[label]["dev_episodes"] = 10
        train_stats[label]["dev_rate"] = succs / 10.0
        all_dev_rows.extend(rows)

    with open(f"{OUT}/results/exp13_a_dev_independent.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_label", "suite", "task_id", "init_id", "seed", "init_sha256", "success", "steps"])
        w.writeheader()
        w.writerows(all_dev_rows)

    tot_ok = sum(r["success"] for r in all_dev_rows)
    summary = {
        "elapsed_s": time.time() - t0,
        "steps_per_task": STEPS,
        "batch_size": BATCH_SIZE,
        "vlm_lr": VLM_LR,
        "expert_lr": EXPERT_LR,
        "overall_dev_successes": tot_ok,
        "overall_dev_episodes": len(all_dev_rows),
        "overall_dev_rate": tot_ok / len(all_dev_rows),
        "tasks": train_stats,
    }
    with open(f"{OUT}/results/exp13_a_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE EXP13_A:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
