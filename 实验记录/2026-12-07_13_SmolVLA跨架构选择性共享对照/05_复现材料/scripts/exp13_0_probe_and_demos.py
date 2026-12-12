import hashlib, json, os, sys, time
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
MODEL_PATH = f"{ROOT}/outputs/smolvla-libero-20261130-160604/checkpoint/a24f1f380461b665158d52acd140152c79e8b36d"

TASKS = [
    ("T1", "libero_goal", 0),
    ("T2", "libero_goal", 5),
    ("T3", "libero_goal", 8),
    ("T4", "libero_goal", 9),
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

def run_episode(env, policy, env_pre, env_post, pre, post, task_desc, init_id, seed, noise_seed, record=False):
    policy.reset()
    pre.reset()
    post.reset()
    sub = env.envs[0].unwrapped
    n_init = len(sub._init_states)
    sub.init_state_id = init_id % n_init
    obs, _ = env.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    sim_bytes = sub._env.sim.get_state().flatten().tobytes()
    init_sha = hashlib.sha256(sim_bytes).hexdigest()
    max_steps = env.call("_max_episode_steps")[0]
    done = False
    success = False
    step = 0
    gen = torch.Generator(device="cuda").manual_seed(noise_seed)
    traj = [] if record else None
    while not done and step < max_steps:
        obs_t = preprocess_observation(obs)
        obs_t["task"] = [task_desc]
        obs_env = env_pre(obs_t)
        if record:
            img1 = (obs_env["observation.images.image"][0].clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            img2 = (obs_env["observation.images.image2"][0].clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            st = obs_env["observation.state"][0].to(torch.float32).cpu().numpy()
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
        act_np = act.to("cpu").numpy()
        if record:
            traj.append((img1, img2, st, act_np[0].astype(np.float32)))
        obs, rew, term, trunc, info = env.step(act_np)
        if extract_success(info):
            success = True
        done = bool(term[0] or trunc[0])
        step += 1
    return success, step, init_sha, traj

def save_episodes_npz(path, task_desc, eps):
    imgs1, imgs2, states, actions, ep_ids, step_ids = [], [], [], [], [], []
    for ei, traj in enumerate(eps):
        for si, (i1, i2, st, ac) in enumerate(traj):
            imgs1.append(i1)
            imgs2.append(i2)
            states.append(st)
            actions.append(ac)
            ep_ids.append(ei)
            step_ids.append(si)
    np.savez_compressed(
        path,
        task_description=np.array(task_desc),
        image1=np.stack(imgs1, axis=0),
        image2=np.stack(imgs2, axis=0),
        state=np.stack(states, axis=0),
        action=np.stack(actions, axis=0),
        episode_id=np.array(ep_ids, dtype=np.int32),
        step_id=np.array(step_ids, dtype=np.int32),
    )

def main():
    t0 = time.time()
    policy = SmolVLAPolicy.from_pretrained(MODEL_PATH).to("cuda")
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=MODEL_PATH)
    zeroshot_results = []
    demo_manifest = {}

    for label, suite, tid in TASKS:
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
        n_init = len(env.envs[0].unwrapped._init_states)

        # 1. Zero-shot eval on dev split (init_id 20..29) so zero-shot is directly comparable to dev
        zs_succs = 0
        zs_eps = []
        for k in range(10):
            iid = 20 + k
            ok, st, sha, _ = run_episode(env, policy, env_pre, env_post, pre, post, desc, iid, 81000 + k, 90000 + k, record=False)
            zs_succs += int(ok)
            zs_eps.append({"init_id": iid, "success": ok, "steps": st, "init_sha256": sha[:16]})
            print(f"[{label}] ZS init={iid}: success={ok} steps={st}", flush=True)
        zeroshot_results.append({
            "task_label": label,
            "suite": suite,
            "task_id": tid,
            "task_description": desc,
            "n_init_states": n_init,
            "successes": zs_succs,
            "episodes": 10,
            "rate": zs_succs / 10.0,
            "details": zs_eps,
        })

        # 2. Collect 4 calibration trajectories from init_id 30..33 (fallback retries if needed)
        calib_trajs = []
        attempt = 0
        while len(calib_trajs) < 4 and attempt < 24:
            iid = 30 + (attempt % 4)
            ok, st, sha, traj = run_episode(env, policy, env_pre, env_post, pre, post, desc, iid, 83000 + attempt, 91000 + attempt, record=True)
            if ok:
                calib_trajs.append(traj)
                print(f"[{label}] CALIB collected {len(calib_trajs)}/4 (init={iid}, steps={st})", flush=True)
            attempt += 1
        assert len(calib_trajs) == 4, f"Failed to collect 4 calib trajs for {label}"
        save_episodes_npz(f"{OUT}/demos/calib_{label}.npz", desc, calib_trajs)

        # 3. Collect 16 training demonstrations from init_id 34..49 (fallback retries with varied noise seeds if needed)
        train_trajs = []
        attempt = 0
        while len(train_trajs) < 16 and attempt < 64:
            iid = 34 + (attempt % 16)
            ok, st, sha, traj = run_episode(env, policy, env_pre, env_post, pre, post, desc, iid, 84000 + attempt, 92000 + attempt, record=True)
            if ok:
                train_trajs.append(traj)
                print(f"[{label}] TRAIN collected {len(train_trajs)}/16 (init={iid}, steps={st})", flush=True)
            attempt += 1
        assert len(train_trajs) == 16, f"Failed to collect 16 train trajs for {label}: got {len(train_trajs)}"
        save_episodes_npz(f"{OUT}/demos/train_{label}.npz", desc, train_trajs)
        demo_manifest[label] = {
            "task_description": desc,
            "task_id": tid,
            "train_episodes": len(train_trajs),
            "train_steps": sum(len(t) for t in train_trajs),
            "calib_episodes": len(calib_trajs),
            "calib_steps": sum(len(t) for t in calib_trajs),
        }
        env.close()

    summary = {
        "elapsed_s": time.time() - t0,
        "splits": {
            "holdout_init_ids": "0..19",
            "dev_init_ids": "20..29",
            "calib_init_ids": "30..33",
            "train_init_ids": "34..49",
        },
        "zeroshot_dev": zeroshot_results,
        "demo_manifest": demo_manifest,
    }
    with open(f"{OUT}/results/exp13_0_zeroshot.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE EXP13_0", json.dumps(demo_manifest, indent=2))

if __name__ == "__main__":
    main()
