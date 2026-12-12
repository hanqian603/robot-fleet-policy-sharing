import hashlib, json, os, sys, time
import numpy as np
import torch
from lerobot.configs.types import FeatureType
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
    ("T2", "libero_goal", 2),
    ("T3", "libero_goal", 4),
    ("T4", "libero_goal", 9),
]

def run_episode(env, policy, env_pre, env_post, pre, post, task_desc, init_id, seed, noise_seed):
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
    while not done and step < max_steps:
        obs_t = preprocess_observation(obs)
        obs_t["task"] = [task_desc]
        obs_t = env_pre(obs_t)
        obs_t = pre(obs_t)
        with torch.inference_mode():
            # Use fixed generator only for noise if queue empty
            if len(policy._queues[ACTION]) == 0:
                bsize = 1
                shape = (bsize, policy.config.chunk_size, policy.config.max_action_dim)
                noise = torch.randn(shape, generator=gen, device="cuda", dtype=torch.float32)
            else:
                noise = None
            act = transition_to_policy_action(
                policy_output_to_transition(policy.select_action(obs_t, noise=noise))
            )
        act = post(act)
        act = env_post({ACTION: act})[ACTION]
        act_np = act.to("cpu").numpy()
        obs, rew, term, trunc, info = env.step(act_np)
        if "final_info" in info:
            fi = info["final_info"]
            if isinstance(fi, dict) and "is_success" in fi:
                success = bool(fi["is_success"][0])
            elif isinstance(fi, (list, tuple)) and len(fi) > 0 and isinstance(fi[0], dict):
                success = bool(fi[0].get("is_success", False))
        done = bool(term[0] or trunc[0])
        step += 1
    return success, step, init_sha

def main():
    t0 = time.time()
    policy = SmolVLAPolicy.from_pretrained(MODEL_PATH).to("cuda")
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=MODEL_PATH)
    results = []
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
        succs = 0
        eps = []
        for k in range(5):
            ok, st, sha = run_episode(env, policy, env_pre, env_post, pre, post, desc, k, 7000 + k, 90000 + k)
            succs += int(ok)
            eps.append({"init_id": k, "success": ok, "steps": st, "init_sha256": sha[:16]})
            print(f"[{label}] ({desc}) ep={k}: success={ok} steps={st}", flush=True)
        env.close()
        results.append({
            "task_label": label,
            "suite": suite,
            "task_id": tid,
            "task_description": desc,
            "n_init_states": n_init,
            "successes": succs,
            "episodes": 5,
            "rate": succs / 5.0,
            "details": eps,
        })
    summary = {"elapsed_s": time.time() - t0, "tasks": results}
    with open(f"{OUT}/results/exp13_0_zeroshot.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("SUMMARY:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
