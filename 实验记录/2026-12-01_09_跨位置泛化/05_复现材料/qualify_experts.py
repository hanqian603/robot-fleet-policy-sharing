"""Paired expert diagnostics and closed-loop validation at the assigned station."""
import argparse
import csv
import hashlib
from collections import deque
from pathlib import Path

import numpy as np

from stations import LAYOUTS, TASKS, Y_CM, Station, get_task


def public_policy(path, expert_name="libero_goal", horizon=8, center_crop=True):
    from experiments.robot.libero import run_libero_eval as ev

    cfg = ev.GenerateConfig(task_suite_name="libero_goal", pretrained_checkpoint=str(path),
                            center_crop=center_crop)
    cfg.expert_name = expert_name
    cfg.use_router = False
    cfg.num_open_loop_steps = horizon
    model, head, projector, processor = ev.initialize_model(cfg)
    head.num_task_tokens = model.vision_backbone.get_num_patches() * cfg.num_images_in_input
    return cfg, model, head, projector, processor


def predict(policy, observation, language):
    from experiments.robot.libero import run_libero_eval as ev

    cfg, model, head, projector, processor = policy
    inputs, _ = ev.prepare_observation(observation, ev.get_image_resize_size(cfg))
    normalized_actions = ev.get_action(cfg, model, inputs, language, processor, head, projector, True)
    return [ev.process_action(action, cfg.model_family) for action in normalized_actions]


def run(env, task_idx, task, state, seed, policy, mode, video, record_initial=None):
    if mode == "reference":
        from reference import episode

        success, _, _ = episode(env, task_idx, seed, initial_state=state)
        return success, "", []
    if mode == "current":
        from eval_stations import run_episode

        key = f"T{task_idx + 1}"
        success, steps, _, frames, _ = run_episode(
            env, state, task.language, Y_CM[task_idx], "independent", key,
            {key: policy}, video, seed,
        )
        return success, steps, frames

    from experiments.robot.libero import run_libero_eval as ev

    observation = env.reset(seed=seed)
    if state is not None:
        observation = env.set_init_state(state)
    if record_initial is not None:
        record_initial.append(hashlib.sha256(np.asarray(env.env.get_sim_state()).tobytes()).hexdigest())
    for _ in range(12):
        observation, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
    assert not env.env.check_success()
    actions = deque()
    frames = []
    for step in range(1, 301):
        if video:
            frames.append(ev.get_libero_image(observation))
        if not actions:
            actions.extend(predict(policy, observation, task.language))
        action = actions.popleft()
        assert np.asarray(action).shape == (7,) and np.isfinite(action).all()
        observation, _, done, _ = env.step(np.asarray(action).tolist())
        if done:
            break
    assert bool(done) == bool(env.env.check_success())
    if video:
        frames.append(ev.get_libero_image(observation))
    return done, step, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "goal", "current", "specialist"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tasks", type=int, nargs="+", choices=range(1, 5), default=range(1, 5))
    parser.add_argument("--horizon", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--center-crop", action=argparse.BooleanOptionalAction, default=True)
    initial = parser.add_mutually_exclusive_group(required=True)
    initial.add_argument("--indices", type=int, nargs="+")
    initial.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    assert len(set(args.tasks)) == len(args.tasks)
    trial_ids = args.indices if args.indices is not None else args.seeds
    assert len(set(trial_ids)) == len(trial_ids)
    assert args.mode == "reference" or args.checkpoint is not None

    goal = (public_policy(args.checkpoint, horizon=args.horizon, center_crop=args.center_crop)
            if args.mode == "goal" else None)
    args.out.mkdir(parents=True, exist_ok=True)
    for number in args.tasks:
        task_idx = number - 1
        task, states = get_task(task_idx)
        if args.mode == "current":
            import gc
            import torch
            from eval_stations import load_policy

            policy = load_policy(args.checkpoint / f"T{number}", f"T{number}", "dual", False)
        elif args.mode == "specialist":
            policy = public_policy(args.checkpoint / f"T{number}", f"T{number}", args.horizon,
                                   args.center_crop)
        else:
            policy = goal
        for layout in LAYOUTS:
            env = Station(task, layout, Y_CM[task_idx], 224, camera=args.mode != "reference")
            try:
                dest = args.out / f"T{number}-{layout}.csv"
                with dest.open("x", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("task", "name", "station", "layout", "mode",
                                     "state_index", "state_sha256", "reset_seed", "rendered_state_sha256",
                                     "success", "steps"))
                    for index in trial_ids:
                        state = states[index] if args.indices is not None else None
                        seed = 7 if state is not None else index
                        digest = hashlib.sha256(np.asarray(state).tobytes()).hexdigest() if state is not None else ""
                        initial_hash = []
                        first = index == trial_ids[0]
                        ok, steps, frames = run(
                            env, task_idx, task, state, seed, policy, args.mode,
                            video=args.mode == "specialist" or (first and args.mode != "reference"),
                            record_initial=initial_hash,
                        )
                        row = (number, TASKS[task_idx], number, layout, args.mode,
                               index if state is not None else "", digest, seed,
                               next(iter(initial_hash), ""), int(ok), steps)
                        writer.writerow(row)
                        stream.flush()
                        print(*row, flush=True)
                        if frames and (first or not ok):
                            import imageio.v2 as imageio

                            video_path = (dest.with_name(f"{dest.stem}-seed{seed}-success{int(ok)}.mp4")
                                          if args.mode == "specialist" else dest.with_suffix(".mp4"))
                            imageio.mimsave(video_path, frames, fps=20)
            finally:
                env.close()
        if args.mode == "current":
            del policy
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
