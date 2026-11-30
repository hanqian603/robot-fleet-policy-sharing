import argparse
import csv
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task


def geometry():
    output = {}
    Path("images").mkdir(exist_ok=True)
    for t, name in enumerate(TASKS):
        task, states = get_task(t)
        ref_env = Station(task, "fixed_table", 0)
        try:
            ref_env.reset()
            ref_env.set_init_state(states[0])
            ref = ref_env.geometry()
        finally:
            ref_env.close()
        for layout in LAYOUTS:
            for i, y in enumerate(Y_CM, 1):
                env = Station(task, layout, y)
                try:
                    env.reset()
                    obs = env.set_init_state(states[0])
                    actual = env.geometry()
                    delta = np.array([0., y / 100, 0.])
                    scene_delta = delta if layout == "moving_table" else np.zeros(3)
                    for key, shift in (("base", delta), ("front", np.zeros(3)), ("wrist", delta)):
                        np.testing.assert_allclose(np.subtract(actual[key][:3], ref[key][:3]), shift, atol=1e-7)
                        np.testing.assert_allclose(actual[key][3:], ref[key][3:], atol=1e-7)
                    np.testing.assert_allclose(actual["joints"], ref["joints"], atol=1e-7)
                    for key, pose in ref["scene"].items():
                        np.testing.assert_allclose(np.subtract(actual["scene"][key][:3], pose[:3]), scene_delta, atol=1e-7)
                        np.testing.assert_allclose(actual["scene"][key][3:], pose[3:], atol=1e-7)
                    np.testing.assert_allclose(np.subtract(actual["target"], ref["target"]), scene_delta, atol=1e-7)
                    tag = f"{layout}-S{i}-T{t+1}"
                    output[tag] = dict(poses=actual, y_cm=y, task=name, state_index=0)
                    for cam, field in (("front", "agentview_image"), ("wrist", "robot0_eye_in_hand_image")):
                        imageio.imwrite(f"images/{tag}-{cam}.png", obs[field][::-1, ::-1])
                finally:
                    env.close()
        print("Geometry passed", name, flush=True)
    Path("geometry.json").write_text(json.dumps(output, indent=2))


def rollout(trials,start,task_number,name,wait_steps):
    import torch
    from experiments.robot.libero import run_libero_eval as ev
    merged = next(Path("checkpoint-links").glob("merged_*")).resolve()
    cfg = ev.GenerateConfig(task_suite_name="libero_goal", pretrained_checkpoint=str(merged),
          pretrained_vlm_checkpoint=str(Path("checkpoint-links/Pretrained-VLM").resolve()),
          load_moe=True, num_trials_per_task=trials, num_steps_wait=wait_steps, seed=7)
    cfg.expert_name = "libero_goal"
    cfg.use_router = False
    indexes = torch.load(merged / "task2idx.pt")
    cfg.num_experts = len(indexes)
    cfg.expert_idx = indexes[cfg.expert_name]
    ev.validate_config(cfg)
    ev.set_seed_everywhere(7)
    model, head, projector, processor = ev.initialize_moe_model(cfg)
    resize = ev.get_image_resize_size(cfg)
    video_dir=Path("videos" if name=="public-control" else name+"-videos")
    video_dir.mkdir(exist_ok=True)
    fields = ["layout","station","base_y_cm","task","name","state_index","state_sha256","success","steps"]
    path = Path(name+".csv")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for t, name in enumerate(TASKS):
            if task_number is not None and task_number!=t+1:
                continue
            task, states = get_task(t)
            assert start+trials<=len(states)
            for layout in LAYOUTS:
                for i, y in enumerate(Y_CM, 1):
                    env = Station(task, layout, y, cfg.env_img_res)
                    try:
                        for j, state in enumerate(states[start:start+trials],start):
                            ev.set_seed_everywhere(7+j)
                            done, frames = ev.run_episode(cfg, env, task.language, model, resize, processor,
                                                          head, projector, state)
                            assert done == bool(env.env.check_success()), "policy outcome disagrees with BDDL"
                            row = dict(layout=layout, station=i, base_y_cm=y, task=t+1, name=name, state_index=j,
                                state_sha256=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
                                success=int(done), steps=len(frames))
                            writer.writerow(row)
                            stream.flush()
                            if j == start:
                                imageio.mimsave(video_dir/f"{layout}-S{i}-T{t+1}.mp4",frames,fps=20)
                            print("ROLLOUT", row, flush=True)
                    finally:
                        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["geometry", "public-control"])
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--task",type=int,choices=range(1,5))
    p.add_argument("--name",default="public-control")
    p.add_argument("--wait-steps",type=int,default=10)
    args = p.parse_args()
    if args.mode == "geometry":
        geometry()
    else:
        assert 1 <= args.trials <= 10 and args.start>=0
        rollout(args.trials,args.start,args.task,args.name,args.wait_steps)
