"""Fit only the native final action layer using T4 pre-closure motion examples."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "home-acceptance"), str(CODE / "T1")]

from adapt_output_layer import blend_output_channels, counts, fit_output_layer, passed, rollout, stage_checkpoint
from train_t4_full import FULL_DEVELOPMENT_SEEDS, HOLDOUT_SEEDS, SCREEN_SEEDS


def training_frames(actions, approach):
    last_start = len(actions) - 8
    if last_start < 0:
        raise ValueError("An eight-action chunk requires eight frames")
    if approach:
        first_close = next(index for index, row in enumerate(actions) if row[6] > 0)
        last_start = min(last_start, max(0, first_close - 8))
    return sorted({last_start * index // 4 for index in range(5)})


def collect_examples(policy, directory, language, manifest_path):
    import h5py
    import numpy as np
    import torch
    from experiments.robot.libero import run_libero_eval as ev
    from experiments.robot.openvla_utils import resize_image_for_policy

    cfg, backbone, head, projector, processor = policy
    resize = ev.get_image_resize_size(cfg)
    sources = (
        ("fixed_correction", directory / "fixed_table/T4", "script-*.h5", 48),
        ("fixed_anchor", directory / "fixed_table/T4", "goal-*.h5", 8),
        ("moving_anchor", directory / "moving_table/T4", "*.h5", 40),
    )
    captured = []

    def capture(module, inputs, output):
        captured.append((inputs[0][0].float().cpu(), output[0].float().cpu()))

    hook = head.model.fc2.register_forward_hook(capture)
    examples = {}
    try:
        with manifest_path.open("x", encoding="utf-8") as manifest:
            for bucket, folder, pattern, expected in sources:
                paths = sorted(folder.glob(pattern))
                assert len(paths) == expected, (bucket, len(paths))
                samples = []
                for path in paths:
                    with h5py.File(path, "r") as demo:
                        assert demo.attrs["station"] == 4 and demo.attrs["success"] == 1, path
                        actions = demo["action"][:].astype(np.float32)
                        frames = training_frames(actions, bucket == "fixed_correction")
                        for frame in frames:
                            observation = {"full_image": resize_image_for_policy(demo["front"][frame], resize),
                                           "wrist_image": resize_image_for_policy(demo["wrist"][frame], resize),
                                           "state": demo["proprio"][frame]}
                            ev.get_action(cfg, backbone, observation, language, processor, head, projector, True)
                            assert len(captured) == 1
                            features, original = captured.pop()
                            target = actions[frame:frame + 8].copy()
                            target[:, 6] = (1 - target[:, 6]) / 2
                            samples.append((features.clone(), original.clone(), torch.from_numpy(target)))
                        manifest.write(json.dumps({"bucket": bucket, "seed": int(demo.attrs["seed"]),
                                                   "path": str(path.resolve()), "frames": frames}) + "\n")
                print("CACHED", bucket, len(samples), flush=True)
                device = head.model.fc2.weight.device
                examples[bucket] = tuple(torch.stack(column).to(device) for column in zip(*samples))
    finally:
        hook.remove()
    return examples


def main():
    from qualify_experts import public_policy
    from run_home_acceptance import holdout, json_record, weights
    from stations import get_task

    experiment = CODE / "T4"
    output = experiment / "approach-output"
    output.mkdir()
    source = ROOT / "repaired-experts/T4"
    stage_checkpoint(source, output / "source/T4")
    policy = public_policy(output / "source/T4", "T4", 8)
    _, backbone, head, projector, _ = policy
    backbone.requires_grad_(False)
    head.requires_grad_(False)
    projector.requires_grad_(False)
    task, _ = get_task(3)
    examples = collect_examples(policy, experiment / "data", task.language, output / "samples.jsonl")
    teacher, student = fit_output_layer(head.model.fc2, examples)
    results = []
    best = None
    for scale in (.50, .90):
        name = f"approach-{int(100 * scale)}"
        candidate = output / name
        checkpoint = candidate / "checkpoint/T4"
        blend_output_channels(head.model.fc2, teacher, student, scale, slice(0, 6))
        stage_checkpoint(source, checkpoint, head.state_dict())
        rows = rollout(policy, task, SCREEN_SEEDS, candidate / "screen", task_number=4)
        result = {"candidate": name, "screen": counts(rows), "checkpoint": str(checkpoint),
                  "sha256": weights(checkpoint), "development": None}
        if passed(rows, SCREEN_SEEDS, 4):
            remainder = tuple(seed for seed in FULL_DEVELOPMENT_SEEDS if seed not in SCREEN_SEEDS)
            rows = rollout(policy, task, remainder, candidate / "development-rest", rows, task_number=4)
            result["development"] = counts(rows)
            score = (min(result["development"].values()), sum(result["development"].values()))
            if passed(rows, FULL_DEVELOPMENT_SEEDS, 18) and (best is None or score > best[0]):
                best = (score, checkpoint)
        results.append(result)
        json_record(candidate / "outcome.json", result)
    outcome = {"task": 4, "candidates": results, "status": "development_below_gate"}
    if best:
        outcome["holdout"] = holdout(output, 4, best[1], HOLDOUT_SEEDS.start)
        outcome["status"] = outcome["holdout"]["status"]
    json_record(output / "outcome.json", outcome)


if __name__ == "__main__":
    main()
