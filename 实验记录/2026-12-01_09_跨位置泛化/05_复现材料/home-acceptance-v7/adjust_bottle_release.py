"""Fit a native action-head adjustment for the final motion around the rack."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(__file__).resolve().parent / "T4"
sys.path[:0] = [str(ROOT), str(ROOT / "home-acceptance"), str(ROOT / "home-acceptance-v5/T1")]
from adapt_output_layer import blend_output_channels, counts, fit_output_layer, passed, rollout, stage_checkpoint
from experiments.robot.libero import run_libero_eval as ev
from experiments.robot.openvla_utils import resize_image_for_policy
from qualify_experts import public_policy
from run_home_acceptance import json_record
from stations import get_task


DEVELOPMENT = tuple(range(65440, 65460))
SCREEN = (65440, 65442, 65443, 65445, 65448, 65450, 65452, 65457, 65458, 65459)


def sample_frames(actions, placement):
    last = len(actions) - 8
    if last < 0:
        return []
    if not placement:
        return sorted({last * n // 5 for n in range(6)})
    opening = np.flatnonzero((actions[:-1, 6] > 0) & (actions[1:, 6] < 0)) + 1
    release = int(opening[0]) if len(opening) else last
    points = (0, release - 32, release - 24, release - 16, release - 8, release, release + 4, last)
    return sorted({min(last, max(0, n)) for n in points})


def build_examples(policy, language, output):
    cfg, model, head, projector, processor = policy
    old = ROOT / "home-acceptance-v5/T4/data"
    paths = {"fixed_correction": sorted((STAGE / "placement-recovery/fixed_table/T4").glob("*.h5")),
             "moving_anchor": sorted((old / "moving_table/T4").glob("*.h5")),
             "fixed_anchor": sorted((STAGE / "fresh-native/fixed_table/T4").glob("*.h5"))}
    assert all(paths.values())
    captured = []

    def capture(module, args, result):
        captured.append((args[0][0].detach().float().cpu(), result[0].detach().float().cpu()))

    layer = head.model.fc2
    hook = layer.register_forward_hook(capture)
    examples = {}
    resize = ev.get_image_resize_size(cfg)
    try:
        with (output / "samples.jsonl").open("x", encoding="utf-8") as manifest, torch.inference_mode():
            for bucket, files in paths.items():
                samples = []
                for path in files:
                    with h5py.File(path, "r") as demo:
                        assert demo.attrs["success"] == 1 and demo.attrs["station"] == 4, path
                        actions = demo["action"][:].astype(np.float32)
                        indices = sample_frames(actions, bucket == "fixed_correction")
                        for frame in indices:
                            obs = {"full_image": resize_image_for_policy(demo["front"][frame], resize),
                                   "wrist_image": resize_image_for_policy(demo["wrist"][frame], resize),
                                   "state": demo["proprio"][frame]}
                            ev.get_action(cfg, model, obs, language, processor, head, projector, True)
                            assert len(captured) == 1
                            feature, before = captured.pop()
                            target = actions[frame:frame + 8].copy()
                            target[:, 6] = (1 - target[:, 6]) / 2
                            samples.append((feature, before, torch.from_numpy(target)))
                        manifest.write(json.dumps({"bucket": bucket, "seed": int(demo.attrs["seed"]),
                                                   "source": str(path.resolve()), "frames": indices}) + "\n")
                with torch.inference_mode(False):
                    examples[bucket] = tuple(torch.stack(column).to(layer.weight.device) for column in zip(*samples))
                print("CACHED", bucket, len(samples), flush=True)
    finally:
        hook.remove()
    return examples


def main():
    output = STAGE / "release-adjustment"
    output.mkdir()
    source = ROOT / "home-acceptance-v6/T4/native-lora/model/T4"
    stage_checkpoint(source, output / "source/T4")
    policy = public_policy(output / "source/T4", "T4", 8)
    task, _ = get_task(3)
    layer = policy[2].model.fc2
    examples = build_examples(policy, task.language, output)
    original, adapted = fit_output_layer(layer, examples)
    candidates = []
    for name, alpha, update_gripper in (("translation", .85, False), ("translation-release", 1.05, True)):
        checkpoint = output / name / "checkpoint/T4"
        blend_output_channels(layer, original, adapted, alpha, slice(0, 3))
        if update_gripper:
            with torch.no_grad():
                layer.weight[6].copy_(torch.lerp(original.weight[6], adapted.weight[6], alpha))
                layer.bias[6].copy_(torch.lerp(original.bias[6], adapted.bias[6], alpha))
        stage_checkpoint(source, checkpoint, policy[2].state_dict())
        screen = rollout(policy, task, SCREEN, output / name / "screen", task_number=4)
        result = {"checkpoint": str(checkpoint), "screen": counts(screen), "development": None}
        if passed(screen, SCREEN, 8):
            remaining = tuple(seed for seed in DEVELOPMENT if seed not in SCREEN)
            rows = rollout(policy, task, remaining, output / name / "development-rest", screen, task_number=4)
            result["development"] = counts(rows)
        candidates.append(result)
        json_record(output / name / "outcome.json", result)
    eligibility = any(row["development"] and min(row["development"].values()) >= 18 for row in candidates)
    json_record(output / "outcome.json", {"status": "development_passed" if eligibility else "development_below_gate",
                                         "candidates": candidates})


if __name__ == "__main__":
    main()
