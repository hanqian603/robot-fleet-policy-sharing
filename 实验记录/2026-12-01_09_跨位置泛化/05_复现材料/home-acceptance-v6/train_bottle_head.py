"""Train native action-head blocks on complete successful bottle rollouts."""
import argparse
import copy
import json
from pathlib import Path
import sys

import h5py
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(__file__).resolve().parent / "T4"
sys.path[:0] = [str(ROOT), str(ROOT / "home-acceptance"), str(ROOT / "home-acceptance-v5/T1")]

from adapt_output_layer import counts, passed, rollout, stage_checkpoint
from qualify_experts import public_policy
from run_home_acceptance import holdout, json_record, weights
from stations import get_task


DEVELOPMENT = tuple(range(65440, 65460))
SCREEN = DEVELOPMENT[:6]
SCHEDULE = (160, 400, 720)


class ActionHeadSuffix(nn.Module):
    def __init__(self, model, block_count):
        super().__init__()
        self.blocks = copy.deepcopy(model.mlp_resnet_blocks[-block_count:])
        self.norm = copy.deepcopy(model.layer_norm2)
        self.output = copy.deepcopy(model.fc2)

    def forward(self, x, action_layers, task_layers, proprio):
        for index, block in enumerate(self.blocks):
            x = block(x, h_a=action_layers[:, index], h_t=task_layers[:, index], p=proprio)
        return self.output(self.norm(x))

    def install(self, model):
        for target, source in zip(model.mlp_resnet_blocks[-len(self.blocks):], self.blocks):
            target.load_state_dict(source.state_dict())
        model.layer_norm2.load_state_dict(self.norm.state_dict())
        model.fc2.load_state_dict(self.output.state_dict())


def selected_frames(steps, count):
    if steps < 8:
        raise ValueError("Demonstration does not contain an eight-step chunk")
    return sorted({(steps - 8) * index // (count - 1) for index in range(count)})


def examples(policy, language, manifest_path, block_count, native_anchor, early_rollin, native_replay):
    from experiments.robot.libero import run_libero_eval as ev
    from experiments.robot.openvla_utils import resize_image_for_policy

    cfg, backbone, head, projector, processor = policy
    native = ROOT / "home-acceptance-v5/T4/data"
    paths = {
        "fixed_teacher": sorted((native / "fixed_table/T4").glob("script-*.h5")),
        "moving_teacher": sorted((STAGE / "full/moving_table/T4").glob("script-*.h5")),
        "native_anchor": sorted((native / "moving_table/T4").glob("*.h5"))
        + sorted((native / "fixed_table/T4").glob("goal-*.h5")),
    }
    assert [len(group) for group in paths.values()] == [48, 48, 48]
    if early_rollin:
        corrections = sorted((STAGE / "early-rollin/fixed_table/T4").glob("recover-*.h5"))
        assert len(corrections) == 48
        paths["fixed_teacher"] = paths["fixed_teacher"][:16] + corrections
        paths.pop("moving_teacher")
    if native_replay:
        replays = sorted((STAGE / "native-replays/fixed_table/T4").glob("replay-*.h5"))
        if len(replays) < 12:
            raise RuntimeError(f"Only {len(replays)} native-style replays passed in simulation")
        paths["fixed_teacher"] = sorted((native / "fixed_table/T4").glob("goal-*.h5")) + replays
        paths["moving_teacher"] = sorted((native / "moving_table/T4").glob("*.h5"))
    if not native_anchor:
        paths.pop("native_anchor")
    records = {}
    start, action_layers, task_layers, original = [], [], [], []
    device = head.model.fc2.weight.device

    def capture_first(module, args, kwargs):
        start.extend(value[0].detach().cpu().clone() for value in (args[0], kwargs["p"]))

    def capture_context(module, args, kwargs):
        action_layers.append(kwargs["h_a"][0].detach().cpu().clone())
        task_layers.append(kwargs["h_t"][0].detach().cpu().clone())

    def capture_output(module, args, output):
        original.append(output[0].detach().cpu().clone())

    blocks = head.model.mlp_resnet_blocks[-block_count:]
    hooks = [blocks[0].register_forward_pre_hook(capture_first, with_kwargs=True),
             head.model.fc2.register_forward_hook(capture_output)]
    hooks.extend(block.register_forward_pre_hook(capture_context, with_kwargs=True) for block in blocks)
    resize = ev.get_image_resize_size(cfg)
    try:
        with manifest_path.open("x", encoding="utf-8") as manifest, torch.inference_mode():
            for bucket, group in paths.items():
                cache = []
                for path in group:
                    with h5py.File(path, "r") as demo:
                        assert demo.attrs["station"] == 4 and demo.attrs["success"] == 1, path
                        actions = demo["action"][:]
                        frames = selected_frames(len(actions), 8 if bucket.endswith("teacher") else 5)
                        for frame in frames:
                            observation = {"full_image": resize_image_for_policy(demo["front"][frame], resize),
                                           "wrist_image": resize_image_for_policy(demo["wrist"][frame], resize),
                                           "state": demo["proprio"][frame]}
                            ev.get_action(cfg, backbone, observation, language, processor, head, projector, True)
                            assert len(start) == 2 and len(original) == 1
                            assert len(action_layers) == len(task_layers) == block_count
                            label = torch.as_tensor(actions[frame:frame + 8].copy(), dtype=torch.float32)
                            label[:, 6] = (1 - label[:, 6]) / 2
                            cache.append((start[0], torch.stack(action_layers), torch.stack(task_layers), start[1],
                                          original[0], label))
                            start.clear()
                            action_layers.clear()
                            task_layers.clear()
                            original.clear()
                        manifest.write(json.dumps({"bucket": bucket, "seed": int(demo.attrs["seed"]),
                                                   "file": str(path.resolve()), "frames": frames}) + "\n")
                with torch.inference_mode(False):
                    records[bucket] = tuple(torch.stack(column).to(device) for column in zip(*cache))
                print("CACHED", bucket, len(cache), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    return records


def loss_for(student, group, anchor, generator):
    indices = torch.randint(group[0].shape[0], (8,), generator=generator, device=group[0].device)
    *features, original, target = (column[indices] for column in group)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = student(*features)
    predicted = predicted.float()
    if anchor:
        return F.smooth_l1_loss(predicted, original.float(), beta=.05)
    motion = F.smooth_l1_loss(predicted[..., :6], target[..., :6], beta=.075)
    grip = F.binary_cross_entropy_with_logits(4 * (predicted[..., 6] - .5), target[..., 6])
    return motion + .1 * grip + .08 * F.l1_loss(predicted[..., 6], target[..., 6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--consistent-teacher", action="store_true")
    options.add_argument("--early-rollin", action="store_true")
    options.add_argument("--native-replay", action="store_true")
    args = parser.parse_args()
    if args.early_rollin:
        run_name, holdout_seed = "early-rollin-training", 65940
        block_count, lr, moving_weight, anchor_weight = 4, 3e-5, 0., .75
    elif args.native_replay:
        run_name, holdout_seed = "native-replay-training", 67240
        block_count, lr, moving_weight, anchor_weight = 4, 3e-5, 1., 0.
    elif args.consistent_teacher:
        run_name, holdout_seed = "consistent-teacher", 65840
        block_count, lr, moving_weight, anchor_weight = 8, 5e-5, 1., 0.
    else:
        run_name, holdout_seed = "head-training", 65740
        block_count, lr, moving_weight, anchor_weight = 2, 2e-5, .5, 1.5
    if (STAGE / "collect-moving.exit").read_text().strip() != "0":
        raise RuntimeError("Moving-table teacher collection did not complete")
    if args.early_rollin and (STAGE / "collect-early.exit").read_text().strip() != "0":
        raise RuntimeError("Early roll-in teacher collection did not complete")
    if args.native_replay and (STAGE / "collect-replay.exit").read_text().strip() != "0":
        raise RuntimeError("Native replay teacher collection did not complete")
    output = STAGE / run_name
    output.mkdir()
    json_record(output / "design.json", {"blocks": block_count, "lr": lr, "moving_weight": moving_weight,
                "anchor_weight": anchor_weight, "schedule": SCHEDULE, "screen_seeds": SCREEN,
                "holdout_seed": holdout_seed})
    source = ROOT / "repaired-experts/T4"
    stage_checkpoint(source, output / "source/T4")
    policy = public_policy(output / "source/T4", "T4", 8)
    _, backbone, head, projector, _ = policy
    backbone.requires_grad_(False)
    head.requires_grad_(False)
    projector.requires_grad_(False)
    task, _ = get_task(3)
    cache = examples(policy, task.language, output / "samples.jsonl", block_count,
                     bool(anchor_weight), args.early_rollin, args.native_replay)
    student = ActionHeadSuffix(head.model, block_count)
    sample = cache["fixed_teacher"]
    with torch.inference_mode():
        torch.testing.assert_close(student(*(column[:1] for column in sample[:4])), sample[4][:1], rtol=0, atol=0)
    student.float().requires_grad_(True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr)
    generator = torch.Generator(device=head.model.fc2.weight.device).manual_seed(401)
    reports = []
    best = None
    for step in range(1, SCHEDULE[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        fixed = loss_for(student, cache["fixed_teacher"], False, generator)
        moving = loss_for(student, cache["moving_teacher"], False, generator) if moving_weight else fixed.new_zeros(())
        anchor = loss_for(student, cache["native_anchor"], True, generator) if anchor_weight else fixed.new_zeros(())
        loss = fixed + moving_weight * moving + anchor_weight * anchor
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        optimizer.step()
        if step % 40 == 0:
            print("TRAIN", step, fixed.item(), moving.item(), anchor.item(), flush=True)
        if step not in SCHEDULE:
            continue
        candidate = output / f"head-{step}"
        checkpoint = candidate / "checkpoint/T4"
        student.install(head.model)
        stage_checkpoint(source, checkpoint, head.state_dict())
        rows = rollout(policy, task, SCREEN, candidate / "screen", task_number=4)
        report = {"step": step, "checkpoint": str(checkpoint), "screen": counts(rows), "development": None}
        if passed(rows, SCREEN, 4):
            rows = rollout(policy, task, DEVELOPMENT[6:], candidate / "development-rest", rows, task_number=4)
            report["development"] = counts(rows)
            score = (min(report["development"].values()), sum(report["development"].values()))
            if passed(rows, DEVELOPMENT, 18) and (best is None or score > best[0]):
                best = (score, checkpoint)
        reports.append(report)
        json_record(candidate / "outcome.json", report)
        json_record(output / "development.json", reports)
    outcome = {"task": 4, "candidates": reports, "status": "development_below_gate"}
    if best:
        outcome["holdout"] = holdout(output, 4, best[1], holdout_seed)
        outcome["status"] = outcome["holdout"]["status"]
    json_record(output / "outcome.json", outcome)


if __name__ == "__main__":
    main()
