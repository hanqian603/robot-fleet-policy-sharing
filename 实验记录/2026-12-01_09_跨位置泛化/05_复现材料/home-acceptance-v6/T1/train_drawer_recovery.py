"""Distill successful closed-loop drawer recoveries into the native H8 action head."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from drawer_rollin import COLLECTION, DEVELOPMENT_CONTROLS, DEVELOPMENT_FAILURES, ROOT
from hook_rollin import HOOK_SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adapt_output_layer import counts, passed, rollout, stage_checkpoint
from qualify_experts import public_policy
from run_home_acceptance import holdout, json_record, weights
from stations import get_task
from train_bottle_head import ActionHeadSuffix


DEVELOPMENT = tuple(range(65400, 65420))
SCREEN = tuple(sorted(DEVELOPMENT_FAILURES + DEVELOPMENT_CONTROLS))
HOLDOUT_START = 65700
BLOCKS = 2
SCHEDULE = (120, 320)


def training_frames(actions, recovery, engagement=None):
    if not recovery:
        return np.linspace(0, len(actions) - 8, 6, dtype=int).tolist()
    close = engagement if engagement is not None else int(np.flatnonzero(actions[:, 6] > 0)[0])
    return sorted({min(max(0, frame), len(actions) - 8)
                   for frame in (0, 4, 8, close - 4, close, close + 8, close + 18, close + 24)})


def cache_examples(policy, language, path, groups, recovery_seeds):
    from experiments.robot.libero import run_libero_eval as ev
    from experiments.robot.openvla_utils import resize_image_for_policy

    cfg, backbone, head, projector, processor = policy
    start, move, task, original = [], [], [], []
    blocks = head.model.mlp_resnet_blocks[-BLOCKS:]

    def first(module, args, kwargs):
        start.extend(value[0].detach().cpu().clone() for value in (args[0], kwargs["p"]))

    def context(module, args, kwargs):
        move.append(kwargs["h_a"][0].detach().cpu().clone())
        task.append(kwargs["h_t"][0].detach().cpu().clone())

    def final(module, args, output):
        original.append(output[0].detach().cpu().clone())

    hooks = [blocks[0].register_forward_pre_hook(first, with_kwargs=True),
             head.model.fc2.register_forward_hook(final)]
    hooks.extend(block.register_forward_pre_hook(context, with_kwargs=True) for block in blocks)
    resize = ev.get_image_resize_size(cfg)
    result = {}
    try:
        with path.open("x", encoding="utf-8") as manifest:
            for bucket, files in groups.items():
                rows = []
                for file in files:
                    with h5py.File(file, "r") as demo:
                        assert demo.attrs["station"] == 1 and demo.attrs["success"] == 1
                        actions = demo["action"][:]
                        recovery = bucket == "recovery"
                        seed = int(demo.attrs["seed"])
                        if recovery:
                            assert seed in recovery_seeds and demo.attrs["teacher_success"] == 1
                        else:
                            assert seed in range(50000, 60000)
                        frames = training_frames(actions, recovery, demo.attrs.get("engagement_frame"))
                        for frame in frames:
                            inputs = {"full_image": resize_image_for_policy(demo["front"][frame], resize),
                                      "wrist_image": resize_image_for_policy(demo["wrist"][frame], resize),
                                      "state": demo["proprio"][frame]}
                            with torch.no_grad():
                                ev.get_action(cfg, backbone, inputs, language, processor, head, projector, True)
                            assert len(start) == 2 and len(move) == len(task) == BLOCKS and len(original) == 1
                            labels = torch.as_tensor(actions[frame:frame + 8].copy(), dtype=torch.float32)
                            labels[:, 6] = (1 - labels[:, 6]) / 2
                            rows.append((start[0], torch.stack(move), torch.stack(task),
                                         start[1], original[0], labels))
                            start.clear()
                            move.clear()
                            task.clear()
                            original.clear()
                        manifest.write(json.dumps(dict(bucket=bucket, seed=seed, file=str(file), frames=frames)) + "\n")
                        manifest.flush()
                result[bucket] = tuple(torch.stack(column).to("cuda") for column in zip(*rows))
                print("CACHED", bucket, len(rows), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    return result


def training_loss(student, group, generator, *, correction=False):
    indices = torch.randint(len(group[0]), (8,), generator=generator, device=group[0].device)
    *features, original, target = (column[indices] for column in group)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = student(*features)
    predicted, original = predicted.float(), original.float()
    if not correction:
        return F.smooth_l1_loss(predicted, original, beta=.05)
    cap = predicted.new_tensor([.35, .35, .30, .20, .20, .20])
    base_motion = original[..., :6]
    motion_target = base_motion + (target[..., :6] - base_motion).clamp(-cap, cap)
    motion = F.smooth_l1_loss(predicted[..., :6], motion_target, beta=.06)
    grip = F.smooth_l1_loss(predicted[..., 6], target[..., 6], beta=.10)
    return motion + .16 * grip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed-grip", action="store_true")
    args = parser.parse_args()
    work = Path(__file__).resolve().parent
    output = work / ("suffix-recovery" if args.closed_grip else "suffix-hook")
    output.mkdir()
    base = ROOT / "home-acceptance-v4/T1/round-1/checkpoint/T1"
    data = ROOT / "home-acceptance-v4/T1/round-1/data"
    source_hashes = weights(base)
    recovery = work / ("rollin" if args.closed_grip else "hook-rollin")
    recovery_seeds = COLLECTION if args.closed_grip else HOOK_SEEDS
    groups = {"recovery": sorted(recovery.glob("recovery-*.h5")),
              "moving_anchor": sorted((data / "moving_table/T1").glob("goal-*.h5")),
              "fixed_anchor": sorted((data / "fixed_table/T1").glob("goal-*.h5"))}
    assert len(groups["recovery"]) >= 16 and len(groups["moving_anchor"]) == len(groups["fixed_anchor"]) == 24
    assert not set(recovery_seeds).intersection(DEVELOPMENT + tuple(range(HOLDOUT_START, HOLDOUT_START + 20)))
    json_record(output / "design.json", dict(base=str(base), base_sha256=source_hashes,
                blocks=BLOCKS, horizon=8, optimizer="AdamW", lr=2e-5, schedule=SCHEDULE,
                screen=SCREEN, development=DEVELOPMENT, holdout_start=HOLDOUT_START,
                fixed_anchor_weight=.45, moving_anchor_weight=1.50,
                teacher="reference-closed-grip" if args.closed_grip else "native-open-hook",
                collection_only_pose_teacher=True, source_counts={key: len(files) for key, files in groups.items()}))
    path = output / "source/T1"
    stage_checkpoint(base, path)
    policy = public_policy(path, "T1", 8)
    _, backbone, head, projector, _ = policy
    backbone.requires_grad_(False)
    head.requires_grad_(False)
    projector.requires_grad_(False)
    task, _ = get_task(0)
    cache = cache_examples(policy, task.language, output / "samples.jsonl", groups, recovery_seeds)
    student = ActionHeadSuffix(head.model, BLOCKS)
    parity = cache["recovery"]
    with torch.no_grad():
        torch.testing.assert_close(student(*(column[:1] for column in parity[:4])), parity[4][:1], rtol=0, atol=0)
    student.float().requires_grad_(True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-5)
    rng = torch.Generator(device="cuda").manual_seed(166401)
    reports = []
    best = None
    for step in range(1, SCHEDULE[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        recovery = training_loss(student, cache["recovery"], rng, correction=True)
        moving = training_loss(student, cache["moving_anchor"], rng)
        fixed = training_loss(student, cache["fixed_anchor"], rng)
        loss = recovery + 1.50 * moving + .45 * fixed
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        optimizer.step()
        if step in (1, 40, 80) or step % 40 == 0:
            print("TRAIN", step, recovery.item(), moving.item(), fixed.item(), flush=True)
        if step not in SCHEDULE:
            continue
        candidate = output / f"head-{step}"
        checkpoint = candidate / "checkpoint/T1"
        student.install(head.model)
        stage_checkpoint(base, checkpoint, head.state_dict())
        actual = weights(checkpoint)
        assert actual["action_head--checkpoint.pt"] != source_hashes["action_head--checkpoint.pt"]
        json_record(candidate / "weights.json", dict(checkpoint=str(checkpoint), sha256=actual))
        rows = rollout(policy, task, SCREEN, candidate / "screen")
        report = dict(step=step, checkpoint=str(checkpoint), screen=counts(rows), development=None)
        if passed(rows, SCREEN, 6):
            rest = tuple(seed for seed in DEVELOPMENT if seed not in SCREEN)
            rows = rollout(policy, task, rest, candidate / "development-rest", rows)
            report["development"] = counts(rows)
            if passed(rows, DEVELOPMENT, 18):
                best = checkpoint
        reports.append(report)
        json_record(candidate / "outcome.json", report)
        json_record(output / "development.json", reports)
        if best:
            break

    outcome = dict(task=1, status="development_below_gate", candidates=reports)
    if best:
        del policy, backbone, head, projector, student, cache, parity, optimizer
        torch.cuda.empty_cache()
        outcome["status"] = "holdout_running"
        json_record(output / "outcome.json", outcome)
        receipt = holdout(output, 1, best, HOLDOUT_START)
        outcome.update(receipt)
    json_record(output / "outcome.json", outcome)
    print("T1_FINAL", json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
