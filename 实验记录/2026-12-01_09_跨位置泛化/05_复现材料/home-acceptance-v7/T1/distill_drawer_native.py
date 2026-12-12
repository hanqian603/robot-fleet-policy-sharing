"""Distill successful native T1 branches into one dual-camera H8 checkpoint."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from collect_drawer_native import ALTERNATE, FIXED, HEAD, HORIZON, MOVING, ROOT, SOURCE, WORK

sys.path.insert(0, str(ROOT / "home-acceptance-v6"))

from adapt_output_layer import counts, passed, rollout, stage_checkpoint
from experiments.robot import openvla_utils
from experiments.robot.libero import run_libero_eval as ev
from qualify_experts import public_policy
from replay_drawer_native import REPLAY
from run_home_acceptance import holdout, json_record, weights
from stations import get_task
from train_bottle_head import ActionHeadSuffix


DEVELOPMENT = tuple(range(65400, 65420))
SCREEN = (65401, 65406, 65409, 65411, 65413, 65415, 65417, 65419)
HOLDOUT = 65700
SECOND_HOLDOUT = 65800
SCHEDULE = (80, 200, 360)
BLOCKS = 3


def groups_for(directory):
    files = {
        "moving_anchor": sorted((directory / "moving_table").glob("hook-*.h5")),
        "fixed_anchor": sorted((directory / "fixed_table").glob("hook-*.h5")),
        "branch": sorted((directory / "fixed_table").glob("branch-*.h5")),
    }
    preferred = {int(path.stem.split("-")[1]) for path in files["fixed_anchor"] + files["branch"]}
    files["source"] = [path for path in sorted((directory / "fixed_table").glob("source-*.h5"))
                       if int(path.stem.split("-")[1]) not in preferred]
    return files


def frames_for(steps, cut, bucket):
    bound = steps - HORIZON
    if bucket in ("branch", "rescue"):
        return [offset for offset in range(0, 80, HORIZON) if offset <= bound]
    if bucket == "replay":
        central = {step for step in range(48, 145, 16) if step <= bound}
        across = {(int(step) // HORIZON) * HORIZON for step in np.linspace(16, bound, 8)}
        return sorted(central | across)
    if bucket == "source":
        return [step for step in range(40, 145, HORIZON) if step <= bound]
    choices = (16, 40, 64, 72, 80, 88, 104, 120)
    return sorted({min(step - cut, bound // HORIZON * HORIZON) for step in choices if step >= cut})


def cache_examples(policy, language, files, manifest_path):
    cfg, backbone, head, projector, processor = policy
    stats = backbone.norm_stats["T1"]["action"]
    assert stats["q01"] == [-1.0] * 6 + [0.0]
    assert stats["q99"] == [1.0] * 7 and stats["mask"] == [True] * 6 + [False]
    blocks = head.model.mlp_resnet_blocks[-BLOCKS:]
    start, move, task, original = [], [], [], []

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
    samples = {}
    try:
        with manifest_path.open("x", encoding="utf-8") as manifest:
            for bucket, paths in files.items():
                columns = []
                for path in paths:
                    with h5py.File(path, "r") as demo:
                        attrs = demo.attrs
                        assert attrs["station"] == 1 and attrs["success"] == attrs["teacher_success"] == 1
                        assert attrs["horizon"] == HORIZON and attrs["state_format"] == "libero_goal"
                        seed, cut = int(attrs["seed"]), int(attrs["handoff_step"])
                        valid_seeds = {"moving_anchor": MOVING, "replay": REPLAY}.get(bucket, FIXED)
                        assert seed in valid_seeds
                        assert seed not in DEVELOPMENT
                        assert all(not first <= seed < first + 20 for first in (HOLDOUT, SECOND_HOLDOUT))
                        assert seed not in range(64000, 64008)
                        actions = demo["action"][:]
                        frames = frames_for(len(actions), cut, bucket)
                        assert frames and min(frames) >= 0
                        for frame in frames:
                            observation = {
                                "full_image": openvla_utils.resize_image_for_policy(demo["front"][frame], resize),
                                "wrist_image": openvla_utils.resize_image_for_policy(demo["wrist"][frame], resize),
                                "state": demo["proprio"][frame],
                            }
                            with torch.no_grad():
                                ev.get_action(cfg, backbone, observation, language, processor, head, projector, True)
                            assert len(start) == 2 and len(move) == len(task) == BLOCKS and len(original) == 1
                            labels = torch.as_tensor(actions[frame:frame + HORIZON].copy(), dtype=torch.float32)
                            labels[:, 6] = (1 - labels[:, 6]) / 2
                            if bucket.endswith("anchor"):
                                np.testing.assert_array_equal(original[0][:, 6].float().numpy() > .5,
                                                              labels[:, 6].numpy() > .5)
                                torch.testing.assert_close(original[0][:, :6].float(), labels[:, :6], rtol=0,
                                                           atol=.004)
                            columns.append((start[0], torch.stack(move), torch.stack(task),
                                            start[1], original[0], labels))
                            start.clear()
                            move.clear()
                            task.clear()
                            original.clear()
                        manifest.write(json.dumps(dict(bucket=bucket, seed=seed, file=str(path), frames=frames)) + "\n")
                        manifest.flush()
                if columns:
                    samples[bucket] = tuple(torch.stack(column) for column in zip(*columns))
                print("CACHED", bucket, len(columns), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    return samples


def loss_for(student, group, generator, weight, bucket):
    idx = torch.randint(group[0].shape[0], (8,), generator=generator)
    *features, baseline, target = (column[idx].to("cuda") for column in group)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = student(*features)
    predicted, baseline = predicted.float(), baseline.float()
    if bucket.endswith("anchor"):
        return weight * F.smooth_l1_loss(predicted, baseline, beta=.04)
    cap = predicted.new_tensor([.25, .25, .25, .14, .14, .14])
    desired = baseline[..., :6] + (target[..., :6] - baseline[..., :6]).clamp(-cap, cap)
    predicted_grip = predicted[..., 6]
    baseline_grip = baseline[..., 6]
    target_grip = torch.where(target[..., 6] > .5, baseline_grip.clamp(min=.7), baseline_grip.clamp(max=.3))
    return weight * (F.smooth_l1_loss(predicted[..., :6], desired, beta=.05)
                     + .16 * F.smooth_l1_loss(predicted_grip, target_grip, beta=.08))


def validate(policy, task, output):
    rows = rollout(policy, task, SCREEN, output / "screen")
    report = dict(screen=counts(rows), development=None)
    if passed(rows, SCREEN, len(SCREEN) - 2):
        remaining = tuple(seed for seed in DEVELOPMENT if seed not in SCREEN)
        rows = rollout(policy, task, remaining, output / "development-rest", rows)
        report.update(development=counts(rows), passed=passed(rows, DEVELOPMENT, 18))
    else:
        report["passed"] = False
    report["misses"] = {layout: [seed for seed, row in sorted(values.items()) if not row["success"]]
                        for layout, values in rows.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="distill-native")
    parser.add_argument("--collection", default="paired-native")
    parser.add_argument("--step", type=int, nargs="+", default=list(SCHEDULE))
    parser.add_argument("--moving-anchor", type=float, default=1.8)
    parser.add_argument("--fixed-anchor", type=float, default=1.1)
    parser.add_argument("--branch", type=float, default=1.0)
    parser.add_argument("--source", type=float, default=.65)
    parser.add_argument("--replay-weight", type=float)
    parser.add_argument("--rescue-weight", type=float, default=0.)
    parser.add_argument("--holdout-seed", type=int, choices=(HOLDOUT, SECOND_HOLDOUT), default=HOLDOUT)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    config = parser.parse_args()
    assert config.step == sorted(set(config.step)) and min(config.step) > 0
    directory = WORK / config.collection
    files = groups_for(directory)
    assert len(files["moving_anchor"]) >= 12 and len(files["fixed_anchor"]) >= 12
    replays = sorted((WORK / "replay-native/fixed_table").glob("replay-*.h5"))
    replay_weight = config.replay_weight if config.replay_weight is not None else (1.35 if len(replays) >= 16 else 0.)
    assert len(files["branch"]) + len(files["source"]) >= 4 or replay_weight >= 1
    out = WORK / config.name
    out.mkdir()
    scales = {"moving_anchor": config.moving_anchor, "fixed_anchor": config.fixed_anchor,
              "branch": config.branch, "source": config.source, "replay": replay_weight,
              "rescue": config.rescue_weight}
    assert all(scale >= 0 for scale in scales.values())
    assert any(scales[bucket] > 0 for bucket in ("branch", "source", "replay", "rescue"))
    if replay_weight:
        assert replay_weight > 0 and len(replays) >= 16
        files["replay"] = replays
    if config.rescue_weight:
        files["rescue"] = sorted((WORK / "rescue-native/fixed_table").glob("rescue-*.h5"))
        assert len(files["rescue"]) >= 12
    files = {name: paths for name, paths in files.items() if scales[name] > 0}
    reference = weights(SOURCE)
    source = weights(ALTERNATE)
    assert all(reference[name] == source[name] for name in reference if name not in (HEAD, "config.json"))
    json_record(out / "design.json", dict(
        task=1, horizon=HORIZON, source=str(SOURCE), source_sha256=reference, alternate=str(ALTERNATE),
        alternate_sha256=source, learning_rate=config.learning_rate, steps=config.step, blocks=BLOCKS,
        group_weights=scales, group_files={name: len(paths) for name, paths in files.items()},
        screen=SCREEN, development=DEVELOPMENT, holdout=tuple(range(config.holdout_seed, config.holdout_seed + 20)),
    ))
    openvla_utils.update_auto_map = lambda _: None
    openvla_utils.check_model_logic_mismatch = lambda _: None
    view = out / "source-view/T1"
    stage_checkpoint(SOURCE, view)
    policy = public_policy(view, "T1", HORIZON)
    _, backbone, head, projector, _ = policy
    for module in (backbone, head, projector):
        module.requires_grad_(False)
    task, _ = get_task(0)
    cache = cache_examples(policy, task.language, files, out / "samples.jsonl")
    student = ActionHeadSuffix(head.model, BLOCKS)
    sample = cache["moving_anchor"]
    with torch.no_grad():
        torch.testing.assert_close(student(*(column[:1].to("cuda") for column in sample[:4])),
                                   sample[4][:1].to("cuda"), rtol=0, atol=0)
    student.float().requires_grad_(True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    rng = torch.Generator().manual_seed(167600)
    reports = []
    selected = None
    for step in range(1, max(config.step) + 1):
        optimizer.zero_grad(set_to_none=True)
        parts = {bucket: loss_for(student, group, rng, scales[bucket], bucket) for bucket, group in cache.items()}
        value = sum(parts.values())
        assert torch.isfinite(value)
        value.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 40 == 0:
            print("TRAIN", step, {name: loss.item() for name, loss in parts.items()}, flush=True)
        if step in config.step:
            candidate = out / f"step-{step}"
            checkpoint = candidate / "checkpoint/T1"
            student.install(head.model)
            stage_checkpoint(SOURCE, checkpoint, head.state_dict())
            hashes = weights(checkpoint)
            assert all(hashes[name] == reference[name] for name in hashes if name != HEAD)
            assert hashes[HEAD] != reference[HEAD]
            json_record(candidate / "weights.json", dict(checkpoint=str(checkpoint), sha256=hashes))
            report = dict(step=step, checkpoint=str(checkpoint), **validate(policy, task, candidate))
            reports.append(report)
            json_record(candidate / "outcome.json", report)
            json_record(out / "development.json", reports)
            if report["passed"]:
                selected = checkpoint
                break
    outcome = dict(task=1, status="development_below_gate", candidates=reports)
    if selected:
        del policy, backbone, head, projector, student, cache, sample, optimizer, parts, value, module
        torch.cuda.empty_cache()
        outcome.update(status="holdout_running", checkpoint=str(selected))
        json_record(out / "outcome.json", outcome)
        outcome.update(holdout(out, 1, selected, config.holdout_seed))
    json_record(out / "outcome.json", outcome)
    print("T1_OUTCOME", json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
