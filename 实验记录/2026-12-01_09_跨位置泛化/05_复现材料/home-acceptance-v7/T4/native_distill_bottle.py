"""Train two native T4 action-head blocks on verified H8 recovery trajectories."""

import argparse
import gc
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from torch.nn import functional as F

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
V6 = ROOT / "home-acceptance-v6"
SOURCE = V6 / "T4/native-lora/model/T4"
sys.path[:0] = [str(ROOT), str(ROOT / "home-acceptance"),
                str(ROOT / "home-acceptance-v5/T1"), str(V6)]

from adapt_output_layer import counts, passed, rollout, stage_checkpoint
from experiments.robot import openvla_utils
from experiments.robot.libero import run_libero_eval as ev
from qualify_experts import public_policy
from run_home_acceptance import holdout, json_record, weights
from stations import TASKS, get_task
from train_bottle_head import ActionHeadSuffix


HORIZON = 8
BLOCKS = 2
HEAD = "action_head--checkpoint.pt"
DEVELOPMENT = tuple(range(65440, 65460))
SCREEN = (65442, 65443, 65445, 65448, 65449, 65450, 65457, 65459)
HOLDOUT = 68340
STEPS = (90, 210, 360)
DATA = {
    "moving_anchor": ("fresh-moving/moving_table/T4", "goal-*.h5", range(58680, 58880), 2.0),
    "fixed_anchor": ("fresh-native/fixed_table/T4", "goal-*.h5", range(58890, 59090), 1.2),
    "grasp": ("failed-native-corrections/fixed_table/T4", "placement-*.h5", range(68100, 68196), 1.65),
    "release": ("failed-native-corrections/fixed_table/T4", "placement-*.h5", range(68100, 68196), 1.05),
    "placement": ("placement-recovery/fixed_table/T4", "placement-*.h5", range(67800, 67860), .85),
    "replay": (V6 / "T4/native-replays/fixed_table/T4", "replay-*.h5", range(67000, 67048), .35),
    "approach": (V6 / "T4/native-recovery/fixed_table/T4", "replay-*.h5", range(67400, 67448), .55),
    "rack": ("rack-position-corrections/fixed_table/T4", "rack-*.h5", range(68400, 68490), 0.),
}


def split_training(scales):
    groups = {}
    for name, (folder, pattern, _, _) in DATA.items():
        if not scales[name]:
            continue
        paths = sorted((WORK / folder).glob(pattern))
        if name == "fixed_anchor":
            assert len(paths) == 48
            paths = paths[::2]
        if name == "moving_anchor":
            assert len(paths) >= 16
        if name == "placement":
            assert len(paths) == 24
        if name == "rack":
            assert len(paths) >= 12
        if name in ("replay", "approach"):
            assert len(paths) == 32
            paths = paths[::2]
        if name in ("grasp", "release"):
            qualified = []
            for path in paths:
                with h5py.File(path, "r") as demo:
                    if demo.attrs["correction_phase"] == name:
                        qualified.append(path)
            paths = qualified
        groups[name] = paths
    assert groups["grasp"], "Failure-origin grasp data are required"
    return groups


def windows(actions, bucket):
    last = len(actions) - HORIZON
    if last < 0:
        return []
    closure = np.flatnonzero(actions[:, 6] > 0)
    close = int(closure[0]) if len(closure) else last // 2
    if bucket.endswith("anchor"):
        choices = (16, close - 24, close - 8, close, close + 16, close + 32, last)
        return sorted({max(0, min(position, last)) // HORIZON * HORIZON for position in choices})
    if bucket in ("grasp", "approach", "replay"):
        choices = (0, close - 12, close - 6, close, close + 8, close + 20, last)
        return sorted({min(max(0, position), last) for position in choices})
    if bucket == "rack":
        opening = np.flatnonzero(actions[:, 6] < 0)
        release = int(opening[0]) if len(opening) else len(actions)
        choices = (0, 8, release - 8, release - 4, release, last)
        return sorted({min(max(0, position), last) for position in choices})
    return sorted({0, last // 3, 2 * last // 3, last})


def cache_examples(policy, task, groups, manifest_path):
    cfg, backbone, head, projector, processor = policy
    norm = backbone.norm_stats["T4"]["action"]
    assert norm["q01"] == [-1.] * 6 + [0.] and norm["q99"] == [1.] * 7
    assert norm["mask"] == [True] * 6 + [False]
    blocks = head.model.mlp_resnet_blocks[-BLOCKS:]
    start, move, scene, native = [], [], [], []

    def first(module, args, kwargs):
        start.extend(item[0].detach().cpu().clone() for item in (args[0], kwargs["p"]))

    def context(module, args, kwargs):
        move.append(kwargs["h_a"][0].detach().cpu().clone())
        scene.append(kwargs["h_t"][0].detach().cpu().clone())

    def final(module, args, output):
        native.append(output[0].detach().cpu().clone())

    hooks = [blocks[0].register_forward_pre_hook(first, with_kwargs=True),
             head.model.fc2.register_forward_hook(final)]
    hooks.extend(block.register_forward_pre_hook(context, with_kwargs=True) for block in blocks)
    resize = ev.get_image_resize_size(cfg)
    cached = {}
    try:
        with torch.no_grad(), manifest_path.open("x", encoding="utf-8") as manifest:
            for bucket, paths in groups.items():
                rows = []
                for path in paths:
                    with h5py.File(path, "r") as demo:
                        attrs = demo.attrs
                        seed = int(attrs["seed"])
                        layout = "moving_table" if bucket == "moving_anchor" else "fixed_table"
                        assert (attrs["station"], attrs["task"], attrs["layout"]) == (4, TASKS[3], layout)
                        assert attrs["state_format"] == "libero_goal" and attrs["success"] == 1
                        assert seed in DATA[bucket][2] and seed not in DEVELOPMENT
                        assert seed not in range(HOLDOUT, HOLDOUT + 20) and seed not in range(64000, 64008)
                        actions = demo["action"][:]
                        frames = windows(actions, bucket)
                        for offset in frames:
                            inputs = {
                                "full_image": openvla_utils.resize_image_for_policy(demo["front"][offset], resize),
                                "wrist_image": openvla_utils.resize_image_for_policy(demo["wrist"][offset], resize),
                                "state": demo["proprio"][offset],
                            }
                            ev.get_action(cfg, backbone, inputs, task.language, processor, head, projector, True)
                            assert len(start) == 2 and len(move) == len(scene) == BLOCKS and len(native) == 1
                            label = torch.from_numpy(actions[offset:offset + HORIZON].astype(np.float32))
                            label[:, 6] = (1 - label[:, 6]) / 2
                            if bucket.endswith("anchor"):
                                torch.testing.assert_close(native[0][:, :6].float(), label[:, :6], rtol=0, atol=.004)
                                torch.testing.assert_close(native[0][:, 6] > .5, label[:, 6] > .5, rtol=0, atol=0)
                            rows.append((start[0], torch.stack(move), torch.stack(scene), start[1], native[0], label))
                            start.clear()
                            move.clear()
                            scene.clear()
                            native.clear()
                        manifest.write(json.dumps(dict(bucket=bucket, path=str(path), seed=seed, frames=frames,
                                                       prefix=int(attrs.get("prefix_steps", 0)))) + "\n")
                        manifest.flush()
                if rows:
                    cached[bucket] = tuple(torch.stack(column) for column in zip(*rows))
                print("CACHED", bucket, len(rows), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    return cached


def objective(student, group, generator, bucket):
    indices = torch.randint(len(group[0]), (8,), generator=generator)
    *features, prior, target = (column[indices].to("cuda") for column in group)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = student(*features)
    output, prior = output.float(), prior.float()
    if bucket.endswith("anchor"):
        return F.smooth_l1_loss(output, prior, beta=.04)
    cap = output.new_tensor([.25, .25, .25, .14, .14, .14])
    desired = prior[..., :6] + (target[..., :6] - prior[..., :6]).clamp(-cap, cap)
    grip = prior[..., 6]
    grip_target = torch.where(target[..., 6] > .5, grip.clamp(min=.7), grip.clamp(max=.3))
    return (F.smooth_l1_loss(output[..., :6], desired, beta=.05)
            + .16 * F.smooth_l1_loss(output[..., 6], grip_target, beta=.08))


def score(policy, task, candidate):
    rows = rollout(policy, task, SCREEN, candidate / "screen", task_number=4)
    info = dict(screen=counts(rows), development=None, passed=False)
    if passed(rows, SCREEN, len(SCREEN) - 2):
        rest = tuple(seed for seed in DEVELOPMENT if seed not in SCREEN)
        rows = rollout(policy, task, rest, candidate / "development-rest", rows, task_number=4)
        info.update(development=counts(rows), passed=passed(rows, DEVELOPMENT, 18))
    info["misses"] = {layout: [seed for seed, row in sorted(layout_rows.items()) if not row["success"]]
                      for layout, layout_rows in rows.items()}
    return info


def qualified_already():
    for folder in (ROOT / f"home-acceptance-v{version}/T4" for version in range(4, 8)):
        for receipt in folder.rglob("holdout-*.json"):
            record = json.loads(receipt.read_text())
            if record.get("task") == 4 and record.get("status") == "passed":
                return str(receipt)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="native-distill")
    parser.add_argument("--steps", type=int, nargs="+", default=list(STEPS))
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--rack-weight", type=float, default=0.)
    parser.add_argument("--placement-weight", type=float, default=DATA["placement"][-1])
    parser.add_argument("--release-weight", type=float, default=DATA["release"][-1])
    config = parser.parse_args()
    assert config.steps == sorted(set(config.steps)) and min(config.steps) >= 1
    assert config.name.startswith("native-distill")
    out = WORK / config.name
    out.mkdir()
    scales = {name: fields[-1] for name, fields in DATA.items()}
    scales.update(rack=config.rack_weight, placement=config.placement_weight, release=config.release_weight)
    assert all(scale >= 0. for scale in scales.values())
    groups = split_training(scales)
    before = weights(SOURCE)
    json_record(out / "design.json", dict(
        task=4, source=str(SOURCE), source_sha256=before, horizon=HORIZON, blocks=BLOCKS,
        learning_rate=config.learning_rate, steps=config.steps, clip=(.25, .25, .25, .14, .14, .14),
        screen=SCREEN, development=DEVELOPMENT, holdout=tuple(range(HOLDOUT, HOLDOUT + 20)),
        group_file_counts={name: len(paths) for name, paths in groups.items()}, weights=scales,
    ))
    openvla_utils.update_auto_map = lambda _: None
    openvla_utils.check_model_logic_mismatch = lambda _: None
    checkpoint = out / "source-view/T4"
    stage_checkpoint(SOURCE, checkpoint)
    policy = public_policy(checkpoint, "T4", HORIZON)
    _, backbone, head, projector, _ = policy
    for module in (backbone, head, projector):
        module.requires_grad_(False)
    task, _ = get_task(3)
    cache = cache_examples(policy, task, groups, out / "samples.jsonl")
    student = ActionHeadSuffix(head.model, BLOCKS)
    parity = cache["moving_anchor"]
    with torch.no_grad():
        torch.testing.assert_close(student(*(column[:1].to("cuda") for column in parity[:4])),
                                   parity[4][:1].to("cuda"), rtol=0, atol=0)
    student.float().requires_grad_(True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(168340)
    history, best = [], None
    for step in range(1, max(config.steps) + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        for name, group in cache.items():
            loss = scales[name] * objective(student, group, generator, name)
            assert torch.isfinite(loss)
            loss.backward()
            losses[name] = loss.item()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 30 == 0:
            print("TRAIN", step, losses, flush=True)
        if step in config.steps:
            candidate = out / f"step-{step}"
            checkpoint = candidate / "checkpoint/T4"
            student.install(head.model)
            stage_checkpoint(SOURCE, checkpoint, head.state_dict())
            digest = weights(checkpoint)
            assert all(digest[name] == before[name] for name in digest if name != HEAD)
            assert digest[HEAD] != before[HEAD]
            json_record(candidate / "weights.json", dict(checkpoint=str(checkpoint), sha256=digest))
            report = dict(step=step, checkpoint=str(checkpoint), **score(policy, task, candidate))
            history.append(report)
            json_record(candidate / "outcome.json", report)
            json_record(out / "development.json", history)
            if report["passed"]:
                best = checkpoint
                break
    result = dict(task=4, status="development_below_gate", candidates=history)
    if best:
        prior = qualified_already()
        if prior:
            result.update(status="earlier_candidate_qualified", earlier_receipt=prior, checkpoint=str(best))
        else:
            del policy, backbone, head, projector, module, student, cache, parity, optimizer, loss
            gc.collect()
            torch.cuda.empty_cache()
            result.update(status="holdout_running", checkpoint=str(best))
            json_record(out / "outcome.json", result)
            result.update(holdout(out, 4, best, HOLDOUT))
    json_record(out / "outcome.json", result)
    print("T4_NATIVE_DISTILL_OUTCOME", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
