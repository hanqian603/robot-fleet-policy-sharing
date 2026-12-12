"""T1 fixed-table correction with a frozen native VLA and moving-table anchors."""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path


LAYOUTS = ("moving_table", "fixed_table")
DEVELOPMENT = tuple(range(65400, 65420))
SCREEN = (65400, 65401, 65404, 65406, 65408, 65410, 65413, 65418)
HOLDOUT = tuple(range(65700, 65720))
CANDIDATES = ((0.30, "residual-030"), (0.65, "residual-065"))
CHANNEL_CANDIDATES = ((.45, "translation-045", slice(0, 3)), (.45, "rotation-grip-045", slice(3, 7)))
WEIGHTS = ("model.safetensors", "action_head--checkpoint.pt", "proprio_projector--checkpoint.pt",
           "dataset_statistics.json", "config.json")


def passed(rows, seeds, minimum):
    return all(set(rows.get(layout, {})) == set(seeds)
               and sum(row["success"] for row in rows[layout].values()) >= minimum
               for layout in LAYOUTS)


def counts(rows):
    return {layout: sum(row["success"] for row in rows[layout].values()) for layout in LAYOUTS}


def blend_output_channels(layer, teacher, student, scale, channels):
    import torch

    assert layer.weight.shape[0] == 7
    with torch.no_grad():
        layer.weight.copy_(teacher.weight)
        layer.bias.copy_(teacher.bias)
        layer.weight[channels].copy_(torch.lerp(teacher.weight[channels], student.weight[channels], scale))
        layer.bias[channels].copy_(torch.lerp(teacher.bias[channels], student.bias[channels], scale))


def stage_checkpoint(source, output, state=None):
    import torch

    output.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if not path.is_file() or ".back." in path.name or path.suffix in (".jsonl", ".py"):
            continue
        if path.name in ("action_queries.pt", "training.json"):
            continue
        target = output / path.name
        if path.name == "config.json":
            shutil.copy2(path, target)
        elif path.name == "action_head--checkpoint.pt" and state is not None:
            torch.save({name: tensor.detach().cpu() for name, tensor in state.items()}, target)
        else:
            target.symlink_to(path.resolve(strict=True))


def extract_examples(policy, data, language, work):
    import h5py
    import numpy as np
    import torch
    from experiments.robot.libero import run_libero_eval as ev
    from experiments.robot.openvla_utils import resize_image_for_policy
    from stations import TASKS

    cfg, model, head, projector, processor = policy
    action = model.norm_stats["T1"]["action"]
    assert action["q01"] == [-1.0] * 6 + [0.0]
    assert action["q99"] == [1.0] * 7 and action["mask"] == [True] * 6 + [False]
    layer = head.model.fc2
    captured = []

    def capture(module, inputs, output):
        captured.append((inputs[0][0].float().cpu(), output[0].float().cpu()))

    examples = {"fixed_correction": [], "fixed_anchor": [], "moving_anchor": []}
    sources = (
        ("fixed_table", "correction", "fixed_correction", 48),
        ("fixed_table", "goal", "fixed_anchor", 24),
        ("moving_table", "goal", "moving_anchor", 24),
    )
    resize = ev.get_image_resize_size(cfg)
    handle = layer.register_forward_hook(capture)
    try:
        with (work / "sampled-training-frames.jsonl").open("x", encoding="utf-8") as manifest:
            for layout, prefix, bucket, expected in sources:
                paths = sorted((data / layout / "T1").glob(f"{prefix}-*.h5"))
                assert len(paths) == expected
                for path in paths:
                    with h5py.File(path, "r") as demo:
                        attrs = demo.attrs
                        assert (attrs["layout"], attrs["task"], int(attrs["station"])) == (layout, TASKS[0], 1)
                        assert attrs["state_format"] == "libero_goal" and int(attrs["success"]) == 1
                        seed = int(attrs["seed"])
                        labels = demo["action"][:].astype(np.float32)
                        if prefix == "correction":
                            assert seed in range(65000, 65200) or seed in range(66000, 66200)
                            assert attrs["outcome"] == "recovered" and attrs["simulator_success"] == 1
                            closure = int(np.flatnonzero(labels[:, 6] > 0)[0])
                            landmarks = (0, 8, closure - 16, closure - 8, closure, closure + 8)
                            frames = sorted({min(max(frame, 0), len(labels) - 8) for frame in landmarks})
                        else:
                            assert seed in range(50000, 60000)
                            frames = np.linspace(0, len(labels) - 8, 5, dtype=int).tolist()
                        for frame in frames:
                            assert frame >= 0
                            observation = {
                                "full_image": resize_image_for_policy(demo["front"][frame], resize),
                                "wrist_image": resize_image_for_policy(demo["wrist"][frame], resize),
                                "state": demo["proprio"][frame],
                            }
                            ev.get_action(cfg, model, observation, language, processor, head, projector, True)
                            assert len(captured) == 1
                            features, baseline = captured.pop()
                            target = labels[frame:frame + 8].copy()
                            target[:, 6] = (1 - target[:, 6]) / 2
                            examples[bucket].append((features.clone(), baseline.clone(), torch.from_numpy(target)))
                        manifest.write(json.dumps(dict(layout=layout, bucket=bucket, seed=seed,
                                                       path=str(path.resolve()), frames=frames)) + "\n")
                print("CACHED", bucket, len(examples[bucket]), flush=True)
    finally:
        handle.remove()
    device = layer.weight.device
    return {bucket: tuple(torch.stack(column).to(device) for column in zip(*rows))
            for bucket, rows in examples.items()}


def fit_output_layer(layer, examples):
    import copy

    import torch
    from torch.nn import functional as F

    teacher = copy.deepcopy(layer).float().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    optimizer = torch.optim.Adam(student.parameters(), lr=3e-5)
    features, original, physical = examples["fixed_correction"]
    cap = original.new_tensor([.20, .20, .20, .12, .12, .12, .25])
    target = original + (physical - original).clamp(-cap, cap)

    for step in range(1, 121):
        optimizer.zero_grad(set_to_none=True)
        correction = F.smooth_l1_loss(student(features), target, beta=.04)
        moving, moving_original, _ = examples["moving_anchor"]
        fixed, fixed_original, _ = examples["fixed_anchor"]
        moving_anchor = F.smooth_l1_loss(student(moving), moving_original, beta=.04)
        fixed_anchor = F.smooth_l1_loss(student(fixed), fixed_original, beta=.04)
        loss = correction + 2 * moving_anchor + fixed_anchor
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        if step in (1, 30, 60, 120):
            print(json.dumps(dict(step=step, fixed_correction=correction.item(),
                                  moving_anchor=moving_anchor.item(), fixed_anchor=fixed_anchor.item())),
                  flush=True)
    return teacher, student


def rollout(policy, task, seeds, directory, rows=None, *, task_number=1):
    from qualify_experts import run
    from stations import Station, Y_CM

    if rows is None:
        rows = {layout: {} for layout in LAYOUTS}
    directory.mkdir(parents=True)
    for layout in LAYOUTS:
        env = Station(task, layout, Y_CM[task_number - 1], 224)
        try:
            with (directory / f"T{task_number}-{layout}.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, ("seed", "success", "steps", "rendered_state_sha256"))
                writer.writeheader()
                for seed in seeds:
                    state = []
                    success, steps, _ = run(env, task_number - 1, task, None, seed, policy, "goal", False,
                                             record_initial=state)
                    row = dict(seed=seed, success=int(success), steps=steps, rendered_state_sha256=state[0])
                    writer.writerow(row)
                    rows[layout][seed] = row
                    stream.flush()
                    print(directory.name, layout, seed, int(success), steps, flush=True)
        finally:
            env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split-action-channels", action="store_true")
    args = parser.parse_args()
    root, work = args.root.resolve(), args.out.resolve()
    sys.path[:0] = [str(root), str(root / "home-acceptance")]

    import torch
    from qualify_experts import public_policy
    from run_home_acceptance import holdout, json_record, sha256
    from stations import get_task

    task, _ = get_task(0)
    v4 = root / "home-acceptance-v4" / "T1"
    source = v4 / "round-1/checkpoint/T1"
    data = v4 / "round-2/data"
    work.mkdir(parents=True)
    source_hashes = {name: sha256(source / name) for name in WEIGHTS}
    variants = CHANNEL_CANDIDATES if args.split_action_channels else tuple(
        (scale, name, slice(0, 7)) for scale, name in CANDIDATES)
    json_record(work / "design.json", dict(
        task=1, source=str(source), source_sha256=source_hashes, data=str(data), horizon=8,
        screen=list(SCREEN), development=list(DEVELOPMENT), holdout=list(HOLDOUT), score_gate=18,
        candidate_residual_scales={name: scale for scale, name, _ in variants},
        candidate_output_rows={name: list(range(7)[channels]) for _, name, channels in variants},
        learning_rate=3e-5, optimizer_steps=120, optimizer="Adam", trainable=["model.fc2.weight", "model.fc2.bias"],
        regularization=dict(moving_anchor=2, fixed_anchor=1), collection_only=True,
    ))
    stage_checkpoint(source, work / "source-view/T1")
    policy = public_policy(work / "source-view/T1", "T1", 8)
    _, backbone, head, projector, _ = policy
    backbone.requires_grad_(False)
    projector.requires_grad_(False)
    head.requires_grad_(False)
    examples = extract_examples(policy, data, task.language, work)
    teacher, student = fit_output_layer(head.model.fc2, examples)
    layer = head.model.fc2
    results = []
    best = None
    for scale, name, channels in variants:
        blend_output_channels(layer, teacher, student, scale, channels)
        assert not torch.equal(layer.weight.float(), teacher.weight)
        candidate = work / name
        checkpoint = candidate / "checkpoint/T1"
        stage_checkpoint(source, checkpoint, head.state_dict())
        hashes = {**source_hashes, "action_head--checkpoint.pt": sha256(checkpoint / "action_head--checkpoint.pt")}
        assert hashes["action_head--checkpoint.pt"] != source_hashes["action_head--checkpoint.pt"]
        json_record(candidate / "weights.json", dict(checkpoint=str(checkpoint), sha256=hashes))
        screen = rollout(policy, task, SCREEN, candidate / "screen")
        result = dict(candidate=name, scale=scale, checkpoint=str(checkpoint), sha256=hashes,
                      screen=counts(screen), screen_trials=len(SCREEN), development=None)
        json_record(candidate / "outcome.json", result)
        if passed(screen, SCREEN, 6):
            rows = rollout(policy, task, tuple(seed for seed in DEVELOPMENT if seed not in SCREEN),
                           candidate / "development-rest", screen)
            result["development"] = counts(rows)
            score = (min(result["development"].values()), sum(result["development"].values()))
            if passed(rows, DEVELOPMENT, 18) and (best is None or score > best[0]):
                best = (score, checkpoint, result)
        results.append(result)
        json_record(candidate / "outcome.json", result)
        json_record(work / "development.json", dict(task=1, candidates=results))

    result = dict(task=1, candidates=results, status="development_below_gate", holdout=None)
    if best is not None:
        del policy, backbone, head, layer, projector, examples, teacher, student
        torch.cuda.empty_cache()
        result["selected"] = best[2]
        result["status"] = "holdout_running"
        json_record(work / "outcome.json", result)
        receipt = holdout(work, 1, best[1], HOLDOUT[0])
        result["holdout"] = receipt
        result["status"] = receipt["status"]
    json_record(work / "outcome.json", result)
    print("T1_FINAL", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
