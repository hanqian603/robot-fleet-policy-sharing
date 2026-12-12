"""Evaluate native, offline interpolation of compatible T1 checkpoint parameters."""

import argparse
import gc
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from drawer_rollin import ROOT, public_policy
from adapt_output_layer import counts, passed, rollout, stage_checkpoint
from run_home_acceptance import holdout, json_record, sha256, weights
from stations import get_task
from train_drawer_recovery import DEVELOPMENT, HOLDOUT_START, SCREEN


def assert_compatible(left, right):
    for name in ("dataset_statistics.json", "tokenizer.json", "preprocessor_config.json",
                 "tokenizer_config.json", "generation_config.json"):
        assert sha256(left / name) == sha256(right / name), name
    configs = [json.loads((path / "config.json").read_text()) for path in (left, right)]
    for config in configs:
        config.pop("_name_or_path", None)
    assert configs[0] == configs[1]
    stats = json.loads((left / "dataset_statistics.json").read_text())
    action = stats["T1"]["action"]
    assert action["q01"] == [-1.] * 6 + [0.]
    assert action["q99"] == [1.] * 7 and action["mask"] == [True] * 6 + [False]


def blend_tensor(left, right, alpha):
    assert left.shape == right.shape and left.dtype == right.dtype
    if torch.equal(left, right):
        return left
    assert left.is_floating_point()
    return torch.lerp(left.float(), right.float(), alpha).to(left.dtype)


def blend_state(left, right, alpha):
    assert left.keys() == right.keys()
    return {name: blend_tensor(left[name], right[name], alpha) for name in left}


def weights_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def blend_checkpoint(left, right, checkpoint, alpha, whole):
    head = "action_head--checkpoint.pt"
    stage_checkpoint(left, checkpoint, blend_state(weights_pt(left / head), weights_pt(right / head), alpha))
    if not whole:
        return
    projector = "proprio_projector--checkpoint.pt"
    (checkpoint / projector).unlink()
    torch.save(blend_state(weights_pt(left / projector), weights_pt(right / projector), alpha), checkpoint / projector)
    name = "model.safetensors"
    with (
        safe_open(left / name, framework="pt", device="cpu") as first,
        safe_open(right / name, framework="pt", device="cpu") as second,
    ):
        keys = first.keys()
        assert keys == second.keys()
        tensors = {key: blend_tensor(first.get_tensor(key), second.get_tensor(key), alpha) for key in keys}
        assert any("action_queries" in key for key in keys)
        (checkpoint / name).unlink()
        save_file(tensors, checkpoint / name, metadata=first.metadata())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hook-strength", action="store_true")
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    work = Path(__file__).resolve().parent
    output = work / ("hook-strength" if args.hook_strength else "whole-interpolation")
    output.mkdir()
    base = ROOT / "home-acceptance-v4/T1/round-1/checkpoint/T1"
    second = work / "suffix-hook/head-320/checkpoint/T1" if args.hook_strength else ROOT / "repaired-experts/T1"
    assert_compatible(base, second)
    alphas = (.80, 1.20) if args.hook_strength else (.25, .50)
    screen = tuple(sorted(set(SCREEN) | {65411, 65415})) if args.hook_strength else SCREEN
    source = weights(base)
    other = weights(second)
    json_record(output / "design.json", dict(base=str(base), base_sha256=source, second=str(second),
                second_sha256=other, second_weight=alphas, whole_checkpoint=not args.hook_strength,
                horizon=8, screen=screen, development=DEVELOPMENT, holdout_start=HOLDOUT_START))
    task, _ = get_task(0)
    reports = []
    outcome = dict(task=1, status="development_below_gate", candidates=reports)
    for alpha in alphas:
        candidate = output / f"alpha-{round(alpha * 100):03d}"
        checkpoint = candidate / "checkpoint/T1"
        blend_checkpoint(base, second, checkpoint, alpha, not args.hook_strength)
        checkpoint_hashes = weights(checkpoint)
        assert checkpoint_hashes["action_head--checkpoint.pt"] != source["action_head--checkpoint.pt"]
        assert checkpoint_hashes["action_head--checkpoint.pt"] != other["action_head--checkpoint.pt"]
        json_record(candidate / "weights.json", dict(checkpoint=str(checkpoint), sha256=checkpoint_hashes))
        policy = public_policy(checkpoint, "T1", 8)
        rows = rollout(policy, task, screen, candidate / "screen")
        report = dict(alpha=alpha, checkpoint=str(checkpoint), screen=counts(rows), development=None)
        if passed(rows, screen, len(screen) - 2):
            rest = tuple(seed for seed in DEVELOPMENT if seed not in screen)
            rows = rollout(policy, task, rest, candidate / "development-rest", rows)
            report["development"] = counts(rows)
        del policy
        gc.collect()
        torch.cuda.empty_cache()
        reports.append(report)
        json_record(candidate / "outcome.json", report)
        json_record(output / "development.json", reports)
        if report["development"] and passed(rows, DEVELOPMENT, 18):
            outcome.update(status="development_passed", checkpoint=str(checkpoint))
            if not args.development_only:
                outcome["status"] = "holdout_running"
                json_record(output / "outcome.json", outcome)
                outcome.update(holdout(output, 1, checkpoint, HOLDOUT_START))
            break
    json_record(output / "outcome.json", outcome)
    print("T1_INTERPOLATION_FINAL", json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
