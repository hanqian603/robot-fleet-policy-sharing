"""Evaluate conservative action-head interpolation of the T1 distilled update."""

import argparse
import gc
import json

import torch

from collect_drawer_native import HEAD, HORIZON, SOURCE, WORK
from distill_drawer_native import DEVELOPMENT, HOLDOUT, SCREEN, SECOND_HOLDOUT, validate
from drawer_interpolation import assert_compatible, blend_checkpoint
from experiments.robot import openvla_utils
from qualify_experts import public_policy
from run_home_acceptance import holdout, json_record, weights
from stations import get_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", nargs="+", type=float, default=(.82, .62))
    parser.add_argument("--step", type=int, default=80)
    parser.add_argument("--holdout-seed", type=int, choices=(HOLDOUT, SECOND_HOLDOUT), default=HOLDOUT)
    args = parser.parse_args()
    assert all(0. < alpha < 1. for alpha in args.alpha)
    assert len({round(alpha * 100) for alpha in args.alpha}) == len(args.alpha)
    openvla_utils.update_auto_map = lambda _: None
    openvla_utils.check_model_logic_mismatch = lambda _: None
    training = WORK / "distill-native"
    if args.holdout_seed == HOLDOUT:
        assert not (training / f"frozen-weights-{HOLDOUT}.json").exists()
    parent = training / f"step-{args.step}/checkpoint/T1"
    assert_compatible(SOURCE, parent)
    original, distilled = weights(SOURCE), weights(parent)
    assert all(original[name] == distilled[name] for name in original if name != HEAD)
    out = WORK / f"blend-step-{args.step}"
    out.mkdir()
    json_record(out / "design.json", dict(
        source=str(SOURCE), source_sha256=original, distilled=str(parent), distilled_sha256=distilled,
        alphas=args.alpha, action_head_only=True, horizon=HORIZON, screen=SCREEN,
        development=DEVELOPMENT, holdout_seed=args.holdout_seed,
    ))
    task, _ = get_task(0)
    reports = []
    outcome = dict(task=1, status="development_below_gate", candidates=reports)
    for alpha in args.alpha:
        candidate = out / f"alpha-{round(100 * alpha):03}"
        checkpoint = candidate / "checkpoint/T1"
        blend_checkpoint(SOURCE, parent, checkpoint, alpha, False)
        hashes = weights(checkpoint)
        assert all(original[name] == hashes[name] for name in hashes if name != HEAD)
        assert hashes[HEAD] not in (original[HEAD], distilled[HEAD])
        json_record(candidate / "weights.json", dict(checkpoint=str(checkpoint), sha256=hashes))
        policy = public_policy(checkpoint, "T1", HORIZON)
        report = dict(alpha=alpha, checkpoint=str(checkpoint), **validate(policy, task, candidate))
        del policy
        gc.collect()
        torch.cuda.empty_cache()
        reports.append(report)
        json_record(candidate / "outcome.json", report)
        json_record(out / "development.json", reports)
        if report["passed"]:
            outcome.update(status="holdout_running", checkpoint=str(checkpoint))
            json_record(out / "outcome.json", outcome)
            outcome.update(holdout(out, 1, checkpoint, args.holdout_seed))
            break
    json_record(out / "outcome.json", outcome)
    print("T1_BLEND_OUTCOME", json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
