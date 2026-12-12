"""Run the home-station repair and qualification without launching the main grid."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess


CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
OUTPUT = ROOT / "home-acceptance-v4"
LAYOUTS = ("moving_table", "fixed_table")
TRAJECTORY_LIMIT = 120
TRIALS = 20
REQUIRED = 18
WEIGHT_FILES = ("model.safetensors", "action_head--checkpoint.pt", "proprio_projector--checkpoint.pt",
                "dataset_statistics.json", "config.json")


def configuration(task):
    return {
        1: {"base": "phase-experts/T1", "collection": (65000, 66000), "development": 65400,
            "holdout": (65500, 65600), "quota": {"moving_table": 24, "fixed_table": 24}, "lr": .40},
        4: {"base": "repaired-experts/T4", "collection": (65200, 66200), "development": 65440,
            "holdout": (65540, 65640), "quota": {"fixed_table": 40}, "lr": .55},
    }[task]


def development_passed(record):
    return all(len(record["details"][layout]) == TRIALS
               and sum(row["success"] for row in record["details"][layout]) >= REQUIRED
               for layout in LAYOUTS)


def json_record(path, record):
    partial = path.with_suffix(".partial")
    with partial.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    partial.replace(path)


def run(log, script, *args, allowed=(0,)):
    command = ["bash", str(ROOT / "python-env.sh"), str(script), *map(str, args)]
    print(f"Running {Path(script).name}, log {log}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode not in allowed:
        raise subprocess.CalledProcessError(result.returncode, command)
    return result.returncode


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def weights(checkpoint):
    return {name: sha256(checkpoint / name) for name in WEIGHT_FILES}


def archive_demonstrations(task, output, corrections):
    if task == 1:
        references = {
            layout: sorted((ROOT / "consolidate-v3" / layout / "T1").glob("goal-*.h5"))[:24]
            for layout in LAYOUTS
        }
        expected = (24, 24)
    else:
        fixed = ROOT.parent / "expert-qualification-20261201/training-data/fixed_table/T4"
        references = {
            "moving_table": sorted((ROOT / "repair-data-T4/moving_table/T4").glob("*.h5"))[:40],
            "fixed_table": sorted(fixed.glob("script-*.h5"))[:16],
        }
        expected = (40, 16)
    for layout, count in zip(LAYOUTS, expected):
        if len(references[layout]) != count:
            raise RuntimeError(f"T{task} {layout} needs {count} reference trajectories")
        destination = output / layout / f"T{task}"
        destination.mkdir(parents=True, exist_ok=True)
        for source in references[layout] + corrections[layout]:
            link = destination / source.name
            if link.is_symlink() and link.resolve() == source.resolve():
                continue
            link.symlink_to(source.resolve(strict=True))


def gate_counts(directory, task):
    summary = {}
    for layout in LAYOUTS:
        with (directory / f"T{task}-{layout}.csv").open(newline="") as stream:
            summary[layout] = sum(int(row["success"]) for row in csv.DictReader(stream))
    return summary


def verify_gate(log, directory, task, seed):
    return run(log, ROOT / "check_specialist_gate.py", directory, "--tasks", task, "--seed-start", seed,
               "--minimum-successes", REQUIRED, allowed=(0, 2))


def next_output(path):
    if not path.exists():
        return path
    attempt = 2
    while path.with_name(f"{path.name}-attempt-{attempt}").exists():
        attempt += 1
    return path.with_name(f"{path.name}-attempt-{attempt}")


def holdout(task_dir, task, checkpoint, seed):
    assert checkpoint.name == f"T{task}"
    directory = task_dir / f"gate-{seed}"
    frozen = weights(checkpoint)
    manifest = task_dir / f"frozen-weights-{seed}.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == {"checkpoint": str(checkpoint), "sha256": frozen}
    else:
        json_record(manifest, {"checkpoint": str(checkpoint), "sha256": frozen})
    receipt = task_dir / f"holdout-{seed}.json"
    if receipt.exists():
        row = json.loads(receipt.read_text())
        assert row["sha256"] == frozen
        return row
    directory = next_output(directory)
    run(task_dir / f"qualification-{seed}.log", ROOT / "qualify_experts.py", "specialist", directory,
        "--checkpoint", checkpoint.parent, "--tasks", task, "--seeds", *range(seed, seed + TRIALS))
    if frozen != weights(checkpoint):
        raise RuntimeError(f"Checkpoint changed during T{task} holdout")
    code = verify_gate(task_dir / f"qualification-check-{seed}.log", directory, task, seed)
    row = {"task": task, "status": "passed" if code == 0 else "holdout_below_gate",
           "checkpoint": str(checkpoint), "sha256": frozen, "gate_seed_start": seed, "gate_directory": str(directory),
           **gate_counts(directory, task)}
    json_record(receipt, row)
    return row


def experiment(task):
    cfg = configuration(task)
    key = f"T{task}"
    task_dir = OUTPUT / key
    task_dir.mkdir(parents=True, exist_ok=True)
    outcome_path = task_dir / "outcome.json"
    if outcome_path.exists():
        print(outcome_path.read_text(), flush=True)
        return
    baseline = ROOT / cfg["base"]
    corrections = {layout: [] for layout in LAYOUTS}
    best = None
    gate = None
    previous_checkpoint = None
    progress = []
    for round_number, seed_start in enumerate(cfg["collection"], start=1):
        round_dir = task_dir / f"round-{round_number}"
        round_dir.mkdir(exist_ok=True)
        for layout, count in cfg["quota"].items():
            collected = round_dir / layout
            if not (collected / "collection-exit.json").exists():
                source = Path(best["selected_checkpoint"]) if best else baseline
                exit_code = run(round_dir / f"collect-{layout}.log", CODE / "collect_corrections.py",
                                "--task", task, "--layout", layout, "--checkpoint", source, "--start", seed_start,
                                "--attempts", TRAJECTORY_LIMIT, "--count", count, "--out", collected,
                                "--phase", "near_grasp" if round_number == 1 else "stalled", allowed=(0, 3))
                json_record(collected / "collection-exit.json", {"exit": exit_code})
            corrections[layout].extend(sorted(collected.glob("correction-*.h5")))
        observed = {layout: len(corrections[layout]) for layout in LAYOUTS}
        if any(observed[layout] < count for layout, count in cfg["quota"].items()):
            progress.append({"round": round_number, "status": "insufficient_demonstrations", "collected": observed})
            continue

        data = round_dir / "data"
        archive_demonstrations(task, data, corrections)
        existing = sorted(round_dir.glob(f"checkpoint*/{key}/training.json"))
        if existing:
            metadata = existing[0]
        else:
            exported = next_output(round_dir / "checkpoint")
            metadata = exported / key / "training.json"
            source = Path(best["selected_checkpoint"]) if best else baseline
            run(round_dir / "train.log", CODE / "adapt_home_expert.py", task, exported, "--base", source,
                "--base-key", key, "--data", data, "--updates", 480, "--interval", 120,
                "--lr-scale", cfg["lr"], "--dev-seeds", *range(cfg["development"], cfg["development"] + TRIALS))
        best = json.loads(metadata.read_text())
        selected = best["selected"]
        progress.append({"round": round_number, "status": "development_complete", "collected": observed,
                         "selected_checkpoint": best["selected_checkpoint"], "step": selected["step"],
                         "development": {layout: sum(row["success"] for row in selected["details"][layout])
                                         for layout in LAYOUTS}})
        json_record(task_dir / "development-progress.json", progress)
        if development_passed(selected):
            checkpoint = Path(best["selected_checkpoint"]).resolve(strict=True)
            if checkpoint == previous_checkpoint:
                continue
            seed = cfg["holdout"][int(gate is not None)]
            gate = holdout(task_dir, task, checkpoint, seed)
            previous_checkpoint = checkpoint
            progress[-1]["holdout"] = gate
            json_record(task_dir / "development-progress.json", progress)
            if gate["status"] == "passed":
                break

    result = gate or {"task": task, "status": "development_below_gate"}
    json_record(outcome_path, {**result, "rounds": progress})


def register():
    selection = {}
    for task in (1, 4):
        path = OUTPUT / f"T{task}" / "outcome.json"
        if path.is_file():
            row = json.loads(path.read_text())
            print(f"T{task} {row['status']}", flush=True)
            if row["status"] == "passed":
                assert row["sha256"] == weights(Path(row["checkpoint"]))
                seed = row["gate_seed_start"]
                directory = Path(row.get("gate_directory", str(path.parent / f"gate-{seed}")))
                assert directory.parent == path.parent
                assert verify_gate(OUTPUT / "new-experts-check.log", directory, task, seed) == 0
                assert gate_counts(directory, task) == {layout: row[layout] for layout in LAYOUTS}
                selection[f"T{task}"] = row
    legacy = ROOT.parent / "expert-qualification-20261201"
    for directory, manifest in ((ROOT, "gate-T2-weights.sha256"), (legacy, "gate-T3-corrective-weights.sha256")):
        with (OUTPUT / "existing-experts-check.log").open("a") as log:
            subprocess.run(["sha256sum", "-c", manifest], cwd=directory, check=True, stdout=log)
    for task, seed, checkpoint in ((2, 63330, ROOT / "repaired-experts/T2"),
                                   (3, 63350, legacy / "specialists-corrective/T3")):
        directory = ROOT / f"gate-{seed}"
        checkpoint = checkpoint.resolve(strict=True)
        if verify_gate(OUTPUT / "existing-experts-check.log", directory, task, seed) != 0:
            raise RuntimeError(f"Historical qualification verification failed for T{task}")
        selection[f"T{task}"] = {"task": task, "status": "passed", "checkpoint": str(checkpoint),
                                 "sha256": weights(checkpoint), "gate_seed_start": seed,
                                 **gate_counts(directory, task)}
    json_record(OUTPUT / "qualification-status.json", selection)
    if len(selection) == 4:
        json_record(OUTPUT / "qualified-models.json", selection)
        return 0
    return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--task", type=int, choices=(1, 4))
    action.add_argument("--register", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.register:
        raise SystemExit(register())
    experiment(args.task)
