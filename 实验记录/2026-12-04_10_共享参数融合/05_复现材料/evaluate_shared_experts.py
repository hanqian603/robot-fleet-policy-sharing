"""Check two shared-backbone designs on fresh home-station resets, then stage their merge."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tempfile

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parent
sys.path.insert(0, str(ROOT / "home-acceptance"))
sys.path.insert(0, str(ROOT))
from run_home_acceptance import holdout, json_record, weights
from stage_main_inputs import VLM_DIR, checkpoint, stage


def execute(script, *args, cwd=ROOT, log):
    command = ["bash", str(ROOT / "python-env.sh"), str(script), *map(str, args)]
    with log.open("a", encoding="utf-8") as stream:
        subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def merge(directory, experts):
    published = directory / "fusion"
    if not published.is_dir():
        goal_source = ROOT / "main-grid/inputs/goal" / VLM_DIR
        base = directory / "merge-base"
        stage(base, {str(VLM_DIR): checkpoint(goal_source)}, ())
        with tempfile.TemporaryDirectory(dir=directory, prefix=".merge-") as temporary:
            work = Path(temporary)
            execute(EXPERIMENT / "merge_identical_backbones.py", "--experts", experts,
                    "--output", work / "fusion", cwd=base, log=directory / "merge.log")
            merged, = (work / "fusion/dual").glob("merged_*")
            if not (merged / "task2idx.pt").is_file():
                raise FileNotFoundError(merged / "task2idx.pt")
            weights(merged)
            (work / "fusion").rename(published)
    merged, = (published / "dual").glob("merged_*")
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("baseline", "frozen", "joint"))
    args = parser.parse_args()
    directory = EXPERIMENT / args.variant
    experts = EXPERIMENT / "source-views" if args.variant == "baseline" else directory / "selected"
    exported = experts.resolve(strict=True)
    exported_weights = {task: weights(exported / f"T{task}") for task in range(1, 5)}
    experts = exported
    if args.variant != "baseline":
        from experiments.robot.openvla_utils import update_auto_map

        experts = directory / "evaluation-inputs"
        sources = {f"T{task}": checkpoint(exported / f"T{task}", f"T{task}")
                   for task in range(1, 5)}
        stage(experts, sources, ())
        for task in range(1, 5):
            update_auto_map(str(experts / f"T{task}"))
    before = {task: weights(experts / f"T{task}") for task in range(1, 5)}
    for task, row in before.items():
        if any(row[name] != exported_weights[task][name] for name in row if name != "config.json"):
            raise ValueError(f"T{task} staged model differs from the trained checkpoint")
    if args.variant != "baseline" and len({row["model.safetensors"] for row in before.values()}) != 1:
        raise ValueError("Exported specialists do not share one backbone")
    checks = directory / "home-holdout"
    checks.mkdir(exist_ok=True, parents=True)
    completed = directory / "home-results.json"
    scores = json.loads(completed.read_text())["specialists"] if completed.is_file() else {}
    for task in range(1, 5):
        key = f"T{task}"
        task_dir = checks / key
        task_dir.mkdir(exist_ok=True)
        seed = 78500 + (task - 1) * 20
        if key not in scores:
            scores[key] = holdout(task_dir, task, experts / key, seed)
        if scores[key]["gate_seed_start"] != seed:
            raise ValueError(f"{key} has a holdout receipt from a different seed range")
        if scores[key]["sha256"] != before[task]:
            raise ValueError(f"{key} changed after the candidate was frozen")
        print(key, scores[key]["moving_table"], scores[key]["fixed_table"], flush=True)
    eligible = all(receipt["status"] == "passed" for receipt in scores.values())
    json_record(completed, {"qualified": eligible, "specialists": scores})
    if args.variant == "baseline":
        return
    fused = merge(directory, experts)
    if {task: weights(experts / f"T{task}") for task in range(1, 5)} != before:
        raise ValueError("The source weights changed during the merge")
    if {task: weights(exported / f"T{task}") for task in range(1, 5)} != exported_weights:
        raise ValueError("The trained checkpoint changed during the evaluation")
    smoke = directory / "fusion-smoke.csv"
    if not smoke.exists():
        execute(EXPERIMENT / "smoke_shared_fusion.py", fused, directory / "merge-base" / VLM_DIR,
                smoke, log=directory / "fusion-smoke.log")
    if not eligible:
        print("Home-station gate did not pass. The fusion checkpoint is available for development.", flush=True)
        return
    results = directory / "formal-results"
    results.mkdir(exist_ok=True)
    pairing = results / "initial_states.sqlite3"
    if not pairing.exists():
        copyfile(ROOT / "main-grid/results/initial_states.sqlite3", pairing)
    execute(ROOT / "cross_station_eval.py", "merged_goal_base", "--checkpoint", fused,
            "--reconstruction-base", directory / "merge-base" / VLM_DIR, "--out", results,
            "--seed-manifest", ROOT / "cross_station_seeds.json", "--tasks", 1, 2, 3, 4,
            "--reference-code", ROOT, log=directory / "formal-grid.log")


if __name__ == "__main__":
    main()
