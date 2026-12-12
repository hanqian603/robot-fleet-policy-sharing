"""Continue the strongest T4 native model with recovered native-style rollouts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
RUN = Path(__file__).resolve().parent / "T4"
PREVIOUS = ROOT / "home-acceptance-v6/T4"
DEVELOPMENT = range(65440, 65460)
sys.path[:0] = [str(ROOT / "home-acceptance"), str(ROOT)]

from run_home_acceptance import holdout, json_record


def paths(folder, pattern, count):
    files = sorted(folder.glob(pattern))
    if len(files) != count:
        raise ValueError(f"Expected {count} complete trajectories in {folder}, got {len(files)}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--tracked", action="store_true")
    options.add_argument("--placement", action="store_true")
    options.add_argument("--terminal-corrections", action="store_true")
    args = parser.parse_args()
    if args.terminal_corrections:
        name, steps, lr, holdout_seed = "terminal-correction-training", 360, ".18", 68240
    elif args.placement:
        name, steps, lr, holdout_seed = "placement-training", 360, ".35", 67940
    elif args.tracked:
        name, steps, lr, holdout_seed = "tracked-recovery", 240, ".45", 67640
    else:
        name, steps, lr, holdout_seed = "full-replay-recovery", 240, ".25", 67540
    output = RUN / name
    output.mkdir(parents=True)
    old = ROOT / "home-acceptance-v5/T4/data"
    run = "tracked-native-replays" if args.tracked else "native-replays"
    replay = paths(PREVIOUS / run / "fixed_table/T4", "replay-*.h5", 32)
    early = paths(PREVIOUS / "native-recovery/fixed_table/T4", "replay-*.h5", 32)
    if args.terminal_corrections:
        fresh = paths(RUN / "fresh-native/fixed_table/T4", "goal-*.h5", 48)
        corrections = sorted((RUN / "failed-native-corrections/fixed_table/T4").glob("placement-*.h5"))
        rack_corrections = sorted((RUN / "rack-position-corrections/fixed_table/T4").glob("rack-*.h5"))
        if not corrections:
            raise ValueError("No failure-state corrections passed in simulation")
        fixed = fresh + corrections + rack_corrections
    elif args.placement:
        fresh = sorted((RUN / "fresh-native/fixed_table/T4").glob("goal-*.h5"))
        placement = sorted((RUN / "placement-recovery/fixed_table/T4").glob("placement-*.h5"))
        if not fresh or not placement:
            raise ValueError("Placement training requires actual native and placement recoveries")
        fixed = fresh + placement + replay[:16] + early[:16]
    else:
        fixed = paths(old / "fixed_table/T4", "goal-*.h5", 8) + replay + early
    moving = paths(old / "moving_table/T4", "*.h5", 40)
    for layout, episodes in (("moving_table", moving), ("fixed_table", fixed)):
        target = output / "data" / layout / "T4"
        target.mkdir(parents=True)
        for episode in episodes:
            (target / episode.name).symlink_to(episode.resolve(strict=True))
    previous = json.loads((PREVIOUS / "native-lora/model/T4/training.json").read_text())
    source = Path(previous["selected_checkpoint"])
    best = (14, 20)
    earlier = ("full-replay-recovery", "placement-training") if args.terminal_corrections else ("full-replay-recovery",)
    if args.placement or args.terminal_corrections:
        for name in earlier:
            first = RUN / name / "model/T4/training.json"
            if first.is_file():
                adapted = json.loads(first.read_text())
                counts = adapted["selected"]["layout_counts"]
                score = (counts["fixed_table"], counts["moving_table"])
                if counts["moving_table"] >= 18 and score > best:
                    source = Path(adapted["selected_checkpoint"])
                    best = score
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--train-child", "4", str(output / "model"),
               "--base", str(source), "--base-key", "T4", "--data", str(output / "data"), "--updates", str(steps),
               "--interval", "120", "--lr-scale", lr, "--match-vision-preprocess", "--dev-seeds",
               *map(str, DEVELOPMENT)]
    subprocess.run(command, cwd=ROOT, check=True)
    trained = json.loads((output / "model/T4/training.json").read_text())
    selected = trained["selected"]
    result = {"task": 4, "status": "development_below_gate", "selected": selected["layout_counts"],
              "step": selected["step"], "checkpoint": trained["selected_checkpoint"]}
    if min(result["selected"].values()) >= 18:
        checkpoint = Path(result["checkpoint"])
        dev = output / "development-65440"
        subprocess.run(["bash", str(ROOT / "python-env.sh"), "qualify_experts.py", "specialist", str(dev),
                        "--checkpoint", str(checkpoint.parent), "--tasks", "4", "--seeds",
                        *map(str, DEVELOPMENT)], cwd=ROOT, check=True)
        check = subprocess.run(["bash", str(ROOT / "python-env.sh"), "check_specialist_gate.py", str(dev),
                                "--tasks", "4", "--seed-start", "65440", "--minimum-successes", "18"], cwd=ROOT)
        if check.returncode == 0:
            result["holdout"] = holdout(output, 4, checkpoint, holdout_seed)
            result["status"] = result["holdout"]["status"]
        elif check.returncode == 2:
            result["status"] = "exported_development_below_gate"
        else:
            check.check_returncode()
    json_record(output / "outcome.json", result)


if __name__ == "__main__":
    if "--train-child" in sys.argv:
        import adapt_home_expert as trainer

        sys.argv.remove("--train-child")
        trainer.COLLECTION_SEEDS += (range(67000, 67048), range(67100, 67148), range(67400, 67448),
                                     range(67800, 67860), range(68100, 68196), range(68400, 68490))
        trainer.main()
    else:
        main()
