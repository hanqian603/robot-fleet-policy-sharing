"""Verify four frozen specialist receipts against raw rollout rows and model weights."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "home-acceptance"))
from run_home_acceptance import json_record, weights


LAYOUTS = ("moving_table", "fixed_table")


def verify(row, formal):
    task = int(row["task"])
    key = f"T{task}"
    checkpoint = Path(row["checkpoint"]).resolve(strict=True)
    if checkpoint.name != key or row["status"] != "passed" or weights(checkpoint) != row["sha256"]:
        raise ValueError(f"{key} receipt or frozen checkpoint failed verification")
    seed = int(row["gate_seed_start"])
    expected = set(range(seed, seed + 20))
    if expected.intersection(formal):
        raise ValueError(f"{key} holdout includes a formal experiment seed")
    directory = Path(row.get("gate_directory", ROOT / f"gate-{seed}")).resolve(strict=True)
    for layout in LAYOUTS:
        with (directory / f"{key}-{layout}.csv").open(newline="") as source:
            episodes = list(csv.DictReader(source))
        if len(episodes) != 20 or {int(r["reset_seed"]) for r in episodes} != expected:
            raise ValueError(f"{key} {layout} does not contain the 20 expected holdout episodes")
        if any(r["mode"] != "specialist" or r["state_index"] or r["success"] not in ("0", "1")
               or int(r["task"]) != task or int(r["station"]) != task or r["layout"] != layout for r in episodes):
            raise ValueError(f"{key} {layout} contains an invalid episode record")
        hashes = {r["rendered_state_sha256"] for r in episodes}
        if len(hashes) != 20 or any(len(digest) != 64 for digest in hashes):
            raise ValueError(f"{key} {layout} does not have 20 distinct initial states")
        successes = sum(int(r["success"]) for r in episodes)
        if successes < 18 or successes != row[layout]:
            raise ValueError(f"{key} {layout} count disagrees with the passing receipt")
    return {**row, "checkpoint": str(checkpoint), "gate_directory": str(directory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    previous = json.loads((ROOT / "home-acceptance-v4/qualification-status.json").read_text())
    formal = json.loads((ROOT / "cross_station_seeds.json").read_text())["test_seeds"]
    receipts = {key: previous[key] for key in ("T2", "T3")}
    for path in args.receipt:
        row = json.loads(path.read_text())
        row = row.get("holdout", row)
        key = f"T{row['task']}"
        if key in receipts or key not in ("T1", "T4"):
            raise ValueError(f"Unexpected or repeated receipt for {key}")
        receipts[key] = row
    accepted = {key: verify(row, formal) for key, row in sorted(receipts.items())}
    for key, row in accepted.items():
        print(key, row["moving_table"], row["fixed_table"], row["gate_seed_start"], flush=True)
    if args.output:
        if set(accepted) != {"T1", "T2", "T3", "T4"}:
            raise ValueError("Final qualification requires all four passing specialist receipts")
        if args.output.exists():
            raise FileExistsError(args.output)
        json_record(args.output, accepted)


if __name__ == "__main__":
    main()
