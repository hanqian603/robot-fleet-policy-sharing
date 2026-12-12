"""Recheck the paired home-station rollouts and compare the three training variants."""
import argparse
import csv
import json
from pathlib import Path


METHODS = ("baseline", "frozen", "joint")
LAYOUTS = ("moving_table", "fixed_table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    initial_states = {}
    rows = []
    for method in METHODS:
        directory = args.experiment / method
        record = json.loads((directory / "home-results.json").read_text())
        for task in range(1, 5):
            key = f"T{task}"
            receipt = record["specialists"][key]
            first_seed = 78500 + (task - 1) * 20
            gate = directory / "home-holdout" / key / Path(receipt["gate_directory"]).name
            for layout in LAYOUTS:
                path = gate / f"{key}-{layout}.csv"
                with path.open(newline="", encoding="utf-8") as stream:
                    trials = list(csv.DictReader(stream))
                expected = set(range(first_seed, first_seed + 20))
                if len(trials) != 20 or {int(trial["reset_seed"]) for trial in trials} != expected:
                    raise ValueError(f"Incorrect holdout seed coverage in {path}")
                hashes = set()
                for trial in trials:
                    if (int(trial["task"]) != task or int(trial["station"]) != task
                            or trial["layout"] != layout or trial["mode"] != "specialist"
                            or trial["state_index"] or trial["success"] not in ("0", "1")):
                        raise ValueError(f"Unexpected holdout trial in {path}")
                    state = trial["rendered_state_sha256"]
                    match = (key, layout, int(trial["reset_seed"]))
                    if len(bytes.fromhex(state)) != 32 or initial_states.setdefault(match, state) != state:
                        raise ValueError(f"Initial-state mismatch for {method}, {match}")
                    hashes.add(state)
                successes = sum(int(trial["success"]) for trial in trials)
                if len(hashes) != 20 or receipt[layout] != successes:
                    raise ValueError(f"Invalid holdout result for {method}, {key}, {layout}")
                rows.append(dict(method=method, task=key, layout=layout, successes=successes,
                                 trials=20, passed=int(successes >= 18)))
        passed = all(row["passed"] for row in rows if row["method"] == method)
        if passed != record["qualified"]:
            raise ValueError(f"Qualification flag disagrees with raw data for {method}")
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method in METHODS:
        table = [row for row in rows if row["method"] == method]
        print(method, sum(row["successes"] for row in table), sum(row["trials"] for row in table),
              [row["successes"] for row in table], flush=True)


if __name__ == "__main__":
    main()
