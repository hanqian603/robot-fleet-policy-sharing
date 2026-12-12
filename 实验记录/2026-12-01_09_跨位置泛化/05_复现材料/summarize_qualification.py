"""Aggregate completed home-station qualification batches from rollout CSVs."""
import argparse
from collections import Counter
import csv
from pathlib import Path

LAYOUTS = ("moving_table", "fixed_table")
BATCHES = (
    (63000, (1, 2, 3, 4), "baseline"),
    (63310, (1,), "repaired"),
    (63330, (2,), "repaired"),
    (63350, (3,), "corrective_alternate"),
    (63370, (4,), "grasp_repair"),
    (63470, (4,), "matched_preprocessing"),
    (63610, (1,), "layout_distillation"),
    (63670, (4,), "transport_repair"),
)


def load(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    totals = []
    for seed_start, tasks, version in BATCHES:
        directory = args.data / f"gate-{seed_start}"
        if not directory.exists():
            continue
        expected_seeds = set(range(seed_start, seed_start + 20))
        for task in tasks:
            counts = []
            for layout in LAYOUTS:
                path = directory / f"T{task}-{layout}.csv"
                trials = load(path)
                assert len(trials) == 20, path
                assert {int(r["reset_seed"]) for r in trials} == expected_seeds, path
                assert all(int(r["task"]) == int(r["station"]) == task and r["layout"] == layout
                           and r["mode"] == "specialist" and r["state_index"] == ""
                           and r["success"] in ("0", "1") for r in trials), path
                hashes = {r["rendered_state_sha256"] for r in trials}
                assert len(hashes) == 20 and all(len(value) == 64 for value in hashes), path
                counts.append(sum(int(r["success"]) for r in trials))
            row = (task, version, seed_start, *counts, 20, int(min(counts) >= 18))
            print(*row)
            totals.append(row)
    with (args.data / "qualification-summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("task", "version", "seed_start", "moving_successes", "fixed_successes",
                         "trials_per_layout", "passed_both"))
        writer.writerows(totals)
    print(f"Verified {len(totals) * 40} qualification trials.")

    gate = [r for layout in LAYOUTS for r in load(args.data / "gate-63000" / f"T4-{layout}.csv")]
    controller = load(args.data / "T4-physics-63000.csv")
    keys = ("layout", "reset_seed", "rendered_state_sha256")
    assert {tuple(r[k] for k in keys) for r in gate} == {tuple(r[k] for k in keys) for r in controller}
    assert len(controller) == 40
    print("T4 matched physical control", dict(Counter(r["layout"] for r in controller if r["success"] == "1")))

    grid = load(args.data / "auxiliary-bottle-grid.csv")
    expected = {(layout, offset, seed) for layout in LAYOUTS
                for offset in range(-12, 13, 3) for seed in range(63280, 63284)}
    assert len(grid) == len(expected) and {(r["layout"], int(r["offset_cm"]), int(r["reset_seed"]))
                                           for r in grid} == expected
    print("T4 auxiliary grid", dict(Counter(r["layout"] for r in grid if r["script_success"] == "1")))

    attempts = args.data / "transport-T4-attempts.csv"
    if attempts.exists():
        rows = load(attempts)
        assert len({int(r["seed"]) for r in rows}) == len(rows)
        assert all(59000 <= int(r["seed"]) < 59100 for r in rows)
        print("T4 transport sampling", dict(Counter(r["stage_outcome"] for r in rows)))


if __name__ == "__main__":
    main()
