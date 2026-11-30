"""Validate paired pilot rollouts and typeset the five-method success table."""
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = (
    ("dual", "independent", "Independent experts"),
    ("dual", "merged", "MergeVLA, task-selected"),
    ("dual", "mean", "Parameter average"),
    ("wrist", "merged", "MergeVLA, wrist only"),
    ("dual", "router", "MergeVLA, automatic routing"),
)
LAYOUTS = ("moving_table", "fixed_table")


def load_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def main():
    rollouts = load_csv("new-experts-rollouts.csv")
    expected = set(product(
        [(camera, method) for camera, method, _ in METHODS],
        LAYOUTS, range(1, 5), range(1, 5), (10, 11),
    ))
    observed = set()
    state_hashes = {}
    outcomes = defaultdict(Counter)
    route = Counter()
    for row in rollouts:
        layout = row["layout"]
        method = (row["camera"], row["method"])
        station, task, state = (
            int(row["station"]), int(row["task"]), int(row["state_index"])
        )
        identity = (method, layout, station, task, state)
        assert identity not in observed
        observed.add(identity)
        outcomes[method, layout][int(row["success"])] += 1
        hash_key = task, state
        digest = row["state_sha256"]
        assert len(digest) == 64
        assert state_hashes.setdefault(hash_key, digest) == digest
        if method == ("dual", "router"):
            correct = row["selected_task"] == f"T{task}"
            route[(row["selected_task"], correct)] += 1
    assert observed == expected
    assert all(success in (0, 1) for tally in outcomes.values() for success in tally)
    assert route == {("T3", False): 48, ("T3", True): 16}

    for name, task_ids in (
        ("reachability-paired.csv", (1, 2, 3, 4)),
        ("public-paired-T2.csv", (2,)),
    ):
        rows = load_csv(name)
        conditions = set()
        for row in rows:
            task, state = int(row["task"]), int(row["state_index"])
            assert row["state_sha256"] == state_hashes[task, state]
            conditions.add((row["layout"], int(row["station"]), task, state))
        assert len(conditions) == len(rows)
        assert conditions == set(product(LAYOUTS, range(1, 5), task_ids, (10, 11)))

    lines = [
        r"\begin{tabular}{@{}lcc@{}}",
        r"\hline",
        r"Method & Arm + table & Arm only \\",
        r"\hline",
    ]
    for camera, method, label in METHODS:
        counts = [outcomes[(camera, method), layout] for layout in LAYOUTS]
        cells = [f"{c[1]}/{c[0] + c[1]}" for c in counts]
        lines.append(" & ".join((label, *cells)) + r" \\")
    lines.extend((r"\hline", r"\end{tabular}"))
    (ROOT / "policy_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verified {len(rollouts)} rollouts and {len(state_hashes)} paired task states.")


if __name__ == "__main__":
    main()
