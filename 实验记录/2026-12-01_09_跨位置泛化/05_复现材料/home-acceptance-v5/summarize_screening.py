"""Summarize the real paired development screens and verify their seed scope."""
import csv
import json
from pathlib import Path


LAYOUTS = ("moving_table", "fixed_table")
T1_SEEDS = (65400, 65401, 65404, 65406, 65408, 65410, 65413, 65418)
T4_SEEDS = tuple(range(65440, 65446))


def read_csv(path, seeds, seed_column="reset_seed"):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len(seeds) and {int(row[seed_column]) for row in rows} == set(seeds), path
    assert all(row["success"] in ("0", "1") for row in rows), path
    return {int(row[seed_column]): row for row in rows}


def read_checkpoints(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        counts = []
        for layout in LAYOUTS:
            trials = row["details"][layout]
            assert {x["seed"] for x in trials} == set(T4_SEEDS) and len(trials) == len(T4_SEEDS), path
            assert all(x["success"] in (0, 1) for x in trials), path
            counts.append(sum(x["success"] for x in trials))
        yield row["step"], counts


def main():
    archive = Path(__file__).resolve().parents[2]
    data = archive / "03_实验数据" / "home-acceptance-v5"
    prior = data.parent / "home-acceptance-v4/T1/round-2/checkpoint/T1/development.jsonl"
    baseline = json.loads(prior.read_text(encoding="utf-8").splitlines()[0])["details"]
    rows = [(1, "original", "H8", *[sum(row["success"] for row in baseline[layout]
                                         if row["seed"] in T1_SEEDS) for layout in LAYOUTS], len(T1_SEEDS))]
    for moving in sorted((data / "T1").rglob("screen/T1-moving_table.csv")):
        counts = []
        for layout in LAYOUTS:
            cohort = read_csv(moving.with_name(f"T1-{layout}.csv"), T1_SEEDS, "seed")
            counts.append(sum(int(row["success"]) for row in cohort.values()))
        rows.append((1, moving.parent.parent.name, "H8", *counts, len(T1_SEEDS)))

    old = {}
    for length in (8, 4):
        counts = []
        for layout in LAYOUTS:
            cohort = read_csv(data / "T4" / f"diagnostic-h{length}" / f"T4-{layout}.csv", T4_SEEDS)
            hashes = [cohort[seed]["rendered_state_sha256"] for seed in T4_SEEDS]
            if length == 8:
                old[layout] = hashes
            else:
                assert hashes == old[layout], layout
            counts.append(sum(int(row["success"]) for row in cohort.values()))
        rows.append((4, "original", f"H{length}", *counts, len(T4_SEEDS)))

    for checkpoint in sorted((data / "T4").glob("*-model/T4/development.jsonl")):
        method = checkpoint.parent.parent.name
        for step, counts in read_checkpoints(checkpoint):
            if step:
                rows.append((4, f"{method}-{step}", "H8", *counts, len(T4_SEEDS)))

    for moving in sorted((data / "T4").rglob("screen/T4-moving_table.csv")):
        counts = []
        for layout in LAYOUTS:
            cohort = read_csv(moving.with_name(f"T4-{layout}.csv"), T4_SEEDS, "seed")
            counts.append(sum(int(row["success"]) for row in cohort.values()))
        rows.append((4, moving.parent.parent.name, "H8", *counts, len(T4_SEEDS)))

    with (data / "screening-summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("task", "variant", "action_chunk", "moving_successes", "fixed_successes", "trials_per_layout"))
        writer.writerows(rows)
    print(f"Verified {len(rows)} screening rows using observed simulation output.")


if __name__ == "__main__":
    main()
