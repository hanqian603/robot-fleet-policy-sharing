"""Verify and plot the observed development and home-station holdout results."""
import csv
import json
from pathlib import Path

from run_home_acceptance import LAYOUTS, REQUIRED, TRIALS, configuration


def development_rows(data):
    for path in sorted(data.glob("T*/round-*/checkpoint*/T*/development.jsonl")):
        task_name, round_name, attempt, _ = path.parts[-5:-1]
        task = int(task_name[1:])
        round_no = int(round_name.split("-")[-1])
        first = configuration(task)["development"]
        seeds = set(range(first, first + TRIALS))
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            counts = []
            for layout in LAYOUTS:
                trials = row["details"][layout]
                assert len(trials) == TRIALS and {r["seed"] for r in trials} == seeds, path
                assert all(r["success"] in (0, 1) and 1 <= r["steps"] <= 300 for r in trials), path
                counts.append(sum(r["success"] for r in trials))
            assert row["score"][:2] == [min(counts), sum(counts)], path
            yield task, round_no, attempt, row["step"], first, *counts, TRIALS


def plot(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True, layout="constrained")
    for task, axis in zip((1, 4), axes):
        matching = [r for r in rows if r[0] == task]
        axis.axhline(REQUIRED, color="#444444", linestyle=":", linewidth=1.1)
        for attempt in sorted({(r[1], r[2]) for r in matching}):
            curve = sorted((r for r in matching if (r[1], r[2]) == attempt), key=lambda r: r[3])
            suffix = "" if attempt[1] == "checkpoint" else f" ({attempt[1]})"
            for column, name, color, marker in ((5, "moving", "#366784", "o"), (6, "fixed", "#aa6a40", "s")):
                axis.plot([r[3] for r in curve], [r[column] for r in curve],
                          linestyle="-" if attempt[0] == 1 else "--", marker=marker,
                          label=f"Round {attempt[0]} {name}{suffix}", color=color)
        axis.set(title=f"T{task}", xlabel="Training update", xlim=(-20, 500), ylim=(-1, 21),
                 xticks=range(0, 481, 120), yticks=(0, 5, 10, 15, 18, 20))
        axis.grid(axis="y", color="#e5e8eb")
        if matching:
            axis.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2, fontsize=8, frameon=False)
    axes[0].set_ylabel("Successes out of 20 development trials")
    figure.suptitle("Home-station development scores and 18/20 target")
    figure.savefig(output, dpi=220)


def main():
    archive = Path(__file__).resolve().parents[2]
    data = archive / "03_实验数据" / "home-acceptance-v4"
    rows = list(development_rows(data))
    if not rows:
        raise RuntimeError("No complete development checkpoint evaluations are archived")
    with (data / "development-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "round", "attempt", "training_step", "seed_start", "moving_successes",
                         "fixed_successes", "trials_per_layout"))
        writer.writerows(rows)
    plot(rows, archive / "02_图片与回放" / "专家补采开发集结果.png")
    print(f"Verified {len(rows)} development evaluations ({len(rows) * TRIALS * len(LAYOUTS)} rollouts).")


if __name__ == "__main__":
    main()
