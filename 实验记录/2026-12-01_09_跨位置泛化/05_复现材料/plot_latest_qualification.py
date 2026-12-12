"""Plot the latest completed home-station qualification batch for each task."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualified", type=Path, help="Use the verified four-specialist manifest")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.qualified:
        manifest = json.loads(args.qualified.read_text(encoding="utf-8"))
        if set(manifest) != {"T1", "T2", "T3", "T4"}:
            raise ValueError("Expected four verified specialist entries")
        latest = {}
        for key, row in manifest.items():
            task = int(key[1:])
            moving, fixed = row["moving_table"], row["fixed_table"]
            valid_counts = all(type(count) is int and 18 <= count <= 20 for count in (moving, fixed))
            if int(row["task"]) != task or row["status"] != "passed" or not valid_counts:
                raise ValueError(f"Invalid passing counts for {key}")
            latest[task] = {
                "seed_start": row["gate_seed_start"],
                "moving_successes": moving,
                "fixed_successes": fixed,
                "trials_per_layout": "20",
            }
        title = "Final home-station qualification by specialist"
        filename = "四专家原工位最终验收.png"
    else:
        with (root / "03_实验数据" / "qualification-summary.csv").open(newline="") as source:
            batches = sorted(csv.DictReader(source), key=lambda row: int(row["seed_start"]))
        latest = {int(row["task"]): row for row in batches}
        title = "Latest home-station qualification by task"
        filename = "原工位最新验收结果.png"
    tasks = sorted(latest)
    assert tasks == [1, 2, 3, 4]
    assert all(latest[task]["trials_per_layout"] == "20" for task in tasks)

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    positions = range(len(tasks))
    for field, shift, label, color in (
        ("moving_successes", -.18, "Arm and table move", "#366784"),
        ("fixed_successes", .18, "Arm moves, table fixed", "#aa6a40"),
    ):
        counts = [int(latest[task][field]) for task in tasks]
        bars = ax.bar([i + shift for i in positions], counts, width=.32, color=color, label=label, zorder=2)
        ax.bar_label(bars, labels=[f"{count}/20" for count in counts], padding=3, fontsize=9,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": .7})

    ax.axhline(18, linestyle=(0, (4, 3)), linewidth=1.2, color="#25303a", label="Gate 18/20", zorder=1)
    ax.set_xticks(list(positions), [f"T{task}\nseed {latest[task]['seed_start']}" for task in tasks])
    ax.set(ylim=(0, 22), yticks=range(0, 21, 5), ylabel="Successful trials",
           title=title)
    ax.grid(axis="y", color="#e5e8eb", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, frameon=False)
    fig.savefig(root / "02_图片与回放" / filename, dpi=220)


if __name__ == "__main__":
    main()
