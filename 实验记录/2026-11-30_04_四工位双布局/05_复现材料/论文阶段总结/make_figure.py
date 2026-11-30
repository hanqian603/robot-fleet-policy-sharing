"""Plot observed success on matched LIBERO control rollouts."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
LAYOUTS = ("moving_table", "fixed_table")


def counts(filename, tasks):
    successes = Counter()
    totals = Counter()
    keys = set()
    with (ROOT / filename).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            task = int(row["task"])
            layout = row["layout"]
            key = layout, task, int(row["station"]), int(row["state_index"])
            assert key not in keys
            keys.add(key)
            outcome = int(row["success"])
            assert outcome in (0, 1)
            successes[layout, task] += outcome
            totals[layout, task] += 1
    assert keys == set(product(LAYOUTS, tasks, range(1, 5), (10, 11)))
    return {key: (successes[key], total) for key, total in totals.items()}


def main():
    scripted = counts("reachability-paired.csv", (1, 2, 3, 4))
    public = counts("public-paired-T2.csv", (2,))
    groups = [(scripted, task) for task in (1, 2, 3, 4)] + [(public, 2)]
    x = np.array([0, 1, 2, 3, 4.25])
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.2,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "hatch.linewidth": 0.5,
    })

    fig, ax = plt.subplots(figsize=(3.45, 1.63))
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.24, top=0.79)
    styles = (
        ("#325674", "", "Arm and table move"),
        ("#dbe7ee", "///", "Arm moves only"),
    )
    for i, (layout, (color, hatch, label)) in enumerate(zip(LAYOUTS, styles)):
        observed = [dataset[layout, task] for dataset, task in groups]
        values = [success / total for success, total in observed]
        bars = ax.bar(x + (i - 0.5) * 0.34, values, width=0.31, color=color,
                      edgecolor="#24394b", linewidth=0.65, hatch=hatch, label=label,
                      zorder=3)
        for bar, (success, total), rate in zip(bars, observed, values):
            midpoint = bar.get_x() + bar.get_width() / 2
            if success == 0:
                ax.plot([bar.get_x(), bar.get_x() + bar.get_width()], [0, 0],
                        color="#24394b", linewidth=0.65, zorder=4)
            ax.text(midpoint, rate + 0.025, f"{success}/{total}", ha="center",
                    va="bottom", fontsize=6.5, color="#17212a")
    ax.axvline(3.60, linewidth=0.65, linestyle=(0, (3, 4)), color="#a7aeb6")
    ax.set(xticks=x, xticklabels=("T1", "T2", "T3", "T4", "T2 (public)"),
           yticks=(0, 0.5, 1), yticklabels=("0%", "50%", "100%"),
           ylim=(-0.025, 1.19), xlim=(-0.52, 4.87), ylabel="Success rate")
    ax.tick_params(length=2.5, pad=2)
    ax.grid(axis="y", color="#d7dbe1", linewidth=0.45, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.47, 1.005), ncol=2,
              frameon=False, fontsize=7, borderaxespad=0.15, columnspacing=1.6)
    fig.text(.45, .02, "Scripted controller", ha="center", va="bottom", fontsize=6.8)
    fig.text(.87, .02, "Public checkpoint", ha="center", va="bottom", fontsize=6.8)
    fig.savefig(ROOT / "paired_controls.pdf")
    fig.savefig(ROOT / "paired_controls.png", dpi=300)


if __name__ == "__main__":
    main()
