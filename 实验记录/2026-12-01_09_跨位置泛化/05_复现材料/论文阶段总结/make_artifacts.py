"""Build the IROS summary table and figure from the validated simulator counts."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
METHODS = (
    ("independent", "Independent"),
    ("merged_goal_base", "MergeVLA (Goal)"),
    ("mean", "Parameter mean"),
    ("original_base", "MergeVLA (original)"),
    ("multistation", "Direct training"),
)
SCOPES = (("all", 576), ("home", 64), ("unseen", 320))
LAYOUTS = (
    ("moving_table", "A: arm and scene move", "#237888"),
    ("fixed_table", "B: arm only", "#b25b3d"),
)


def main():
    with (ROOT / "scope_counts.csv").open(encoding="utf-8", newline="") as stream:
        entries = list(csv.DictReader(stream))
    counts = {(r["method"], r["layout"], r["scope"]): (int(r["successes"]), int(r["n"]))
              for r in entries}
    if len(counts) != len(entries):
        raise ValueError("Duplicate results for a method, layout and scope")

    table = [r"\begin{tabular}{lrrr}", r"\hline",
             r"Policy & All & Home & New \\", r"\hline"]
    for method, label in METHODS:
        values = []
        for scope, expected in SCOPES:
            succeeded, trials = counts[method, "all", scope]
            if trials != expected or not 0 <= succeeded <= trials:
                raise ValueError(f"Invalid trial counts for {method}, {scope}")
            values.append(f"{succeeded}/{trials}")
        table.append(" & ".join((label, *values)) + r" \\")
    table.extend((r"\hline", r"\end{tabular}"))
    (ROOT / "policy_rows.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(3.48, 1.64))
    fig.subplots_adjust(left=.35, right=.97, top=.79, bottom=.24)
    plotted = METHODS[:3]
    for layout_i, (layout, label, color) in enumerate(LAYOUTS):
        for method_i, (method, _) in enumerate(plotted):
            successful, trials = counts[method, layout, "unseen"]
            if trials != 160 or not 0 <= successful <= trials:
                raise ValueError(f"Invalid unseen trial counts for {method}, {layout}")
            y = method_i + (-.16, .16)[layout_i]
            rate = 100 * successful / trials
            ax.barh(y, rate, height=.27, color=color, label=label if method_i == 0 else None)
            ax.text(rate + 1.6, y, str(successful), fontsize=7, ha="left", va="center",
                    color="#26333a")
    ax.set_yticks(range(len(plotted)), [label for _, label in plotted], fontsize=7)
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Success rate (%)")
    ax.set_xticks((0, 25, 50, 75, 100))
    ax.tick_params(axis="x", labelsize=7, length=2)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.xaxis.label.set_size(7.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=.5, color="#dce3e7")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#83929b")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", fontsize=7,
               handlelength=1.5, columnspacing=1.2)
    fig.savefig(ROOT / "unseen_layout.pdf")
    fig.savefig(ROOT / "unseen_layout.png", dpi=260)


if __name__ == "__main__":
    main()
