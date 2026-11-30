"""Plot observed MergeVLA success rates from the paired rollout CSV."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIRECTORY = Path(__file__).resolve().parent
SUITES = ("libero_spatial", "libero_object")
OFFSETS_CM = (-10, 0, 10)


def summarize_rollouts(path):
    """Return successes and trial counts after checking the paired design."""
    cells = {(suite, offset): {} for suite in SUITES for offset in OFFSETS_CM}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            suite, offset = row["suite"], int(row["base_y_cm"])
            state_index, success = int(row["state_index"]), int(row["success"])
            trials = cells[suite, offset]
            if row["task_index"] != "0" or state_index in trials or success not in (0, 1):
                raise ValueError(f"Invalid rollout for {suite}, {offset:+d} cm, state {state_index}")
            trials[state_index] = row["state_sha256"], success

    counts = {}
    for suite in SUITES:
        baseline = cells[suite, 0]
        for offset in OFFSETS_CM:
            trials = cells[suite, offset]
            if set(trials) != set(range(10)):
                raise ValueError(f"Expected ten initial states for {suite}, {offset:+d} cm")
            if any(trials[i][0] != baseline[i][0] for i in trials):
                raise ValueError(f"Initial states do not match for {suite}, {offset:+d} cm")
            counts[suite, offset] = sum(outcome for _, outcome in trials.values()), len(trials)
    return counts


def main():
    counts = summarize_rollouts(DIRECTORY / "paired-rollouts.csv")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8.4,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.5,
    })
    figure, axis = plt.subplots(figsize=(3.42, 2.42))
    figure.subplots_adjust(left=0.16, right=0.985, bottom=0.21, top=0.84)

    styles = (
        {"label": "LIBERO Spatial", "color": "#3E6C91", "edgecolor": "#233E58"},
        {"label": "LIBERO Object", "color": "#F5DCA1", "edgecolor": "#53482C", "hatch": "///"},
    )
    for suite, shift, style in zip(SUITES, (-0.22, 0.22), styles):
        pairs = [counts[suite, offset] for offset in OFFSETS_CM]
        bars = axis.bar(
            [i + shift for i in range(len(OFFSETS_CM))],
            [100 * successes / total for successes, total in pairs],
            width=0.28,
            linewidth=0.6,
            zorder=3,
            **style,
        )
        axis.bar_label(bars, [f"{successes}/{total}" for successes, total in pairs],
                       padding=2, fontsize=7.6)
        for offset, (successes, total) in zip(OFFSETS_CM, pairs):
            print(f"{suite:15s} {offset:+3d} cm  {successes:2d}/{total}")

    axis.set(xlim=(-0.53, 2.53), ylim=(0, 114), xlabel="Robot-base lateral offset (cm)",
             ylabel="Task success (%)")
    axis.set_xticks(range(len(OFFSETS_CM)), ["−10", "0", "+10"])
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DCE1E5", linewidth=0.5)
    axis.spines[["right", "top"]].set_visible(False)
    axis.tick_params(width=0.6, length=3)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=2,
                frameon=False, fontsize=7.6, handletextpad=0.45, columnspacing=1.2)

    stem = DIRECTORY / "success_by_base_shift"
    figure.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(stem.with_suffix(".png"), dpi=450)
    plt.close(figure)


if __name__ == "__main__":
    main()
