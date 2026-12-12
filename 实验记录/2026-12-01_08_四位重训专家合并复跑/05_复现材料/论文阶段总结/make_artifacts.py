"""Create the paper's tables and figure from archived LIBERO outcomes."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LAYOUTS = ("moving_table", "fixed_table")
METHODS = {
    ("dual", "independent"): "Independent experts",
    ("dual", "merged"): "MergeVLA, original base",
    ("dual", "merged_goal_base"): "MergeVLA, Goal base",
    ("dual", "mean"): "Parameter averaging",
    ("dual", "router"): "Auto routing, original base",
    ("wrist", "merged"): "Wrist only, prior weights",
}
EXPERTS = {
    1: ("T1 Drawer", "Goal+layout-balanced", "61300"),
    2: ("T2 Plate", "Goal+policy-demonstrations", "61000"),
    3: ("T3 Bowl", "Goal+policy-demonstrations", "61200"),
    4: ("T4 Bottle", "Goal+layout-balanced", "61500"),
}


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


rollouts = read("all-method-rollouts.csv")
assert len(rollouts) == 384
assert {(row["camera"], row["method"]) for row in rollouts} == set(METHODS)
cells = set(product(LAYOUTS, range(1, 5), range(1, 5), (10, 11)))
hashes = {}
totals = Counter()
scope = Counter()
own = Counter()
for key in METHODS:
    seen = set()
    for row in rollouts:
        if (row["camera"], row["method"]) != key:
            continue
        layout, station, task, state = row["layout"], int(row["station"]), int(row["task"]), int(row["state_index"])
        identity = (layout, station, task, state)
        assert identity not in seen and row["success"] in ("0", "1")
        seen.add(identity)
        assert row["base_y_cm"] == str((-9, -3, 3, 9)[station - 1])
        digest = row["state_sha256"]
        assert len(digest) == 64 and hashes.setdefault((task, state), digest) == digest
        success = int(row["success"])
        totals[key, layout] += success
        scope[key, station == task] += success
        if key == ("dual", "independent") and station == task:
            own[task] += success
    assert seen == cells

holdout = read("specialist-holdout.csv")
assert sum(int(row["trials"]) for row in holdout) == 360
with (ROOT / "policy_rows.tex").open("w", encoding="utf-8") as file:
    print(r"\begin{tabular}{@{}lrrr@{}}\hline", file=file)
    print(r"Configuration & A & B & Total \\\hline", file=file)
    for key, label in METHODS.items():
        moving, fixed = (totals[key, layout] for layout in LAYOUTS)
        print(f"{label} & {moving}/32 & {fixed}/32 & {moving + fixed}/64 " + r"\\", file=file)
    print(r"\hline\end{tabular}", file=file)

with (ROOT / "expert_rows.tex").open("w", encoding="utf-8") as file:
    print(r"\begin{tabular}{@{}lrrr@{}}\hline", file=file)
    print(r"Specialist & Paired & Holdout A & Holdout B \\\hline", file=file)
    for task, (label, candidate, seed) in EXPERTS.items():
        selected = [row for row in holdout if (row["task"], row["candidate"], row["seed_start"])
                    == (str(task), candidate, seed)]
        assert len(selected) == 2 and {row["layout"] for row in selected} == set(LAYOUTS)
        entries = {row["layout"]: row for row in selected}
        counts = []
        for layout in LAYOUTS:
            row = entries[layout]
            assert int(row["trials"]) == 20 and 0 <= int(row["success"]) <= 20
            counts.append(f'{row["success"]}/20')
        print(f"{label} & {own[task]}/4 & {counts[0]} & {counts[1]} " + r"\\", file=file)
    print(r"\hline\end{tabular}", file=file)

fig, ax = plt.subplots(figsize=(3.40, 1.70))
fig.subplots_adjust(left=.15, right=.99, bottom=.19, top=.77)
for key, label, color, shift in (
    (("dual", "independent"), "Independent", "#315A87", -.23),
    (("dual", "merged_goal_base"), "Goal MergeVLA", "#007D72", 0),
    (("dual", "mean"), "Parameter avg.", "#BC7618", .23),
):
    for index, (home, denominator) in enumerate(((True, 16), (False, 48))):
        n = scope[key, home]
        rate = 100 * n / denominator
        ax.bar(index + shift, rate, width=.205, color=color, label=label if index == 0 else None, zorder=2)
        ax.text(index + shift, rate + 2, f"{n}/{denominator}", ha="center", va="bottom",
                color="#243344", fontsize=7)
ax.set(ylim=(0, 110), xlim=(-.53, 1.53), yticks=(0, 25, 50, 75, 100))
ax.set_xticks((0, 1), ("Training stations", "Cross-station"))
ax.set_ylabel("Success rate (%)", fontsize=7.5)
ax.tick_params(length=0, labelsize=7.2)
ax.grid(axis="y", color="#dde2e8", linewidth=.55, zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#bdc6d0")
ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.008), ncol=3, frameon=False,
          fontsize=6.75, handlelength=.95, columnspacing=1.05, borderaxespad=.25)
fig.savefig(ROOT / "station_scope.pdf")
fig.savefig(ROOT / "station_scope.png", dpi=260)
plt.close(fig)
print("Validated 384 paired rollouts and 360 prior holdout rollouts. Wrote two tables and station_scope.pdf.")
