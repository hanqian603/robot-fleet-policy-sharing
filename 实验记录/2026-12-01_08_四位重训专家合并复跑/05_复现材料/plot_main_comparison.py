#!/usr/bin/env python3
"""Four-station main comparison figure.

Reads a rollout CSV with columns:
    camera, method, layout, station, base_y_cm, task, name, state_index,
    state_sha256, success, steps, selected_task, router_scores
and produces a 2-column (layout) x N-row (method) figure of 4x4 heatmaps
(station rows x task columns), each cell annotated with successes/rounds.
Also emits an aggregated per-cell CSV and a paired-validation report.

Additional ablation methods (extra values in the `method` column, same
schema) are automatically added as extra rows in the figure.

Only actual data is read and plotted; missing cells are shown as 0/0 and
all-zero cells are shown truthfully as 0/n.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

LAYOUTS = ["moving_table", "fixed_table"]
LAYOUT_TITLES = {
    "moving_table": "Arm and table move together",
    "fixed_table": "Arm moves, table fixed",
}
METHOD_ORDER = ["independent", "merged", "merged_goal_base", "mean", "router", "wrist/merged"]
METHOD_TITLES = {
    "independent": "Independent experts",
    "merged": "MergeVLA, original base",
    "merged_goal_base": "MergeVLA, Goal base",
    "mean": "Parameter average",
    "wrist/merged": "Wrist only (prior weights)",
    "router": "Auto router, original base",
}
BASE_Y = {1: -9, 2: -3, 3: 3, 4: 9}
STATIONS = [1, 2, 3, 4]
TASK_IDS = [1, 2, 3, 4]


def luminance(rgb):
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = [lin(c) for c in rgb[:3]]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_color_for(value, vmin, vmax, cmap):
    if vmax <= vmin:
        norm_v = 0.5
    else:
        norm_v = (value - vmin) / (vmax - vmin)
    rgba = cmap(norm_v)
    return "white" if luminance(rgba) < 0.35 else "black"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="input rollout CSV")
    ap.add_argument("--outdir", default=".", type=Path)
    ap.add_argument("--pdf", default="four-station-main.pdf")
    ap.add_argument("--png", default="four-station-main.png")
    ap.add_argument("--agg-csv", default="four-station-main-aggregated.csv")
    ap.add_argument("--validation", default="four-station-main-validation.txt")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    df["method"] = df["method"].where(df["camera"] == "dual", df["camera"] + "/" + df["method"])
    df["success"] = df["success"].astype(int)

    # ---- per-cell aggregation --------------------------------------------
    agg = (df.groupby(["method", "layout", "station", "task"])
             .agg(successes=("success", "sum"), rounds=("success", "size"))
             .reset_index())
    agg["rate"] = agg["successes"] / agg["rounds"]

    # ---- diagonal / cross-station totals per method+layout ---------------
    agg["diagonal"] = agg["station"] == agg["task"]
    diag = (agg.groupby(["method", "layout", "diagonal"])
             .agg(cells=("successes", "size"),
                  successes=("successes", "sum"),
                  rounds=("rounds", "sum"))
             .reset_index())

    # ---- paired validation -----------------------------------------------
    # Paired design: within (method, layout, task), the same set of initial
    # states (state_sha256) must appear at every station, and each method
    # must use the same initial states per task.
    lines = []
    ok_all = True
    for (method, layout), g in df.groupby(["method", "layout"]):
        for ta, tg in g.groupby("task"):
            sets = {st: set(cell["state_sha256"])
                    for st, cell in tg.groupby("station")}
            ref_key = sorted(sets)[0]
            ref = sets[ref_key]
            bad = [st for st in sorted(sets) if sets[st] != ref]
            if bad:
                ok_all = False
                for st in bad:
                    lines.append(
                        f"MISMATCH {method}/{layout}/T{ta}: station {st} "
                        f"initial-state set differs from station {ref_key}")
            else:
                lines.append(
                    f"OK {method}/{layout}/T{ta}: stations share the same "
                    f"{len(ref)} initial states (paired across stations)")
        rounds_per_cell = g.groupby(["station", "task"]).size()
        lines.append(
            f"INFO {method}/{layout}: rounds per cell "
            f"min={rounds_per_cell.min()}, max={rounds_per_cell.max()}")
    dup = df.groupby(["method", "layout", "station", "task"])[
        "state_sha256"].nunique()
    size = df.groupby(["method", "layout", "station", "task"]).size()
    if (dup < size).any():
        ok_all = False
        lines.append("WARNING: a state_sha256 appears twice within one cell")
    else:
        lines.append("OK: every rollout in a cell uses a distinct initial state")
    # cross-method consistency: same initial states per (layout, task)
    method_sets_ok = True
    for (layout, ta), g in df.groupby(["layout", "task"]):
        sets = {m: set(cell["state_sha256"])
                for m, cell in g.groupby("method")}
        if len({frozenset(s) for s in sets.values()}) > 1:
            ok_all = False
            method_sets_ok = False
            lines.append(
                f"MISMATCH {layout}/T{ta}: methods use different initial states")
    if method_sets_ok:
        lines.append(
            "OK: all methods share identical initial states per layout/task")
    lines.insert(0, f"paired_validation_passed={ok_all}")

    # ---- write summary CSV ------------------------------------------------
    summary_rows = []
    for (method, layout), g in diag.groupby(["method", "layout"]):
        d = g[g["diagonal"]].iloc[0] if (g["diagonal"]).any() else None
        c = g[~g["diagonal"]].iloc[0] if (~g["diagonal"]).any() else None
        summary_rows.append({
            "method": method, "layout": layout,
            "diagonal_cells": int(d["cells"]) if d is not None else 0,
            "diagonal_successes": int(d["successes"]) if d is not None else 0,
            "diagonal_rounds": int(d["rounds"]) if d is not None else 0,
            "cross_cells": int(c["cells"]) if c is not None else 0,
            "cross_successes": int(c["successes"]) if c is not None else 0,
            "cross_rounds": int(c["rounds"]) if c is not None else 0,
        })
    summary = pd.DataFrame(summary_rows)
    with (args.outdir / args.agg_csv).open("w",newline="") as f:
        f.write("# per-cell successes/rounds (rate = successes/rounds)\n")
        agg_out = agg[["method", "layout", "station", "task",
                       "successes", "rounds", "rate"]]
        agg_out.to_csv(f, index=False)
        f.write("\n# diagonal vs cross-station totals per method+layout\n")
        summary.to_csv(f, index=False)

    with (args.outdir / args.validation).open("w") as f:
        f.write("\n".join(lines) + "\n")
    if not ok_all:
        raise ValueError("Initial-state pairing failed.")

    # ---- figure ------------------------------------------------------------
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    methods += sorted(set(df["method"]) - set(methods))
    layouts = [l for l in LAYOUTS if l in set(df["layout"])]
    layouts += sorted(set(df["layout"]) - set(layouts))

    cmap = LinearSegmentedColormap.from_list(
        "succ", ["#f5f5f5", "#c7e9b4", "#7fcdbb", "#41b6c4",
                 "#2c7fb8", "#253494"])
    nrows, ncols = len(methods), len(layouts)
    fig, axes = plt.subplots(nrows,ncols,figsize=(9, 2.95*nrows+0.8),squeeze=False)
    vmax = max(1.0, float(agg["rate"].max()))
    for i, method in enumerate(methods):
        for j, layout in enumerate(layouts):
            ax = axes[i][j]
            sub = agg[(agg["method"] == method) & (agg["layout"] == layout)]
            if len(sub) != 16:
                raise ValueError(f"Incomplete panel for {method}, {layout}")
            mat_rate = np.zeros((4, 4))
            mat_s = np.zeros((4, 4), dtype=int)
            mat_n = np.zeros((4, 4), dtype=int)
            for _, r in sub.iterrows():
                si, ti = STATIONS.index(int(r["station"])), TASK_IDS.index(int(r["task"]))
                mat_rate[si, ti] = r["rate"]
                mat_s[si, ti] = int(r["successes"])
                mat_n[si, ti] = int(r["rounds"])
            ax.imshow(mat_rate, cmap=cmap, vmin=0.0, vmax=vmax, aspect="equal")
            for si in range(4):
                for ti in range(4):
                    v = mat_rate[si, ti]
                    label = f"{mat_s[si, ti]}/{mat_n[si, ti]}"
                    home = method == "independent" and si == ti
                    if home:
                        ax.add_patch(Rectangle((ti-.47, si-.47), .94, .94, fill=False,
                                               linewidth=1.6, edgecolor="#cd7517"))
                        label += f"\n{v:.0%}"
                    ax.text(ti, si, label, ha="center", va="center", fontsize=10,
                            color=text_color_for(v, 0.0, vmax, cmap))
            ax.set_xticks(range(4))
            ax.set_xticklabels([f"T{t}" for t in TASK_IDS],fontsize=9)
            ax.set_yticks(range(4))
            ax.set_yticklabels(
                [f"S{s} ({BASE_Y[s]:+d} cm)" for s in STATIONS], fontsize=9)
            if i == 0:
                ax.set_title(LAYOUT_TITLES.get(layout, layout), fontsize=12)
            if j == 0:
                label = METHOD_TITLES.get(method,method)
                ax.set_ylabel(label, fontsize=11)
            ax.set_xticks(np.arange(-.5,4),minor=True)
            ax.set_yticks(np.arange(-.5,4),minor=True)
            ax.grid(which="minor",color="white",linewidth=1)
            ax.tick_params(which="minor",length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle("Four-station rerun with retrained specialists",fontsize=15,fontweight="bold",y=0.99)
    fig.text(.5,.023,"T1 Open drawer  |  T2 Push plate  |  T3 Bowl on plate  |  T4 Bottle on rack",
             fontsize=9,ha="center")
    fig.text(.5,.009,"Outlined cells show each independent expert on its own task at its training station.",
             fontsize=8.5,ha="center",color="#4a4a4a")
    fig.text(.5,.989-.55/fig.get_figheight(),
             "Successful rollouts / total at each station and task. Two paired initial states per cell.",
             fontsize=9,ha="center")
    fig.tight_layout(rect=(0,.55/fig.get_figheight(),1,1-.70/fig.get_figheight()))
    fig.savefig(args.outdir / args.pdf)
    fig.savefig(args.outdir / args.png,dpi=200)
    print("wrote", args.pdf, args.png, args.agg_csv, args.validation)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
