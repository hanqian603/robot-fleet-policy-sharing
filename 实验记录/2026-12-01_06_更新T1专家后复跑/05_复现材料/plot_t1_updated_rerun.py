#!/usr/bin/env python3
"""REQ-20261201-001: verify + plot updated T1 (open middle drawer) rerun.

Reads the four archived T1 CSVs and the full rerun summary, checks the
initial-state pairing, and plots T1 and the four independent experts.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "03_实验数据" / "T1_配对图输入"
ROLLOUTS = DATA.parent / "summaries" / "new-experts-rollouts.csv"
OUT = ROOT / "02_图片与回放" / "数据图"

FILES = {
    "Independent expert (updated)": (
        "updated-independent.csv",
        "prior-independent.csv",
    ),
    "MergeVLA merged (updated)": (
        "updated-merged.csv",
        "prior-merged.csv",
    ),
}

LAYOUTS = [("moving_table", "Table moves with arm"), ("fixed_table", "Fixed table")]
STATIONS = [1, 2, 3, 4]
STATE_IDS = [10, 11]
TASK_NAMES = {
    1: "Open middle drawer",
    2: "Push plate to stove front",
    3: "Put bowl on plate",
    4: "Put wine bottle on rack",
}


def load(fname):
    df = pd.read_csv(DATA / fname)
    assert len(df) == 16, f"{fname}: expected 16 rows, got {len(df)}"
    assert df["task"].eq(1).all(), f"{fname}: non-T1 task row"
    assert df["selected_task"].eq("T1").all(), f"{fname}: selected_task != T1"
    assert set(df["layout"]) == {l for l, _ in LAYOUTS}, f"{fname}: bad layouts"
    assert set(df["station"]) == set(STATIONS), f"{fname}: bad stations"
    assert set(df["state_index"]) == set(STATE_IDS), f"{fname}: bad state ids"
    assert not df.duplicated(["layout", "station", "state_index"]).any(), (
        f"{fname}: duplicated layout/station/state row"
    )
    assert df["success"].isin([0, 1]).all(), f"{fname}: success not 0/1"
    return df


def check_hash_pairing(dfs):
    """state_index <-> state_sha256 must be 1:1 and identical in every file."""
    mapping = None
    for name, df in dfs.items():
        m = df.drop_duplicates("state_index").set_index("state_index")["state_sha256"]
        assert m.index.is_unique and len(m) == 2, f"{name}: hash mapping not 1:1"
        assert (df["state_sha256"] == df["state_index"].map(m)).all(), (
            f"{name}: state_index/sha256 mismatch inside file"
        )
        if mapping is None:
            mapping = m
        else:
            assert m.to_dict() == mapping.to_dict(), f"{name}: hash mapping differs"
    return mapping.to_dict()


def counts(df):
    return (
        df.groupby(["layout", "station"])["success"].sum()
        .reindex(pd.MultiIndex.from_product(
            [[l for l, _ in LAYOUTS], STATIONS], names=["layout", "station"]))
        .fillna(0).astype(int)
    )


def own_task_table(rollouts):
    """Calculate success rates on each independent expert's assigned task."""
    data = pd.read_csv(rollouts)
    experts = data.loc[data["camera"].eq("dual") & data["method"].eq("independent")]
    keys = ["task", "layout", "station", "state_index"]
    observed = pd.MultiIndex.from_frame(experts[keys])
    expected = pd.MultiIndex.from_product(
        [TASK_NAMES, [layout for layout, _ in LAYOUTS], STATIONS, STATE_IDS],
        names=keys,
    )
    assert observed.is_unique and observed.sort_values().equals(expected.sort_values())
    assert experts["selected_task"].eq("T" + experts["task"].astype(str)).all()
    assert experts["success"].isin([0, 1]).all()

    def rate(runs):
        successes = int(runs["success"].sum())
        return f"{successes}/{len(runs)} ({successes / len(runs):.1%})"

    rows = []
    for task, name in TASK_NAMES.items():
        assigned = experts.loc[experts["task"].eq(task)]
        training_station = assigned.loc[assigned["station"].eq(task)]
        cells = [f"T{task}  {name} (S{task})"]
        for scope in (training_station, assigned):
            cells.extend(rate(scope.loc[scope["layout"].eq(layout)]) for layout, _ in LAYOUTS)
            cells.append(rate(scope))
        rows.append(cells)
    return rows


dfs = {k: load(v[0]) for k, v in FILES.items()}
prior_dfs = {k: load(v[1]) for k, v in FILES.items()}
hash_map = check_hash_pairing({
    name: load(name) for file_pair in FILES.values() for name in file_pair
})

upd = {k: counts(df) for k, df in dfs.items()}
pri = {k: counts(df) for k, df in prior_dfs.items()}

# ---- summary table -------------------------------------------------------
rows = []
for model in FILES:
    for layout, label in LAYOUTS:
        for st in STATIONS:
            rows.append({
                "model": model,
                "layout": label,
                "station": f"S{st}",
                "updated_success": upd[model][(layout, st)],
                "prior_success": pri[model][(layout, st)],
                "runs_per_cell": 2,
            })
summary = pd.DataFrame(rows)
summary.to_csv(DATA / "summary_counts.csv", index=False)


def split(c):
    in_station = int(sum(c[(l, 1)] for l, _ in LAYOUTS))
    cross = int(sum(c[(l, s)] for l, _ in LAYOUTS for s in [2, 3, 4]))
    return in_station, cross


splits = {m: split(upd[m]) for m in FILES}
prior_all_zero = all(
    pri[m].eq(0).all() for m in FILES
)

# ---- figure --------------------------------------------------------------
expert_rows = own_task_table(ROLLOUTS)
colors = {"Independent expert (updated)": "#2166ac",
          "MergeVLA merged (updated)": "#b2182b"}
width, offsets = 0.36, (-0.19, 0.19)
models = list(FILES)

fig = plt.figure(figsize=(10.8, 6.75))
upper = fig.add_gridspec(1, 2, left=0.082, right=0.98, bottom=0.515, top=0.885, wspace=0.08)
first = fig.add_subplot(upper[0])
axes = [first, fig.add_subplot(upper[1], sharey=first)]
axes[1].tick_params(labelleft=False)
for ax, (layout, label) in zip(axes, LAYOUTS):
    for mi, model in enumerate(models):
        vals = [upd[model][(layout, st)] for st in STATIONS]
        xs = [i + offsets[mi] for i in range(len(STATIONS))]
        ax.bar(xs, vals, width=width, color=colors[model], label=model, zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.07, f"{v}/2", ha="center", va="bottom",
                    fontsize=9, color=colors[model])
    ax.axhline(0, ls="--", lw=1.2, color="#888888", zorder=2, clip_on=False)
    ax.set_title(label, fontsize=12)
    ax.set_xticks(range(len(STATIONS)))
    ax.set_xticklabels([f"S{s}" for s in STATIONS], fontsize=10)
    for tick, s in zip(ax.get_xticklabels(), STATIONS):
        if s == 1:
            tick.set_color("#2166ac")
            tick.set_fontweight("bold")
    ax.set_yticks([0, 1, 2])
    ax.set_ylim(-0.10, 2.45)
    ax.grid(axis="y", ls=":", lw=0.6, color="#cccccc", zorder=0)

axes[0].set_ylabel("Successful runs (out of 2)")
axes[0].legend(loc="upper center", fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
fig.suptitle(
    "T1 open middle drawer — outcomes after updating the expert",
    fontsize=11.5,
)
fig.text(
    0.5, 0.444,
    "S1 is the expert’s training station. S2–S4 are other stations.  "
    "Dashed line shows the prior result (0/2 in every cell).",
    ha="center", fontsize=8.5, color="#555555",
)
panel = fig.add_axes([0.082, 0.033, 0.898, 0.355])
panel.axis("off")
panel.text(
    0, 0.98, "Independent experts on their assigned tasks",
    fontsize=12, weight="semibold", va="top",
)
task_width = 0.285
scope_width = (1 - task_width) / 2
for index, title in enumerate(("Training station", "All four stations")):
    panel.text(
        task_width + (index + 0.5) * scope_width, 0.82, title,
        ha="center", va="center", fontsize=9.5, weight="semibold",
    )
columns = ["Expert and task"] + ["Table moves", "Fixed table", "Overall"] * 2
table = panel.table(
    cellText=expert_rows, colLabels=columns,
    colWidths=[task_width] + [scope_width / 3] * 6,
    cellLoc="center", bbox=[0, 0.055, 1, 0.70],
)
table.auto_set_font_size(False)
table.set_fontsize(9)
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("white")
    cell.set_linewidth(1)
    cell.set_facecolor("#eaf0f6" if row == 0 else ("#f4f7fa" if row % 2 else "white"))
    text = cell.get_text()
    text.set_color("#253447")
    if col == 0:
        text.set_ha("left")
        cell.PAD = 0.035
    if row == 0 or col in (3, 6):
        text.set_weight("semibold")
panel.axvline(task_width + scope_width, ymin=0.055, ymax=0.755, color="#b7c4d2", lw=0.8)
panel.text(
    0, -0.025, "T1 uses the updated checkpoint. T2–T4 use the original checkpoints.",
    va="top", fontsize=8.5, color="#555555",
)

fig.savefig(OUT / "t1_updated_rerun.pdf", bbox_inches="tight")
fig.savefig(OUT / "t1_updated_rerun.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---- console report ------------------------------------------------------
print("hash mapping (verified identical across all 4 files):")
for k, v in sorted(hash_map.items()):
    print(f"  state_index {k}: {v}")
print(f"prior version all cells 0/2: {prior_all_zero}")
for m in models:
    i, c = splits[m]
    print(f"{m}: in-station S1 {i}/4, cross-station S2-S4 {c}/12, "
          f"total {(i + c)}/16")
for row in expert_rows:
    print(" | ".join(row))
print(f"figure + summary written to {OUT}")
