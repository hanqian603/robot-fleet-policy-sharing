#!/usr/bin/env python3
"""Nine-station paired statistics -- REQ-20261201-007.

Standalone formal-analysis script for the cross-station generalization
experiment (plan: shared/cross-station-generalization-20261201/plan.md):

    3 core methods (independent, merged_goal_base, mean)
    x 4 tasks (T1..T4)
    x 9 station offsets (-12..+12 cm)
    x 2 layouts (A = arm+scene, B = arm only)
    x 8 frozen seeds (64000..64007)
  = 1728 core rollouts; optional controls original_base / multistation
    add 576 rows each.

Usage:
    python analyze_nine_station.py [data_root]

data_root must contain one subdirectory per method, each holding
T1.csv .. T4.csv with columns:
    task, method, layout, station, base_y_cm, home_y_cm, is_home,
    is_unseen, reset_seed, sim_state_sha256, initial_pose_sha256,
    success, steps, failure_label, failure_evidence

If the formal data is not there yet the script writes NO_DATA.md and
exits 0 -- it NEVER fabricates numbers (hard constraint of the request).
"""
from pathlib import Path
import argparse
import json
import math
import sys
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
PROJECT = Path(r"D:\codex\kimi-joint\shared\cross-station-generalization-20261201")
OUT = Path(__file__).resolve().parent
SEEDS_JSON = OUT / "cross_station_seeds.json"

CORE_METHODS = ["independent", "merged_goal_base", "mean"]
CONTROL_METHODS = ["original_base", "multistation"]
METHOD_LABEL = {
    "independent": "Independent expert",
    "merged_goal_base": "MergeVLA merged (goal base)",
    "mean": "Parameter average",
    "original_base": "Original MergeVLA base (control)",
    "multistation": "Multistation-trained (control)",
}
TASKS = ["T1", "T2", "T3", "T4"]
TASK_NAMES = {"T1": "open middle drawer", "T2": "push plate",
              "T3": "place bowl", "T4": "place bottle"}
LAYOUT_NAMES = {"moving_table": "A: arm+scene", "fixed_table": "B: arm only"}
CANDIDATE_SUBDIRS = ["formal", "formal-eval", "formal_eval", "eval",
                     "results", "full-eval"]

REQUIRED_COLS = [
    "task", "method", "layout", "station", "base_y_cm", "home_y_cm",
    "is_home", "is_unseen", "reset_seed", "sim_state_sha256",
    "initial_pose_sha256", "success", "steps", "failure_label",
    "failure_evidence",
]

FALLBACK_SEEDS = list(range(64000, 64008))
FALLBACK_STATIONS = [-12, -9, -6, -3, 0, 3, 6, 9, 12]
FALLBACK_TRAIN = {"T1": -9, "T2": -3, "T3": 3, "T4": 9}

CN_TZ = timezone(timedelta(hours=8))


def load_seed_table():
    if SEEDS_JSON.exists():
        with open(SEEDS_JSON, encoding="utf-8") as f:
            j = json.load(f)
        return (list(j["test_seeds"]), list(j["station_offsets_cm"]),
                dict(j["training_offsets_cm"]))
    return FALLBACK_SEEDS, FALLBACK_STATIONS, FALLBACK_TRAIN


SEEDS, STATIONS, TRAIN_OFFSET = load_seed_table()
EXPECTED_CORE_ROWS = len(CORE_METHODS) * len(TASKS) * len(STATIONS) * 2 * len(SEEDS)
EXPECTED_PER_METHOD = len(TASKS) * len(STATIONS) * 2 * len(SEEDS)


# --------------------------------------------------------------------------
# 0. Locate data
# --------------------------------------------------------------------------
def find_data_root(arg):
    root = Path(arg) if arg else PROJECT
    for base in [root] + [root / s for s in CANDIDATE_SUBDIRS]:
        if not base.is_dir():
            continue
        if all((base / m / f"{t}.csv").exists()
               for m in CORE_METHODS for t in TASKS):
            return base
    return None


def write_no_data(probed):
    stamp = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S %z")
    lines = [
        "# NO_DATA —— 正式评测数据尚未生成", "",
        f"- 检查时间：{stamp}",
        f"- 数据根目录参数：{sys.argv[1] if len(sys.argv) > 1 else '(默认)'}",
        f"- 依次探测的位置：", "",
    ]
    lines += [f"  - `{p}`" for p in probed]
    lines += [
        "",
        "## 期望的目录结构",
        "",
        "```",
        "<data_root>/",
        "  independent/T1.csv .. T4.csv",
        "  merged_goal_base/T1.csv .. T4.csv",
        "  mean/T1.csv .. T4.csv",
        "  original_base/   (对照，可选)",
        "  multistation/    (对照，可选)",
        "```",
        "",
        "每个 CSV 需含列：" + ", ".join(REQUIRED_COLS),
        "",
        "## 下一步",
        "",
        "1. 待全部专家通过训练工位 holdout ≥18/20 门槛后，生成正式 1728 条"
        "配对 rollout（8 个冻结种子 64000–64007）。",
        "2. 将数据放到上述结构后重新运行本脚本：",
        "",
        "```bat",
        "python analyze_nine_station.py <data_root>",
        "```",
        "",
        "脚本将自动完成：行数/种子/哈希配对验证 → 站点曲线图 → 80% 泛化宽度"
        "→ 专家↔合并成败转移 + McNemar 精确检验 → offset×layout×model "
        "logistic 回归，全部输出到本目录。",
        "",
        "_本说明由脚本自动生成；脚本在数据缺失时只写此文件，绝不合成任何数字。_",
    ]
    (OUT / "NO_DATA.md").write_text("\n".join(lines), encoding="utf-8")
    print("正式数据不存在，已写出 NO_DATA.md；未生成任何结果数字。")


# --------------------------------------------------------------------------
# 1. Load + validate
# --------------------------------------------------------------------------
def load_all(data_root):
    frames, report = [], []
    present = [m for m in CORE_METHODS + CONTROL_METHODS
               if (data_root / m).is_dir()]
    for m in present:
        for t in TASKS:
            fp = data_root / m / f"{t}.csv"
            if not fp.exists():
                if m in CORE_METHODS:
                    raise AssertionError(f"缺少核心文件 {fp}")
                continue
            df = pd.read_csv(fp)
            assert df["method"].eq(m).all(), f"方法字段与路径不符: {fp}"
            normalized_task = df["task"].astype(str).str.removeprefix("T").radd("T")
            assert normalized_task.eq(t).all(), f"任务字段与路径不符: {fp}"
            df["task"] = normalized_task
            frames.append(df)
            report.append(f"读取 {fp} : {len(df)} 行")
    df = pd.concat(frames, ignore_index=True)

    # column presence
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    assert not missing, f"缺列: {missing}"

    # core row count
    core = df[df["method"].isin(CORE_METHODS)]
    assert len(core) == EXPECTED_CORE_ROWS, (
        f"核心三方法总行数应为 {EXPECTED_CORE_ROWS}，实际 {len(core)}")
    report.append(f"核心三方法总行数 = {len(core)} (期望 {EXPECTED_CORE_ROWS})")

    # per-method rows
    for m in present:
        n = len(df[df["method"] == m])
        assert n == EXPECTED_PER_METHOD, f"{m}: 期望 {EXPECTED_PER_METHOD} 行, 实际 {n}"
        report.append(f"  {m}: {n} 行 OK")

    # grids
    assert set(df["task"]) == set(TASKS), "task 集合不符"
    assert df["success"].isin([0, 1]).all(), "success 必须 0/1"
    layouts = list(LAYOUT_NAMES)
    assert set(df["layout"]) == set(layouts), "布局名与评测协议不一致"
    report.append(f"布局 = {layouts}")

    # 8 frozen seeds per cell + identical across cells/methods
    cell = (df.groupby(["method", "task", "layout", "station"])["reset_seed"]
              .agg(["nunique", "count"]))
    assert (cell["nunique"] == len(SEEDS)).all(), (
        "存在格子的种子数 ≠ 8：\n"
        + str(cell[cell["nunique"] != len(SEEDS)]))
    assert (cell["count"] == len(SEEDS)).all(), "格子内种子重复"
    used = set(df["reset_seed"].unique())
    assert used == set(SEEDS), f"种子集合与冻结表不符: {sorted(used)}"
    report.append(f"每格恰 {len(SEEDS)} 个冻结种子，种子集合与 "
                  f"cross_station_seeds.json 一致 OK")

    # duplicate check
    dup = df.duplicated(["method", "task", "layout", "station", "reset_seed"])
    assert not dup.any(), f"存在重复 (method,task,layout,station,seed) 行: {dup.sum()}"

    # hash pairing across methods, item by item
    item_cols = ["task", "layout", "station", "reset_seed"]
    pivot = df.pivot_table(index=item_cols, columns="method",
                           values=["sim_state_sha256", "initial_pose_sha256"],
                           aggfunc="first")
    n_items = len(pivot)
    assert n_items == len(TASKS) * 2 * len(STATIONS) * len(SEEDS), (
        f"配对项数应为 {len(TASKS)*2*len(STATIONS)*len(SEEDS)}，实际 {n_items}")
    bad = []
    for m in present:
        for col in ["sim_state_sha256", "initial_pose_sha256"]:
            if pivot[(col, m)].isna().any():
                bad.append(f"{m}: 缺 {col}")
                continue
            ref = pivot[(col, present[0])]
            if not (pivot[(col, m)] == ref).all():
                bad.append(f"{m}: {col} 与 {present[0]} 不一致")
    assert not bad, "哈希配对失败:\n" + "\n".join(bad)
    report.append(f"逐项哈希配对 OK：{n_items} 个 (task,layout,station,seed) 项"
                  f"在 {len(present)} 个方法间 sim_state/initial_pose 完全一致")

    # offset grid + home/unseen flags
    df["offset_cm"] = df["base_y_cm"]
    df["offset_from_home_cm"] = df["base_y_cm"] - df["home_y_cm"]
    assert set(df["offset_cm"]) == set(STATIONS), (
        f"偏移超出 9 工位网格: {sorted(df['offset_cm'].unique())}")
    assert df["home_y_cm"].eq(df["task"].map(TRAIN_OFFSET)).all(), "训练工位偏移与协议不一致"
    assert df["offset_cm"].eq(df["station"].map(dict(enumerate(STATIONS, 1)))).all(), "工位编号与偏移不一致"
    df["expect_home"] = df.apply(
        lambda r: r["offset_cm"] == TRAIN_OFFSET.get(r["task"]), axis=1)
    df["expect_unseen"] = ~df["offset_cm"].isin(set(TRAIN_OFFSET.values()))
    flag_bad = df[(df["is_home"].astype(bool) != df["expect_home"])
                  | (df["is_unseen"].astype(bool) != df["expect_unseen"])]
    assert flag_bad.empty, (
        f"is_home/is_unseen 标记与工位表不符 {len(flag_bad)} 行，例：\n"
        + flag_bad.head().to_string())
    report.append("世界偏移、训练工位和 is_home/is_unseen 标记核对 OK")
    return df, layouts, present, report


# --------------------------------------------------------------------------
# 2. Exact McNemar (sign-test form, no scipy needed)
# --------------------------------------------------------------------------
def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    lo, hi = min(b, c), max(b, c)

    def cdf(k):  # P(X <= k), X~Bin(n,1/2)
        return sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n

    p = 2 * min(cdf(lo), 1 - cdf(hi - 1))
    return min(1.0, p)


# --------------------------------------------------------------------------
# 3. Logistic regression (IRLS) with cluster-robust SEs, no statsmodels
# --------------------------------------------------------------------------
def fit_logit(y, X, clusters, max_iter=200, tol=1e-8):
    """IRLS fit of Bernoulli GLM. Returns beta, cluster-robust standard errors,
    converged flag, separation flag."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    beta = np.zeros(k)
    converged = False
    for _ in range(max_iter):
        eta = X @ beta
        mu = 1 / (1 + np.exp(-np.clip(eta, -40, 40)))
        W = np.clip(mu * (1 - mu), 1e-10, None)
        XtW = X.T * W
        H = XtW @ X
        g = X.T @ (y - mu)
        step = np.linalg.solve(H, g)
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta, converged = beta_new, True
            break
        beta = beta_new
    eta = X @ beta
    separation = bool(np.max(np.abs(beta)) > 15) or bool(np.max(np.abs(eta)) > 35)
    if not converged or separation:
        return beta, np.full(k, np.nan), converged, separation
    mu = 1 / (1 + np.exp(-np.clip(eta, -40, 40)))
    W = np.clip(mu * (1 - mu), 1e-10, None)
    H = (X.T * W) @ X
    Hinv = np.linalg.inv(H)
    # cluster-robust sandwich
    resid = (y - mu).reshape(-1, 1)
    meat = np.zeros((k, k))
    cl = pd.factorize(pd.Series(clusters))[0]
    for gidx in np.unique(cl):
        Xg = X[cl == gidx]
        ug = resid[cl == gidx]
        s = Xg.T @ ug
        meat += s @ s.T
    G = len(np.unique(cl))
    corr = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0
    vcov = corr * Hinv @ meat @ Hinv
    se = np.sqrt(np.diag(vcov))
    return beta, se, converged, separation


def normal_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


# --------------------------------------------------------------------------
# 4. Analyses
# --------------------------------------------------------------------------
def rate_table(df):
    g = (df.groupby(["method", "task", "layout", "offset_cm"])
          .agg(successes=("success", "sum"), n=("success", "size"))
          .reset_index())
    g["rate"] = g["successes"] / g["n"]
    return g


def scope_table(df):
    scopes = {
        "all": df,
        "home": df[df["expect_home"]],
        "other_arm": df[~df["expect_home"] & ~df["expect_unseen"]],
        "unseen": df[df["expect_unseen"]],
    }
    tables = []
    for scope, rows in scopes.items():
        for group in (["method"], ["method", "layout"]):
            summary = (rows.groupby(group)["success"].agg(successes="sum", n="size")
                       .reset_index())
            if "layout" not in group:
                summary["layout"] = "all"
            summary["scope"] = scope
            summary["rate"] = summary["successes"] / summary["n"]
            tables.append(summary[["method", "layout", "scope", "successes", "n", "rate"]])
    return pd.concat(tables, ignore_index=True)


def plot_curves(df, layouts, methods):
    mcolors = {"independent": "#2166ac", "merged_goal_base": "#b2182b",
               "mean": "#1b7837", "original_base": "#7570b3",
               "multistation": "#e08214"}
    fig, axes = plt.subplots(
        2, 4, figsize=(15, 6.4), sharex=True,
        gridspec_kw={"hspace": 0.32, "wspace": 0.18})
    train_set = set(TRAIN_OFFSET.values())
    unseen = [s for s in STATIONS if s not in train_set]
    for row, lay in enumerate(layouts):
        for col, t in enumerate(TASKS):
            ax = axes[row, col]
            sub = df[(df["layout"] == lay) & (df["task"] == t)]
            if sub.empty:
                continue
            for m in methods:
                r = (sub[sub["method"] == m]
                     .groupby("offset_cm")["success"].mean()
                     .reindex(STATIONS))
                ls = "--" if m in CONTROL_METHODS else "-"
                ax.plot(STATIONS, r * 100, ls, marker="o", ms=4, lw=1.6,
                        color=mcolors.get(m), label=METHOD_LABEL[m],
                        zorder=3)
            # shade unseen-station spans & mark home station
            for u in unseen:
                ax.axvspan(u - 1.0, u + 1.0, color="#dddddd", alpha=0.45,
                           zorder=0)
            home = TRAIN_OFFSET[t]
            ax.axvline(home, color="#333333", ls=":", lw=1.2, zorder=2)
            ax.set_xticks(STATIONS)
            ax.set_xticklabels([f"{s}" for s in STATIONS], fontsize=8)
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(ls=":", lw=0.5, color="#cccccc", zorder=1)
            if row == 0:
                ax.set_title(f"{t} {TASK_NAMES.get(t, '')}", fontsize=10.5)
            if row == 1:
                ax.set_xlabel("station offset (cm)", fontsize=9)
            if col == 0:
                ax.set_ylabel(
                    f"success rate (%)  [{LAYOUT_NAMES.get(lay, lay)}]",
                    fontsize=9)
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=len(methods),
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Nine-station generalization curves — shaded = unseen stations, "
                 "dotted = task's home/training station", fontsize=12)
    fig.savefig(OUT / "generalization_curves.png", dpi=200,
                bbox_inches="tight")
    fig.savefig(OUT / "generalization_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def gen_width(df, methods):
    """80% generalization width per task×layout×model (see ANALYSIS_SPEC.md)."""
    rows = []
    train_set = set(TRAIN_OFFSET.values())
    for t in TASKS:
        home = TRAIN_OFFSET[t]
        for lay in sorted(df["layout"].unique()):
            for m in methods:
                sub = df[(df["task"] == t) & (df["layout"] == lay)
                         & (df["method"] == m)]
                r = (sub.groupby("offset_cm")["success"].mean()
                     .reindex(STATIONS))
                r0 = float(r.get(home, np.nan))
                rec = {"task": t, "layout": lay, "method": m,
                       "home_rate": round(r0, 4), "threshold_80": None,
                       "width_neg_cm": None, "width_pos_cm": None,
                       "width_total_cm": None, "note": ""}
                if not np.isfinite(r0) or r0 <= 0:
                    rec["note"] = "zero baseline: width undefined"
                    rows.append(rec)
                    continue
                thr = 0.8 * r0
                rec["threshold_80"] = round(thr, 4)
                widths, notes = {}, []
                for side, sgn in [("neg", -1), ("pos", 1)]:
                    side_st = sorted(
                        [s for s in STATIONS if (s - home) * sgn > 0],
                        key=lambda s: abs(s - home))
                    w, out_of_range = 0.0, True
                    prev_s, prev_r = home, r0
                    for s in side_st:
                        rs = float(r.get(s, np.nan))
                        if not np.isfinite(rs):
                            continue
                        if rs >= thr:
                            w = abs(s - home)
                            prev_s, prev_r = s, rs
                        else:
                            if prev_r > rs:  # linear interp to crossing
                                w = (abs(prev_s - home)
                                     + (prev_r - thr) / (prev_r - rs)
                                     * (abs(s - home) - abs(prev_s - home)))
                            out_of_range = False
                            break
                    if out_of_range and side_st:
                        notes.append(f"{side} side >= "
                                     f"{max(abs(s - home) for s in side_st)}"
                                     f" cm (out of observed range)")
                    widths[side] = round(w, 2)
                rec.update({"width_neg_cm": widths["neg"],
                            "width_pos_cm": widths["pos"],
                            "width_total_cm": round(widths["neg"]
                                                    + widths["pos"], 2),
                            "note": "; ".join(notes)})
                rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gen_width_80.csv", index=False)
    return out


def transfer_and_mcnemar(df, layouts):
    """Paired success/failure transfer: merged_goal_base vs the corresponding
    independent expert. 'Merged-only success' is strictly the paired
    difference (merged=1 & expert=0 on the same item)."""
    rows, mrows = [], []
    items = ["task", "layout", "offset_cm", "reset_seed"]
    exp = df[df["method"] == "independent"].set_index(items)["success"]
    mer = df[df["method"] == "merged_goal_base"].set_index(items)["success"]
    common = exp.index.intersection(mer.index)
    paired = pd.DataFrame({"expert": exp.loc[common],
                           "merged": mer.loc[common]}).reset_index()
    train_set = set(TRAIN_OFFSET.values())

    def cell_counts(sub):
        b = int(((sub["expert"] == 1) & (sub["merged"] == 0)).sum())
        c = int(((sub["expert"] == 0) & (sub["merged"] == 1)).sum())
        both = int(((sub["expert"] == 1) & (sub["merged"] == 1)).sum())
        neither = int(((sub["expert"] == 0) & (sub["merged"] == 0)).sum())
        return both, b, c, neither

    for t in TASKS:
        for lay in layouts:
            sub_tl = paired[(paired["task"] == t) & (paired["layout"] == lay)]
            for s in STATIONS:
                sub = sub_tl[sub_tl["offset_cm"] == s]
                both, b, c, neither = cell_counts(sub)
                rows.append({
                    "task": t, "layout": lay, "offset_cm": s,
                    "station_type": "home" if s == TRAIN_OFFSET[t]
                    else ("training" if s in train_set else "unseen"),
                    "n": len(sub), "both_success": both,
                    "expert_only": b, "merged_only": c, "both_fail": neither,
                    "expert_rate": round((both + b) / len(sub), 4),
                    "merged_rate": round((both + c) / len(sub), 4),
                })
            # per task x layout McNemar (all 9 stations)
            both, b, c, neither = cell_counts(sub_tl)
            mrows.append({"scope": "task x layout", "task": t, "layout": lay,
                          "b_expert_only": b, "c_merged_only": c,
                          "n_paired": len(sub_tl),
                          "exact_p": round(mcnemar_exact_p(b, c), 6)})
            # unseen-only McNemar
            sub_u = sub_tl[sub_tl["offset_cm"].isin(
                [x for x in STATIONS if x not in train_set])]
            both, b, c, neither = cell_counts(sub_u)
            mrows.append({"scope": "task x layout (unseen only)",
                          "task": t, "layout": lay,
                          "b_expert_only": b, "c_merged_only": c,
                          "n_paired": len(sub_u),
                          "exact_p": round(mcnemar_exact_p(b, c), 6)})
    unseen = paired[~paired["offset_cm"].isin(train_set)]
    for scope, subset in (("global", paired), ("global (unseen only)", unseen)):
        _, b, c, _ = cell_counts(subset)
        mrows.append({"scope": scope, "task": "ALL", "layout": "ALL",
                      "b_expert_only": b, "c_merged_only": c, "n_paired": len(subset),
                      "exact_p": round(mcnemar_exact_p(b, c), 6)})
    t_out = pd.DataFrame(rows)
    t_out.to_csv(OUT / "transfer_expert_merged.csv", index=False)
    m_out = pd.DataFrame(mrows)
    m_out.to_csv(OUT / "mcnemar_exact.csv", index=False)
    return t_out, m_out


def logit_analysis(df, layouts, methods):
    """success ~ offset * layout * model (per task and pooled).
    Cluster-robust SEs clustered on (task, reset_seed) to acknowledge that
    the same frozen seeds repeat across stations and models (see SPEC)."""
    rows = []
    main = [m for m in methods if m in CORE_METHODS]
    df = df[df["method"].isin(main)]
    ref = "independent"
    others = [m for m in main if m != ref]

    def design(sub, levels, task_dummies):
        lay_b = (sub["layout"] == layouts[1]).astype(float)
        off = sub["offset_cm"].astype(float).values
        cols, names = [np.ones(len(sub))], ["Intercept"]
        cols.append(off); names.append("offset_cm")
        cols.append(lay_b.values); names.append("layoutB")
        for t in task_dummies:
            cols.append((sub["task"] == t).astype(float).values)
            names.append(f"task:{t}")
        for m in levels:
            cols.append((sub["method"] == m).astype(float).values)
            names.append(f"model:{m}")
        cols.append(off * lay_b.values); names.append("offset:layoutB")
        for m in levels:
            d = (sub["method"] == m).astype(float).values
            cols.append(off * d); names.append(f"offset:model:{m}")
            cols.append(lay_b.values * d); names.append(f"layoutB:model:{m}")
            cols.append(off * lay_b.values * d)
            names.append(f"offset:layoutB:model:{m}")
        X = np.column_stack(cols)
        return X, names

    scopes = [("per-task:" + t, df[df["task"] == t], []) for t in TASKS]
    scopes.append(("pooled", df, TASKS[1:]))
    for scope, sub, task_dummies in scopes:
        levels = [m for m in others if (sub["method"] == m).any()]
        if not levels:
            continue
        X, names = design(sub, levels, task_dummies)
        y = sub["success"].astype(float).values
        clusters = sub["task"].astype(str) + "|" + sub["reset_seed"].astype(str)
        beta, se, conv, sep = fit_logit(y, X, clusters)
        for nm, b_, s_ in zip(names, beta, se):
            z = b_ / s_ if s_ > 0 else np.nan
            rows.append({
                "scope": scope, "term": nm, "beta": round(b_, 4),
                "cluster_se": round(s_, 4) if np.isfinite(s_) else None,
                "z": round(z, 3) if np.isfinite(z) else None,
                "p_normal": round(normal_p(z), 6) if np.isfinite(z) else None,
                "converged": conv, "separation_flag": sep,
                "note": ("complete/quasi separation: coefficients unreliable, "
                         "report descriptively (see ANALYSIS_SPEC.md)"
                         if sep else "not converged: inference suppressed" if not conv else ""),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "logit_offset_layout_model.csv", index=False)
    return out


def failure_labels(df, methods):
    fail = df[df["success"] == 0].copy()
    fail["failure_label"] = fail["failure_label"].fillna("NONE")
    g = (fail.groupby(["method", "task", "layout", "failure_label"])
          .size().reset_index(name="count"))
    g.to_csv(OUT / "failure_label_counts.csv", index=False)
    return g


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT.parent / "正式统计")
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    data_root = find_data_root(args.data_root)
    probed = [str(PROJECT)] + [str(PROJECT / s) for s in CANDIDATE_SUBDIRS]
    if data_root is None:
        write_no_data(probed)
        return
    print(f"数据根目录: {data_root}")
    df, layouts, methods, report = load_all(data_root)
    (OUT / "validation_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    for line in report:
        print(line)

    rate_table(df).to_csv(OUT / "station_success_rates.csv", index=False)
    scope_table(df).to_csv(OUT / "success_counts_by_scope.csv", index=False)
    plot_curves(df, layouts, methods)
    print("已写出 generalization_curves.png/.pdf")
    gen_width(df, methods)
    print("已写出 gen_width_80.csv")
    transfer_and_mcnemar(df, layouts)
    print("已写出 transfer_expert_merged.csv / mcnemar_exact.csv")
    logit_analysis(df, layouts, methods)
    print("已写出 logit_offset_layout_model.csv")
    failure_labels(df, methods)
    print("已写出 failure_label_counts.csv")
    print(f"全部输出在 {OUT}")


if __name__ == "__main__":
    main()
