# -*- coding: utf-8 -*-
"""REQ-20261203-001 MergeVLA 九工位实测复核 —— 独立复核脚本。

用法:  python reproduce_nine_station.py [data_root] [out_dir]
默认:  data_root = D:\\codex\\kimi-joint\\shared\\mergevla-nine-station-20261203
       out_dir  = 脚本所在目录（本交付文件夹）

功能:
1) 结构验证: 每方法 576 行; 每格 8 种子 64000-64007; 方法间按
   (task, layout, station, reset_seed) 配对, sim_state_sha256 /
   initial_pose_sha256 逐格一致; is_home / is_unseen 标记与工位表一致;
   success ∈ {0,1}; station ↔ base_y_cm 映射一致。
2) 成功数复核: 整体 / 自身工位 / 原四工位内其他工位 / 五个未见工位。
3) 每布局一张 4 臂工位(−9/−3/+3/+9 cm) × 4 任务成功率表(每方法),
   附同任务专家(independent)自工位成功率参考行。
4) 五个未见工位: independent(专家) 与 merged_goal_base(融合) 的配对成败
   转移; 专家独有 / 融合独有成功的样本键与计数; McNemar 精确检验
   (仅未见工位 + 全部工位两作用域; 补充 mean vs independent)。
   注意: 同一批 8 种子在 9 工位 × 多方法间重复使用, 逐样本不独立。
5) 图: 每布局 4×4 成功率热图(含参考行)、未见工位成功率对比、
   九工位泛化曲线。
输出: validation_report.txt / success_tables.md / unseen_unique_keys.csv /
     transfer_expert_merged.csv / mcnemar_exact.csv /
     fig_tables_<layout>.png ×2 / fig_unseen_stations.png /
     fig_generalization_curves.png
"""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORE_METHODS = ["independent", "mean", "merged_goal_base"]
BASELINE = "original_base"
ALL_METHODS = CORE_METHODS + [BASELINE]
TASKS = ["T1", "T2", "T3", "T4"]
TRAIN_OFFSET = {"T1": -9, "T2": -3, "T3": 3, "T4": 9}
ARM_OFFSETS = [-9, -3, 3, 9]                     # 原四工位
UNSEEN_OFFSETS = [-12, -6, 0, 6, 12]           # 全部未见工位
OFFSETS = [-12, -9, -6, -3, 0, 3, 6, 9, 12]    # station 1..9
LAYOUTS = ["fixed_table", "moving_table"]
SEEDS = list(range(64000, 64008))

DEFAULT_ROOT = r"D:\codex\kimi-joint\shared\mergevla-nine-station-20261203"


def load_all(root):
    frames = {}
    for m in ALL_METHODS:
        for t in TASKS:
            p = Path(root) / m / f"{t}.csv"
            if not p.exists():
                raise FileNotFoundError(f"缺少文件: {p}")
            df = pd.read_csv(p)
            df["method"] = m
            df["task"] = t
            frames[(m, t)] = df
    long = pd.concat(frames.values(), ignore_index=True)
    return long


def validate(long):
    rep = []
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        rep.append(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
        if not cond:
            ok = False

    # 1) 行数: 每方法 576 = 4任务×2布局×9工位×8种子
    for m in ALL_METHODS:
        n = len(long[long.method == m])
        check(f"{m} 行数=576", n == 576, f"实际 {n}")

    # 2) 每格恰 8 个种子, 集合恰为 64000-64007, 无重复
    g = long.groupby(["method", "task", "layout", "station"])
    seed_ok = True
    dup = 0
    for key, sub in g:
        if sorted(sub.reset_seed.tolist()) != SEEDS:
            seed_ok = False
            rep.append(f"    种子集合异常: {key}")
        dup += sub.duplicated(subset=["reset_seed"]).sum()
    check("每格恰 8 冻结种子 64000-64007", seed_ok)
    check("无 (method,task,layout,station,seed) 重复行", dup == 0, f"重复 {dup}")

    # 3) station ↔ base_y_cm 映射
    m = long[["station", "base_y_cm"]].drop_duplicates()
    expect = {i + 1: off for i, off in enumerate(OFFSETS)}
    got = dict(zip(m.station, m.base_y_cm))
    check("station↔base_y_cm 与 9 工位网格一致", got == expect, f"got={got}")

    # 4) is_home / is_unseen 标记
    long["home_expect"] = long.task.map(TRAIN_OFFSET)
    ih = ((long.base_y_cm == long.home_expect) == (long.is_home == 1)).all()
    iu = ((long.base_y_cm.isin(ARM_OFFSETS) == (long.is_unseen == 0))).all()
    check("is_home 与本任务训练工位一致", ih)
    check("is_unseen 与原四工位集合一致", iu)

    # 5) success ∈ {0,1}, 无缺失
    s = long.success
    check("success∈{0,1} 且无缺失", set(s.dropna().unique()) <= {0, 1} and s.notna().all(),
          f"取值={sorted(s.dropna().unique())}")

    # 6) 方法间按配对键哈希一致 (核心三组 + 对照四方法全部互比)
    key = ["task", "layout", "station", "reset_seed"]
    piv_s = long.pivot_table(index=key, columns="method", values="sim_state_sha256", aggfunc="first")
    piv_p = long.pivot_table(index=key, columns="method", values="initial_pose_sha256", aggfunc="first")
    check("配对键 (task,layout,station,reset_seed) 覆盖 4任务×2布局×9工位×8种子",
          len(piv_s) == 576, f"实际 {len(piv_s)}")
    mism = 0
    for c in ALL_METHODS:
        for ref in ALL_METHODS:
            if c >= ref:
                continue
            a = piv_s[c].fillna("<NA>") == piv_s[ref].fillna("<NA>")
            b = piv_p[c].fillna("<NA>") == piv_p[ref].fillna("<NA>")
            n_bad = int((~a).sum() + (~b).sum())
            mism += n_bad
            if n_bad:
                rep.append(f"    哈希不一致 {c} vs {ref}: {n_bad} 格")
    check("四方法间 sim_state_sha256 / initial_pose_sha256 逐格一致", mism == 0)

    # 7) 布局 / 任务集合
    check("布局恰为 fixed_table / moving_table", sorted(long.layout.unique()) == LAYOUTS)
    check("任务恰 T1-T4", sorted(long.task.unique()) == TASKS)

    return ok, "\n".join(rep)


def station_type(task, off):
    if off == TRAIN_OFFSET[task]:
        return "home"
    if off in ARM_OFFSETS:
        return "other_arm"
    return "unseen"


def mcnemar_exact(b, c):
    """双尾符号检验: b,c 为 discordant 计数。"""
    n = b + c
    if n == 0:
        return 1.0
    lo, hi = min(b, c), max(b, c)
    p_le = sum(math.comb(n, k) for k in range(0, lo + 1)) / 2 ** n
    p_ge = sum(math.comb(n, k) for k in range(hi, n + 1)) / 2 ** n
    return min(1.0, 2 * min(p_le, p_ge))


def paired_counts(df, m1, m2, scope):
    """返回 (both1, m1_only, m2_only, both0) 在给定 scope 子集上。"""
    sub = df[scope] if scope is not None else df
    a = sub[f"s_{m1}"]
    b = sub[f"s_{m2}"]
    return int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ROOT
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)

    long = load_all(root)
    ok, rep = validate(long)
    (out / "validation_report.txt").write_text(
        f"数据目录: {root}\n行数总计: {len(long)}\n\n{rep}\n\n总体: "
        + ("PASS — 全部验证通过, 以下数字可引用" if ok else "FAIL — 存在不一致, 数字须谨慎"),
        encoding="utf-8")
    print(rep)
    if not ok:
        print("验证失败, 仍输出描述性结果供核对, 但请在 RESULT.md 中声明。")

    df = long.copy()
    df["stype"] = [station_type(t, o) for t, o in zip(df.task, df.base_y_cm)]
    # 宽表: 每方法一列 success, 按配对键对齐
    key = ["task", "layout", "station", "base_y_cm", "reset_seed", "stype"]
    w = df.pivot_table(index=key, columns="method", values="success", aggfunc="first").reset_index()
    for m in ALL_METHODS:
        w[f"s_{m}"] = w[m].astype(bool)
    w["layout_off"] = w.base_y_cm  # 便于阅读

    # ---------- 成功数: 整体 / home / other_arm / unseen ----------
    cat_rows = []
    for m in ALL_METHODS:
        for lay in LAYOUTS:
            sub = w[w.layout == lay]
            cat_rows.append({
                "method": m, "layout": lay, "scope": "overall",
                "n": len(sub), "success": int(sub[m].sum()),
                "rate": round(100 * sub[m].mean(), 1)})
            for sc in ["home", "other_arm", "unseen"]:
                s2 = w[(w.layout == lay) & (w.stype == sc)]
                cat_rows.append({
                    "method": m, "layout": lay, "scope": sc,
                    "n": len(s2), "success": int(s2[m].sum()),
                    "rate": round(100 * s2[m].mean(), 1)})
    cat = pd.DataFrame(cat_rows)
    cat.to_csv(out / "success_counts_by_scope.csv", index=False)

    # ---------- 每布局 4 臂工位 × 4 任务 成功率表 ----------
    tables = {}
    for m in ALL_METHODS:
        for lay in LAYOUTS:
            tab = pd.DataFrame(index=[f"{o:+d} cm" for o in ARM_OFFSETS],
                               columns=TASKS, dtype=float)
            for t in TASKS:
                for o in ARM_OFFSETS:
                    cell = w[(w.layout == lay) & (w.task == t) & (w.base_y_cm == o)]
                    tab.loc[f"{o:+d} cm", t] = 100 * cell[m].mean()
            tables[(m, lay)] = tab.round(1)

    # 参考行: 同任务专家(independent)自工位成功率 (每任务固定)
    expert_home = {}
    for lay in LAYOUTS:
        row = {}
        for t in TASKS:
            cell = w[(w.layout == lay) & (w.task == t) & (w.stype == "home")]
            row[t] = round(100 * cell.independent.mean(), 1)
        expert_home[lay] = row

    with open(out / "success_tables.md", "w", encoding="utf-8") as f:
        f.write("# 九工位实测复核 — 成功率表\n\n")
        f.write("配对键 (task, layout, station, reset_seed), 每格 n=8。\n")
        f.write("参考行 = 同任务独立专家(independent)在自身工位的成功率。\n\n")
        for lay in LAYOUTS:
            f.write(f"## 布局 {lay}\n\n")
            for m in ALL_METHODS:
                tab = tables[(m, lay)].copy()
                tab.loc["同任务专家自工位参考"] = pd.Series(expert_home[lay])
                f.write(f"### {m}\n\n")
                f.write(tab.to_markdown())
                f.write("\n\n")
        f.write("## 成功数总览 (按范围)\n\n")
        f.write(cat.to_markdown(index=False))
        f.write("\n")

    # ---------- 未见工位: 专家独有 / 融合独有 ----------
    unm = w[w.stype == "unseen"].copy()
    rows, key_rows = [], []
    for lay in LAYOUTS:
        for t in TASKS:
            sub = unm[(unm.layout == lay) & (unm.task == t)]
            for pair, name in [(("independent", "merged_goal_base"), "expert_vs_merged"),
                               (("independent", "mean"), "expert_vs_mean")]:
                both, m1o, m2o, neither = paired_counts(sub, *pair, None)
                rows.append({"layout": lay, "task": t, "pair": name,
                             "both_success": both, "expert_only": m1o,
                             "fusion_only": m2o, "both_fail": neither})
    tr = pd.DataFrame(rows)
    tr.to_csv(out / "transfer_expert_merged.csv", index=False)

    for lay in LAYOUTS:
        for t in TASKS:
            sub = unm[(unm.layout == lay) & (unm.task == t)]
            for (m1, m2), tag in [(("independent", "merged_goal_base"), "merged"),
                                  (("independent", "mean"), "mean")]:
                only1 = sub[sub[f"s_{m1}"] & ~sub[f"s_{m2}"]]
                only2 = sub[sub[f"s_{m2}"] & ~sub[f"s_{m1}"]]
                for _, r in only1.iterrows():
                    key_rows.append({"layout": lay, "task": t, "fusion": tag,
                                     "kind": "expert_only", "station": int(r.station),
                                     "base_y_cm": int(r.base_y_cm),
                                     "reset_seed": int(r.reset_seed)})
                for _, r in only2.iterrows():
                    key_rows.append({"layout": lay, "task": t, "fusion": tag,
                                     "kind": "fusion_only", "station": int(r.station),
                                     "base_y_cm": int(r.base_y_cm),
                                     "reset_seed": int(r.reset_seed)})
    pd.DataFrame(key_rows).to_csv(out / "unseen_unique_keys.csv", index=False)

    # ---------- McNemar ----------
    mc = []
    scopes = [("unseen", unm), ("all9", w)]
    for m2 in ["merged_goal_base", "mean"]:
        for sname, sdf in scopes:
            for lay in LAYOUTS:
                for t in TASKS:
                    sub = sdf[(sdf.layout == lay) & (sdf.task == t)]
                    _, b, c, _ = paired_counts(sub, "independent", m2, None)
                    mc.append({"fusion": m2, "scope": sname, "layout": lay, "task": t,
                               "expert_only": b, "fusion_only": c,
                               "mcnemar_p_exact": round(mcnemar_exact(b, c), 4)})
            _, b, c, _ = paired_counts(sdf, "independent", m2, None)
            mc.append({"fusion": m2, "scope": sname, "layout": "ALL", "task": "ALL",
                       "expert_only": b, "fusion_only": c,
                       "mcnemar_p_exact": round(mcnemar_exact(b, c), 4)})
    pd.DataFrame(mc).to_csv(out / "mcnemar_exact.csv", index=False)

    # ---------- 图 1: 每布局 4×4 热图 ----------
    for lay in LAYOUTS:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), layout="constrained")
        vmin, vmax = 0, 100
        for ax, m in zip(axes, ALL_METHODS):
            tab = tables[(m, lay)].copy()
            ref = pd.Series(expert_home[lay])
            show = pd.concat([tab, ref.to_frame("ref").T])
            show.index = list(tab.index) + ["expert own station"]
            im = ax.imshow(show.values, vmin=vmin, vmax=vmax, cmap="RdYlGn")
            ax.set_xticks(range(4), TASKS)
            ax.set_yticks(range(5), show.index, fontsize=8)
            for i in range(4):
                for j in range(5):
                    v = show.values[j, i]
                    ax.text(i, j, f"{round(v * 8 / 100)}/8", ha="center", va="center", fontsize=9, color="white" if v <= 12.5 or v >= 87.5 else "black")
            ax.set_title(m, fontsize=11)
        fig.suptitle(f"Successful trials, {lay} (bottom row = "
                     f"same-task independent expert at its own station)", fontsize=12)
        fig.colorbar(im, ax=axes, shrink=0.85, label="success %")
        fig.savefig(out / f"fig_tables_{lay}.png", dpi=150)
        plt.close(fig)

    # ---------- 图 2: 未见工位对比 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"independent": "#1f77b4", "mean": "#ff7f0e",
              "merged_goal_base": "#2ca02c", "original_base": "#7f7f7f"}
    for c, lay in enumerate(LAYOUTS):
        ax = axes[c]
        for m in ALL_METHODS:
            ys = []
            for o in UNSEEN_OFFSETS:
                cell = unm[(unm.layout == lay) & (unm.base_y_cm == o)]
                ys.append(100 * cell[m].mean())
            ax.plot(UNSEEN_OFFSETS, ys, "o-", ms=4, lw=1.5,
                    color=colors[m], label=m)
        ax.set_title(f"{lay} — unseen stations, all tasks pooled "
                     f"(n=32/point)", fontsize=10)
        ax.set_xlabel("station offset (cm)")
        ax.set_ylabel("success %")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
        if c == 0:
            ax.legend(fontsize=8)
    fig.suptitle("Unseen-station success rates by method (per grid n=8)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig_unseen_stations.png", dpi=150)
    plt.close(fig)

    # ---------- 图 3: 九工位泛化曲线 ----------
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
    for r, lay in enumerate(LAYOUTS):
        for c, t in enumerate(TASKS):
            ax = axes[r][c]
            ax.axvspan(-13.5, -10.5, color="grey", alpha=0.15)
            ax.axvspan(-7.5, -4.5, color="grey", alpha=0.15)
            ax.axvspan(-1.5, 1.5, color="grey", alpha=0.15)
            ax.axvspan(4.5, 7.5, color="grey", alpha=0.15)
            ax.axvspan(10.5, 13.5, color="grey", alpha=0.15)
            ax.axvline(TRAIN_OFFSET[t], ls="--", color="k", lw=0.8)
            for m in ALL_METHODS:
                ys = []
                for o in OFFSETS:
                    cell = w[(w.layout == lay) & (w.task == t) & (w.base_y_cm == o)]
                    ys.append(100 * cell[m].mean())
                ax.plot(OFFSETS, ys, "o", ms=3, lw=1.2, color=colors[m],
                        label=m, ls="--" if m == BASELINE else "-")
            ax.set_title(f"{lay} / {t}", fontsize=10)
            ax.grid(alpha=0.3)
            if r == 1:
                ax.set_xlabel("offset (cm)")
            if c == 0:
                ax.set_ylabel("success %")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Nine-station generalization (grey = unseen, dashed line = task home station)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig_generalization_curves.png", dpi=150)
    plt.close(fig)

    # ---------- 控制台汇总 ----------
    print("\n== 成功数总览 ==")
    print(cat[cat.scope == "overall"].to_string(index=False))
    for sc in ["home", "other_arm", "unseen"]:
        print(f"\n-- {sc} --")
        print(cat[cat.scope == sc].groupby("method")[["n", "success"]].sum().to_string())
    print("\n== 未见工位转移 (expert vs merged_goal_base) ==")
    print(tr[tr.pair == "expert_vs_merged"].to_string(index=False))
    print("\n== McNemar (expert vs merged_goal_base) ==")
    print(pd.DataFrame(mc)[lambda d: d.fusion == "merged_goal_base"].to_string(index=False))
    keys = pd.DataFrame(key_rows)
    if len(keys):
        print("\n== 独有成功计数 ==")
        print(keys.groupby(["fusion", "kind"]).size().to_string())
    print(f"\n输出目录: {out}")


if __name__ == "__main__":
    main()
