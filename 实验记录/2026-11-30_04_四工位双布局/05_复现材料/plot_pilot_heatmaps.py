#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""REQ-20261130-003 Four-station pilot figures.

只读取 shared/four-station-20261130-pilot/ 下的真实 CSV，逐格统计成功数/总数，
为两种测试各输出一张"左 moving_table、右 fixed_table"的 4x4 热力图（矢量 PDF + PNG），
并写出程序生成的每格汇总 CSV。

测试一：public checkpoint diagnostic（public-control.csv，MergeVLA Goal 任务族权重诊断，
        每格 2 回合 = state_index 0/1 两个固定初态）
测试二：scripted controller reachability（reachability-T1..T4.csv，读取真值的脚本控制器，
        每格 10 回合 = 10 个随机种子，初态分布与 public 不同）

纪律：不使用任何合成数据、不填补缺失格；缺失格或回合数不符直接报错退出。
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
DATA = EXPERIMENT / "03_实验数据"
OUT = EXPERIMENT / "02_图片与回放" / "数据图"

TASK_COLS = (1, 2, 3, 4)
TASK_SHORT = {1: "T1\nopen drawer", 2: "T2\npush plate",
              3: "T3\nbowl on plate", 4: "T4\nbottle on rack"}
TASK_NAME = {1: "open drawer", 2: "push plate",
             3: "bowl on plate", 4: "bottle on rack"}
LAYOUTS = ("moving_table", "fixed_table")
STATIONS = (1, 2, 3, 4)
BASE_Y = {}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate_public():
    """public-control.csv -> {(layout, station, task): [success, total]}"""
    rows = read_rows(DATA / "public-control.csv")
    agg = {}
    for r in rows:
        key = (r["layout"], int(r["station"]), int(r["task"]))
        BASE_Y[int(r["station"])] = r["base_y_cm"]
        agg.setdefault(key, [0, 0])
        agg[key][0] += int(r["success"])
        agg[key][1] += 1
    return agg


def aggregate_reachability():
    """reachability-T1..T4.csv 合并 -> {(layout, station, task): [success, total]}"""
    agg = {}
    for t in TASK_COLS:
        rows = read_rows(DATA / f"reachability-T{t}.csv")
        for r in rows:
            if int(r["task"]) != t:
                sys.exit(f"数据异常：reachability-T{t}.csv 中 task={r['task']}")
            key = (r["layout"], int(r["station"]), int(r["task"]))
            BASE_Y[int(r["station"])] = r["base_y_cm"]
            agg.setdefault(key, [0, 0])
            agg[key][0] += int(r["success"])
            agg[key][1] += 1
    return agg


def check_cells(agg, expected_total, label):
    """每个 (layout, station, task) 格必须存在且回合数等于 expected_total。"""
    for lay in LAYOUTS:
        for s in STATIONS:
            for t in TASK_COLS:
                if (lay, s, t) not in agg:
                    sys.exit(f"缺失数据格：{label} layout={lay}, station={s}, task={t}，"
                             "未填补，终止。")
                if agg[(lay, s, t)][1] != expected_total:
                    sys.exit(f"回合数异常：{label} layout={lay}, station={s}, task={t} "
                             f"total={agg[(lay, s, t)][1]} != {expected_total}")


def to_matrix(agg, layout):
    """-> rate[station行, task列]、格内标注文本（success/total）"""
    rate = np.zeros((4, 4))
    annot = [[""] * 4 for _ in range(4)]
    for i, s in enumerate(STATIONS):
        for j, t in enumerate(TASK_COLS):
            suc, tot = agg[(layout, s, t)]
            rate[i, j] = suc / tot
            annot[i][j] = f"{suc}/{tot}"
    return rate, annot


def plot_figure(agg, title, footnote, out_pdf, out_png):
    fig = plt.figure(figsize=(11, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.045], wspace=0.20,
                          left=0.09, right=0.90, top=0.83, bottom=0.20)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    im = None
    for ax, lay in zip(axes, LAYOUTS):
        rate, annot = to_matrix(agg, lay)
        im = ax.imshow(rate, cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal")
        for i in range(4):
            for j in range(4):
                v = rate[i, j]
                ax.text(j, i, annot[i][j], ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if v < 0.55 else "black")
        ax.set_xticks(range(4))
        ax.set_xticklabels([TASK_SHORT[t] for t in TASK_COLS], fontsize=9)
        ax.set_yticks(range(4))
        if ax is axes[0]:
            ax.set_yticklabels([f"{s}  ({BASE_Y[s]} cm)" for s in STATIONS], fontsize=9)
            ax.set_ylabel("Station and base offset")
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_title({"moving_table": "Arm and table move together",
                      "fixed_table": "Arm moves, table fixed"}[lay], fontsize=12)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
    fig.colorbar(im, cax=cax, label="Success rate", format=lambda v, _: f"{100*v:.0f}%")
    fig.suptitle(title, y=0.94, fontsize=15, fontweight="bold")
    fig.text(0.5, 0.05, footnote, ha="center", fontsize=9)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def write_summary(pub, reach):
    """程序生成的每格汇总 CSV（长表，含两种测试与两种布局）。"""
    rows = []
    for test, agg in (("public checkpoint diagnostic", pub),
                      ("scripted controller reachability", reach)):
        for lay in LAYOUTS:
            for s in STATIONS:
                for t in TASK_COLS:
                    suc, tot = agg[(lay, s, t)]
                    rows.append([test, lay, s, TASK_NAME[t], suc, tot,
                                 round(suc / tot, 4)])
    out_csv = DATA / "pilot-cell-summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["test", "layout", "station", "task",
                    "successes", "total_episodes", "success_rate"])
        w.writerows(rows)
    print(f"wrote {out_csv}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pub = aggregate_public()
    reach = aggregate_reachability()
    check_cells(pub, 2, "public")
    check_cells(reach, 10, "reachability")

    plot_figure(pub,
                "Public MergeVLA checkpoint diagnostic",
                "Two fixed LIBERO initial states per cell. The Goal task-family head was selected.",
                OUT / "public-checkpoint-diagnostic.pdf",
                OUT / "public-checkpoint-diagnostic.png")

    plot_figure(reach,
                "Scripted controller reachability",
                "Ten randomized initial states per cell. The controller used simulator object poses.",
                OUT / "scripted-controller-reachability.pdf",
                OUT / "scripted-controller-reachability.png")

    write_summary(pub, reach)
    print("figures + summary written to", OUT)


if __name__ == "__main__":
    main()
