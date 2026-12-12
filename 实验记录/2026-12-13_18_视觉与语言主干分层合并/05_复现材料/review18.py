#!/usr/bin/env python3
"""review18.py - MergeVLA 实验18 四任务配对统计复核（仅标准库）。

用法: python review18.py <csv路径>
输入: UTF-8 CSV（兼容 BOM），必需列 method,task,seed,success（允许其他列，
      列名大小写不敏感）。method ∈ {A, B, V0L0..V3L3}，task ∈ {T1..T4}，
      seed ∈ 180120..180127，success ∈ {0,1}。
      要求 18 方法 × 4 任务 × 8 种子共 576 行完整无重复。
输出: JSON 字典到 stdout，以 18 个 method 为键，每项含:
      counts        4 个任务成功数列表 [T1, T2, T3, T4]（各 0..8）
      total         总成功数（0..32）
      worst_loss_pp 对 A 最大任务下降百分点 max_t (rate_A(t) - rate_m(t)) * 100
                    （正数=落后于 A，负数=全部任务均不低于 A）
      wins          对 A 逐回合胜场数（method=1 且 A=0，0..32）
      losses        对 A 逐回合负场数（method=0 且 A=1，0..32）
      p             对 A 的整布局翻转符号双侧精确检验 p 值
                    （按 seed 聚合四任务差 S_s，枚举 2^8=256 种 ±1 翻转，
                     统计 |Σ ε_s S_s| >= |Σ S_s| 的比例）
"""

import csv
import itertools
import json
import sys
from collections import OrderedDict

TASKS = ("T1", "T2", "T3", "T4")
SEEDS = tuple(range(180120, 180128))
SEED_SET = frozenset(SEEDS)
METHODS = ("A", "B") + tuple("V%dL%d" % (v, l) for v in range(4) for l in range(4))
REQUIRED_COLS = ("method", "task", "seed", "success")
SIGN_VECTORS = tuple(itertools.product((-1, 1), repeat=len(SEEDS)))


def fail(msg):
    raise ValueError(msg)


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            fail("CSV 无表头")
        col_map = {}
        for name in reader.fieldnames:
            if name is not None:
                col_map.setdefault(name.strip().lower(), name)
        for col in REQUIRED_COLS:
            if col not in col_map:
                fail("缺少必需列: %s" % col)
        for lineno, rec in enumerate(reader, start=2):
            if None in rec:
                fail("第%d行: 字段数多于表头" % lineno)
            method = (rec[col_map["method"]] or "").strip().upper()
            if method not in METHODS:
                fail("第%d行: 非法 method 值 %r" % (lineno, rec[col_map["method"]]))
            task = (rec[col_map["task"]] or "").strip().upper()
            if task not in TASKS:
                fail("第%d行: 非法 task 值 %r" % (lineno, rec[col_map["task"]]))
            seed_s = (rec[col_map["seed"]] or "").strip()
            try:
                seed = int(seed_s)
            except ValueError:
                fail("第%d行: 非法 seed 值 %r" % (lineno, seed_s))
            if seed not in SEED_SET:
                fail("第%d行: seed %d 不在 180120..180127 范围内" % (lineno, seed))
            succ_s = (rec[col_map["success"]] or "").strip()
            if succ_s not in ("0", "1"):
                fail("第%d行: 非法 success 值 %r" % (lineno, rec[col_map["success"]]))
            rows.append((method, task, seed, int(succ_s)))
    return rows


def build_table(rows):
    seen = {}
    for method, task, seed, succ in rows:
        key = (method, task, seed)
        if key in seen:
            fail("重复记录: method=%s task=%s seed=%s" % key)
        seen[key] = succ
    missing = [
        "method=%s task=%s seed=%s" % (m, t, s)
        for m in METHODS
        for t in TASKS
        for s in SEEDS
        if (m, t, s) not in seen
    ]
    if missing:
        fail("缺失 %d 条（期望共 576 行），例如: %s" % (len(missing), ", ".join(missing[:5])))
    return seen


def signflip_exact_p(block_sums):
    obs = sum(block_sums)
    ge = sum(
        1
        for signs in SIGN_VECTORS
        if abs(sum(sg * val for sg, val in zip(signs, block_sums))) >= abs(obs)
    )
    return ge / len(SIGN_VECTORS)


def analyze(table):
    counts = {
        m: [sum(table[(m, t, s)] for s in SEEDS) for t in TASKS]
        for m in METHODS
    }
    ref_counts = counts["A"]
    out = OrderedDict()
    for m in METHODS:
        c = counts[m]
        worst_loss_pp = max(
            (ref_counts[i] - c[i]) / len(SEEDS) * 100.0 for i in range(len(TASKS))
        )
        wins = 0
        losses = 0
        block_sums = []
        for s in SEEDS:
            s_sum = 0
            for t in TASKS:
                v_m = table[(m, t, s)]
                v_a = table[("A", t, s)]
                s_sum += v_m - v_a
                if v_m == 1 and v_a == 0:
                    wins += 1
                elif v_m == 0 and v_a == 1:
                    losses += 1
            block_sums.append(s_sum)
        out[m] = OrderedDict(
            [
                ("counts", c),
                ("total", sum(c)),
                ("worst_loss_pp", worst_loss_pp),
                ("wins", wins),
                ("losses", losses),
                ("p", signflip_exact_p(block_sums)),
            ]
        )
    return out


def main():
    if len(sys.argv) != 2:
        print("用法: python review18.py <csv路径>", file=sys.stderr)
        return 2
    try:
        rows = load_rows(sys.argv[1])
        table = build_table(rows)
    except (ValueError, OSError) as e:
        print("错误: %s" % e, file=sys.stderr)
        return 1

    out = analyze(table)
    sys.stdout.reconfigure(encoding="utf-8")
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
