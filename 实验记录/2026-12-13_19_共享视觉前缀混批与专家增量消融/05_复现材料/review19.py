#!/usr/bin/env python3
"""review19.py - MergeVLA 实验19 四任务配对统计复核（仅标准库）。

用法: python review19.py <csv路径>
输入: UTF-8 CSV（兼容 BOM），必需列 method,task,seed,success（允许其他列，
      列名去空格、大小写不敏感）。method ∈ {A,S,M,B,D1,D2,D3,D4}，
      task ∈ {T1..T4}，seed ∈ 190120..190169，success ∈ {0,1}。
      要求 8 方法 × 4 任务 × 50 种子共 1600 行完整无重复。
输出: JSON 到 stdout，顶层含:
      counts  按 method（A,S,M,B,D1..D4）给 [T1, T2, T3, T4] 四项成功数列表（各 0..50）
      tests   28 行配对比较：按 M vs A、S、B、D1、D2、D3、D4 顺序，
              每对按 T1..T4 各一行，字段为 ref,task,wins,losses,p,holm。
              wins 为仅 M 成功（M=1 且 ref=0）的种子数（0..50），
              losses 为仅参照成功（M=0 且 ref=1）的种子数（0..50）；
              p 为双侧精确 McNemar，holm 为全部 28 项统一 Holm 校正 p 值。
"""

import csv
import json
import math
import sys

METHODS = ("A", "S", "M", "B", "D1", "D2", "D3", "D4")
TARGET = "M"
REFS = ("A", "S", "B", "D1", "D2", "D3", "D4")
TASKS = ("T1", "T2", "T3", "T4")
SEEDS = tuple(range(190120, 190170))
SEED_SET = frozenset(SEEDS)
REQUIRED_COLS = ("method", "task", "seed", "success")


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
        try:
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
                    fail("第%d行: seed %d 不在 190120..190169 范围内" % (lineno, seed))
                succ_s = (rec[col_map["success"]] or "").strip()
                if succ_s not in ("0", "1"):
                    fail("第%d行: 非法 success 值 %r" % (lineno, rec[col_map["success"]]))
                rows.append((method, task, seed, int(succ_s)))
        except csv.Error as e:
            fail("CSV 解析错误: %s" % e)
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
        fail("缺失 %d 条（期望共 1600 行），例如: %s" % (len(missing), ", ".join(missing[:5])))
    return seen


def mcnemar_exact_2sided(wins, losses):
    """双侧精确 McNemar：wins 为仅 M 成功对数，losses 为仅参照成功对数。"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail_num = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2 * tail_num) / (1 << n))


def holm_adjust(pvals):
    """Holm–Bonferroni 逐步校正，返回与输入同序的校正 p 值列表。"""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def analyze(table):
    counts = {
        m: [sum(table[(m, t, s)] for s in SEEDS) for t in TASKS]
        for m in METHODS
    }
    tests = []
    pvals = []
    for ref in REFS:
        for t in TASKS:
            wins = sum(
                1
                for s in SEEDS
                if table[(TARGET, t, s)] == 1 and table[(ref, t, s)] == 0
            )
            losses = sum(
                1
                for s in SEEDS
                if table[(TARGET, t, s)] == 0 and table[(ref, t, s)] == 1
            )
            p = mcnemar_exact_2sided(wins, losses)
            pvals.append(p)
            tests.append(
                {
                    "ref": ref,
                    "task": t,
                    "wins": wins,
                    "losses": losses,
                    "p": p,
                    "holm": 0.0,
                }
            )
    for row, ph in zip(tests, holm_adjust(pvals)):
        row["holm"] = ph
    return {"counts": counts, "tests": tests}


def main():
    if len(sys.argv) != 2:
        print("用法: python review19.py <csv路径>", file=sys.stderr)
        return 2
    try:
        rows = load_rows(sys.argv[1])
        table = build_table(rows)
    except (ValueError, OSError) as e:
        print("错误: %s" % e, file=sys.stderr)
        return 1

    out = analyze(table)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
