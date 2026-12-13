#!/usr/bin/env python3
"""review20.py — MergeVLA 实验20配对复核 (REQ-20261213-005)

用法:
    python review20.py <data.csv>

输入: UTF-8 CSV, 必须包含列 method,task,seed,success (允许其他列)。
      期望 10 个方法 A,N,H,M,P,Q,PQ,C,W,R × 4 个任务 T1..T4 ×
      种子 200120..200169 各 50 个, 共 2000 行。

输出: JSON 到 stdout:
    {
      "counts": {method: [T1成功数, T2成功数, T3成功数, T4成功数], ...},
      "tests":  [{method, task, wins, losses, p, holm}, ...]  # 36 条
    }

逻辑: 对每个非对照方法 X ∈ {A,N,H,P,Q,PQ,C,W,R} 与对照 M 在每个任务上
配对比较; wins = 仅 X 成功的种子数, losses = 仅 M 成功的种子数;
p 为双侧精确 McNemar (2*P[X<=min(wins,losses)], X~Bin(wins+losses,1/2),
上限 1.0); holm 为 36 条 p 值一起做 Holm 校正后的值。

仅用 Python 标准库。任何结构问题 (缺方法/任务/种子、种子越界、
重复行、success 非 0/1) 都向 stderr 报告并以退出码 2 终止。
"""
import csv
import json
import math
import sys

METHODS = ["A", "N", "H", "M", "P", "Q", "PQ", "C", "W", "R"]
COMPARE = ["A", "N", "H", "P", "Q", "PQ", "C", "W", "R"]
CONTROL = "M"
TASKS = ["T1", "T2", "T3", "T4"]
SEEDS = list(range(200120, 200170))  # 200120..200169, 50 个


def die(msg):
    sys.stderr.write("error: %s\n" % msg)
    sys.exit(2)


def parse_success(raw, lineno):
    if raw is None:
        die("第%d行 success 列为空" % lineno)
    s = raw.strip()
    try:
        v = float(s)
    except ValueError:
        die("第%d行 success 无法解析为数值: %r" % (lineno, raw))
    if v == 1.0:
        return 1
    if v == 0.0:
        return 0
    die("第%d行 success 非 0/1: %r" % (lineno, raw))


def load(path):
    try:
        f = open(path, newline="", encoding="utf-8-sig")
    except OSError as e:
        die("无法打开文件 %s: %s" % (path, e))
    with f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing_cols = [c for c in ("method", "task", "seed", "success") if c not in fields]
        if missing_cols:
            die("缺少列: %s" % missing_cols)
        data = {}  # (method, task) -> {seed: success}
        methods_seen = set()
        tasks_seen = set()
        for lineno, row in enumerate(reader, start=2):
            if row is None:
                continue
            m = (row.get("method") or "").strip()
            t = (row.get("task") or "").strip()
            sd = (row.get("seed") or "").strip()
            if not m and not t and not sd and not (row.get("success") or "").strip():
                continue  # 跳过全空行
            if not m or not t or not sd:
                die("第%d行 method/task/seed 存在空字段" % lineno)
            try:
                seed = int(sd)
            except ValueError:
                die("第%d行 seed 非整数: %r" % (lineno, sd))
            methods_seen.add(m)
            tasks_seen.add(t)
            s = parse_success(row.get("success"), lineno)
            key = (m, t)
            bucket = data.setdefault(key, {})
            if seed in bucket:
                die("重复行: method=%s task=%s seed=%d" % (m, t, seed))
            bucket[seed] = s
    return data, methods_seen, tasks_seen


def validate(data, methods_seen, tasks_seen):
    extra_m = sorted(methods_seen - set(METHODS))
    miss_m = sorted(set(METHODS) - methods_seen)
    if extra_m or miss_m:
        die("方法集不符: 多余=%s 缺失=%s" % (extra_m, miss_m))
    extra_t = sorted(tasks_seen - set(TASKS))
    miss_t = sorted(set(TASKS) - tasks_seen)
    if extra_t or miss_t:
        die("任务集不符: 多余=%s 缺失=%s" % (extra_t, miss_t))
    want = set(SEEDS)
    for m in METHODS:
        for t in TASKS:
            d = data.get((m, t))
            if d is None:
                die("缺整组数据: method=%s task=%s" % (m, t))
            have = set(d)
            extra = sorted(have - want)
            if extra:
                die("method=%s task=%s 出现范围外种子%d个: %s"
                    % (m, t, len(extra), extra[:10]))
            miss = sorted(want - have)
            if miss:
                die("method=%s task=%s 缺种子%d个: %s"
                    % (m, t, len(miss), miss[:10]))


def mcnemar_exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * cdf)


def holm_adjust(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        v = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, v)
        adj[idx] = prev
    return adj


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("用法: python review20.py <data.csv>\n")
        return 2
    data, methods_seen, tasks_seen = load(argv[1])
    validate(data, methods_seen, tasks_seen)

    counts = {}
    for m in METHODS:
        counts[m] = [sum(data[(m, t)][s] for s in SEEDS) for t in TASKS]

    tests = []
    pvals = []
    for m in COMPARE:
        for t in TASKS:
            dm = data[(m, t)]
            dM = data[(CONTROL, t)]
            b = c = 0
            for s in SEEDS:
                x = dm[s]
                y = dM[s]
                if x == 1 and y == 0:
                    b += 1
                elif x == 0 and y == 1:
                    c += 1
            p = mcnemar_exact_two_sided(b, c)
            pvals.append(p)
            tests.append({"method": m, "task": t,
                          "wins": b, "losses": c, "p": p})
    holm = holm_adjust(pvals)
    for i, rec in enumerate(tests):
        rec["holm"] = holm[i]

    json.dump({"counts": counts, "tests": tests}, sys.stdout,
              ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
