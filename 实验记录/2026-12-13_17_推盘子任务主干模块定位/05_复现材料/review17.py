#!/usr/bin/env python3
"""review17.py - MergeVLA 实验17 全因子配对统计复核（仅标准库）。

用法: python review17.py <csv路径>
输入: UTF-8 CSV，列 bits,seed,success（允许其他列；bits 为 4 位 0/1 字符串，
      保留前导零；success 为 0 或 1）。要求种子 x 16 配置完整无重复。
输出: JSON 到 stdout，含各组成功数、8 个主比较（双侧精确 McNemar + Holm）、
      4 个平均主效应与 6 个二阶交互（百分点）。
"""

import csv
import json
import math
import sys
from collections import OrderedDict

MODULES = ("V", "P", "L", "Q")
ALL_CONFIGS = ["{:04b}".format(i) for i in range(16)]  # 0000..1111


def fail(msg):
    raise ValueError(msg)


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            fail("CSV 无表头")
        for col in ("bits", "seed", "success"):
            if col not in reader.fieldnames:
                fail("缺少必需列: %s" % col)
        for lineno, rec in enumerate(reader, start=2):
            bits = rec["bits"]
            if bits is None or not isinstance(bits, str):
                fail("第%d行: bits 缺失" % lineno)
            bits = bits.strip()
            if len(bits) != 4 or any(ch not in "01" for ch in bits):
                fail("第%d行: 非法 bits 值 %r" % (lineno, bits))
            seed_s = (rec["seed"] or "").strip()
            try:
                seed = int(seed_s)
            except ValueError:
                fail("第%d行: 非法 seed 值 %r" % (lineno, seed_s))
            succ_s = (rec["success"] or "").strip()
            if succ_s not in ("0", "1"):
                fail("第%d行: 非法 success 值 %r" % (lineno, rec["success"]))
            rows.append((bits, seed, int(succ_s)))
    return rows


def build_table(rows):
    seen = {}
    for bits, seed, succ in rows:
        key = (bits, seed)
        if key in seen:
            fail("重复记录: bits=%s seed=%s" % (bits, seed))
        seen[key] = succ
    seeds = sorted({seed for _, seed, _ in rows})
    if not seeds:
        fail("无任何数据行")
    missing = [
        "bits=%s seed=%s" % (b, s)
        for s in seeds
        for b in ALL_CONFIGS
        if (b, s) not in seen
    ]
    if missing:
        fail("缺项 %d 条，例如: %s" % (len(missing), ", ".join(missing[:5])))
    return seen, seeds


def mcnemar_exact_2sided(b, c):
    """精确双侧 McNemar: b 为仅 A 成功对数, c 为仅 B 成功对数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def winner(a_succ, b_succ, b_disc, c_disc):
    if a_succ > b_succ:
        return "A"
    if b_succ > a_succ:
        return "B"
    if b_disc > c_disc:
        return "A"
    if c_disc > b_disc:
        return "B"
    return "tie"


def mean(xs):
    return sum(xs) / len(xs)


def main():
    if len(sys.argv) != 2:
        print("用法: python review17.py <csv路径>", file=sys.stderr)
        return 2
    try:
        rows = load_rows(sys.argv[1])
        table, seeds = build_table(rows)
    except ValueError as e:
        print("错误: %s" % e, file=sys.stderr)
        return 1

    group_success = OrderedDict(
        (b, sum(table[(b, s)] for s in seeds)) for b in ALL_CONFIGS
    )
    rates = {b: group_success[b] / len(seeds) for b in ALL_CONFIGS}

    def config_with(bit, val):
        return "".join(val if m == bit else "0" for m in MODULES)

    comparisons = []
    for i, m in enumerate(MODULES):
        comparisons.append((m, "single_restore", config_with(m, "1"), "0000"))
        comparisons.append(
            (m, "full_minus_one", "1111", "".join("0" if j == i else "1" for j in range(4)))
        )

    results = []
    pvals = []
    for module, ctype, a_bits, b_bits in comparisons:
        b_disc = sum(
            1
            for s in seeds
            if table[(a_bits, s)] == 1 and table[(b_bits, s)] == 0
        )
        c_disc = sum(
            1
            for s in seeds
            if table[(a_bits, s)] == 0 and table[(b_bits, s)] == 1
        )
        p = mcnemar_exact_2sided(b_disc, c_disc)
        pvals.append(p)
        results.append(
            OrderedDict(
                [
                    ("module", module),
                    ("type", ctype),
                    ("A", a_bits),
                    ("B", b_bits),
                    ("A_success", group_success[a_bits]),
                    ("B_success", group_success[b_bits]),
                    ("discordant_A_only", b_disc),
                    ("discordant_B_only", c_disc),
                    ("winner", winner(group_success[a_bits], group_success[b_bits], b_disc, c_disc)),
                    ("p_mcnemar_exact_2sided", p),
                ]
            )
        )

    holm = holm_adjust(pvals)
    for res, ph in zip(results, holm):
        res["p_holm"] = ph

    main_effects = OrderedDict()
    for i, m in enumerate(MODULES):
        on = [succ for (b, _, succ) in rows if b[i] == "1"]
        off = [succ for (b, _, succ) in rows if b[i] == "0"]
        main_effects[m] = (mean(on) - mean(off)) * 100.0

    interactions = OrderedDict()
    for i in range(4):
        for j in range(i + 1, 4):
            def cell(vi, vj):
                return mean(
                    [
                        succ
                        for (b, _, succ) in rows
                        if b[i] == vi and b[j] == vj
                    ]
                )
            did = (cell("1", "1") - cell("1", "0")) - (cell("0", "1") - cell("0", "0"))
            interactions["%s×%s" % (MODULES[i], MODULES[j])] = did * 100.0

    out = OrderedDict(
        [
            ("n_rows", len(rows)),
            ("n_seeds", len(seeds)),
            ("n_configs", len(ALL_CONFIGS)),
            ("group_success", group_success),
            ("group_success_rate", rates),
            ("main_comparisons", results),
            ("main_effects_pp", main_effects),
            ("two_way_interactions_pp", interactions),
        ]
    )
    sys.stdout.reconfigure(encoding="utf-8")
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
