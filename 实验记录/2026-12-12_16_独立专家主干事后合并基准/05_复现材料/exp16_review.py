#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""REQ-20261212-005 独立配对统计复核脚本：MergeVLA 实验16（独立专家主干事后合并基准）。

设计依据：shared/mergevla-exp16-20261212/实验设计.txt（2026-12-12）。
  - 方法 A–H：
      A 独立已折叠专家（任务私有参照）
      B Goal（共同起点基线）
      C 等权平均（合并后共享主干）
      D Task Arithmetic 求和系数 1（共享主干，探索性）
      E 逐张量 TIES 保留幅度最高 20%，并列保留（共享主干，探索性）
      F DARE 丢弃率 0.5 再平均（共享主干，探索性）
      G MergeVLA TALL 任务掩码恢复 0.6、AQ 均值（任务私有对照）
      H 原始未折叠私有 LoRA + 私有 AQ（任务私有对照）
    仅 C–F 为合并后完全相同的共享主干；A、G、H 含任务私有部件。
  - 任务-视角固定绑定：T1@V1、T2@V2、T3@V3、T4@V4。
  - 每任务 20 个初态种子 160120–160139；每方法 80 回合，8 方法共 640 回合。
  - 按 (task, seed) 跨方法配对；同一初态在 4 个任务间复用同一 seed，可能跨任务相关。
  - 报告逐任务成功数、每组相对 A 的最大任务跌幅。
  - 比较层级：首要 C vs B；参照 A vs B；探索性 D/E/F vs B；G、H 另列任务私有对照。
  - 正式配对推断：按 seed 整块（同种子 4 个任务的差值向量）翻转符号的双侧检验，
    精确枚举全部 2^B 种符号组合（动态规划求和分布，与逐一枚举严格等价）；
    另列双侧精确 McNemar 供敏感性复核（将回合对视为独立，忽略跨任务同种子相关）。

输入：逐回合 CSV，必需列 method,task,view,seed,success（列名大小写不敏感，多余列忽略）。
  method ∈ {A..H}（兼容小写）；task ∈ {T1..T4}；view ∈ {V1..V4}；
  seed ∈ 160120..160139；success ∈ {0,1}。

用法：
  python exp16_review.py 数据.csv [--strict]
  python exp16_review.py --selftest     # 合成数据自测（SYNTHETIC，非实验结果）

退出码：0 正常；1 模式/取值/绑定/重复错误或 --strict 下完整性未通过；2 文件不存在或无数据行。
注意：实际数据尚在采集。本脚本不内置、不输出任何真实实验结果；
--selftest 仅使用内存合成数据验证代码路径，输出均有 SYNTHETIC 标记。
"""
import argparse
import contextlib
import csv
import io
import itertools
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

METHODS = ("A", "B", "C", "D", "E", "F", "G", "H")
METHOD_INFO = {
    "A": ("独立已折叠专家", "任务私有参照"),
    "B": ("Goal", "共同起点基线"),
    "C": ("等权平均", "共享主干·首要"),
    "D": ("Task Arithmetic(1)", "共享主干·探索"),
    "E": ("TIES top20%", "共享主干·探索"),
    "F": ("DARE 0.5 平均", "共享主干·探索"),
    "G": ("TALL 0.6(AQ均值)", "任务私有对照"),
    "H": ("未折叠私有LoRA+AQ", "任务私有对照"),
}
SHARED_BACKBONE = ("C", "D", "E", "F")
TASK_PRIVATE_CONTROLS = ("G", "H")
TASKS = ("T1", "T2", "T3", "T4")
TASK_VIEW = {"T1": "V1", "T2": "V2", "T3": "V3", "T4": "V4"}
EXPECTED_SEEDS = tuple(range(160120, 160140))
EXPECTED_PER_METHOD = len(TASKS) * len(EXPECTED_SEEDS)  # 80
EXPECTED_TOTAL = len(METHODS) * EXPECTED_PER_METHOD     # 640
REQUIRED_COLS = ("method", "task", "view", "seed", "success")
ALPHA = 0.05
Z_95 = 1.959964

COMPARISONS = (
    ("C", "B", "首要比较"),
    ("A", "B", "参照比较"),
    ("D", "B", "探索性·共享主干 vs Goal"),
    ("E", "B", "探索性·共享主干 vs Goal"),
    ("F", "B", "探索性·共享主干 vs Goal"),
    ("G", "B", "任务私有对照 vs Goal"),
    ("H", "B", "任务私有对照 vs Goal"),
    ("G", "C", "任务私有对照 vs 等权平均（探索性）"),
    ("H", "A", "未折叠 vs 已折叠专家（折叠差异，探索性）"),
)


def wilson_ci(k, n, z=Z_95):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, c - h, c + h)


def exact_mcnemar_p(pairs):
    """双侧精确 McNemar：pairs 为 (a, b) ∈ {0,1}^2，基于不一致对 b01 与 b10 的精确二项检验。"""
    b01 = sum(1 for a, b in pairs if a == 0 and b == 1)
    b10 = sum(1 for a, b in pairs if a == 1 and b == 0)
    m = b01 + b10
    if m == 0:
        return 1.0
    k = min(b01, b10)
    p_one = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return min(1.0, 2 * p_one)


def exact_block_signflip_p(block_sums):
    """按种子整块翻转符号的双侧精确配对检验。

    block_sums: 各 seed 块内 Σ_t (y_m - y_ref)（同一块内所有任务共享一个 ±1 符号）。
    枚举全部 2^B 个符号向量 ε ∈ {-1,+1}^B，统计 |Σ ε_s S_s| >= |Σ S_s| 的比例。
    用动态规划计算可达和计数，与逐一枚举 2^B 种翻转严格等价且无 Monte Carlo 误差。
    返回 (p_two_sided, obs_sum, ge_count, total_count)。
    """
    obs = sum(block_sums)
    dist = {0: 1}
    for s in block_sums:
        nxt = defaultdict(int)
        for k, v in dist.items():
            nxt[k + s] += v
            nxt[k - s] += v
        dist = dict(nxt)
    total = 1 << len(block_sums)
    ge = sum(v for k, v in dist.items() if abs(k) >= abs(obs))
    return ge / total, obs, ge, total


def holm_adjust(pvals):
    """Holm–Bonferroni 校正；输入 {key: p}，返回 {key: p_adj}。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[key] = running
    return out


def _parse_int(raw, field, lineno, allowed=None):
    s = str(raw).strip()
    try:
        val = int(s)
    except ValueError:
        try:
            fval = float(s)
        except ValueError:
            raise ValueError(f"第 {lineno} 行 {field} 非数值: {raw!r}")
        if not fval.is_integer():
            raise ValueError(f"第 {lineno} 行 {field} 非整数: {raw!r}")
        val = int(fval)
    if allowed is not None and val not in allowed:
        raise ValueError(f"第 {lineno} 行 {field} 取值非法: {val}（允许 {sorted(allowed)}）")
    return val


def load_rows(path):
    rows = []
    errors = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        raw_fields = reader.fieldnames or []
        cols = {}
        for c in raw_fields:
            if c is not None:
                cols.setdefault(c.strip().lower(), c)
        missing = [c for c in REQUIRED_COLS if c not in cols]
        if missing:
            print(f"列缺失：需要 {list(REQUIRED_COLS)}，实际表头 {raw_fields}", file=sys.stderr)
            sys.exit(1)
        ignored = [c for k, c in cols.items() if k not in REQUIRED_COLS]
        extra_unnamed = [c for c in raw_fields if c is None]
        for lineno, row in enumerate(reader, start=2):
            if None in row:
                errors.append(f"第 {lineno} 行字段数多于表头")
                continue
            if all(str(row[cols[k]] or "").strip() == "" for k in REQUIRED_COLS):
                continue
            try:
                method = str(row[cols["method"]]).strip().upper()
                task = str(row[cols["task"]]).strip().upper()
                view = str(row[cols["view"]]).strip().upper()
                if method not in METHODS:
                    raise ValueError(f"第 {lineno} 行 method 非法: {method!r}（允许 A–H）")
                if task not in TASKS:
                    raise ValueError(f"第 {lineno} 行 task 非法: {task!r}（允许 T1–T4）")
                if view not in tuple(TASK_VIEW.values()):
                    raise ValueError(f"第 {lineno} 行 view 非法: {view!r}（允许 V1–V4）")
                seed = _parse_int(row[cols["seed"]], "seed", lineno, set(EXPECTED_SEEDS))
                success = _parse_int(row[cols["success"]], "success", lineno, {0, 1})
                rows.append({"method": method, "task": task, "view": view,
                             "seed": seed, "success": success})
            except ValueError as e:
                errors.append(str(e))
    return rows, ignored, extra_unnamed, errors


def validate_structure(rows):
    """返回 (hard_errors, warnings, complete)。硬错误包括重复键与任务-视角绑定违例。"""
    hard, warns = [], []
    seen = defaultdict(int)
    for r in rows:
        seen[(r["method"], r["task"], r["view"], r["seed"])] += 1
    dups = [k for k, c in seen.items() if c > 1]
    if dups:
        hard.append(f"重复 (method,task,view,seed) 键 {len(dups)} 个，如 {dups[:3]}")

    bad_bind = sorted({(r["task"], r["view"]) for r in rows if TASK_VIEW[r["task"]] != r["view"]})
    if bad_bind:
        hard.append(f"违反任务-视角绑定（实验16仅评 T1@V1..T4@V4）: {bad_bind}")

    present_m = {r["method"] for r in rows}
    missing_m = sorted(set(METHODS) - present_m)
    if missing_m:
        warns.append(f"缺少方法: {missing_m}")

    by_mt = defaultdict(set)
    by_ts = defaultdict(set)
    for r in rows:
        by_mt[(r["method"], r["task"])].add(r["seed"])
        by_ts[(r["task"], r["seed"])].add(r["method"])

    missing_cells, partial_cells = [], []
    for m in METHODS:
        for t in TASKS:
            got = by_mt.get((m, t), set())
            if not got:
                missing_cells.append(f"{m}@{t}")
            elif got != set(EXPECTED_SEEDS):
                miss = sorted(set(EXPECTED_SEEDS) - got)
                extra = sorted(got - set(EXPECTED_SEEDS))
                partial_cells.append((f"{m}@{t}", len(got), miss, extra))

    incomplete_blocks = []
    for t in TASKS:
        for s in EXPECTED_SEEDS:
            got_m = by_ts.get((t, s), set())
            if len(got_m) != len(METHODS):
                incomplete_blocks.append((t, s, sorted(set(METHODS) - got_m)))

    seed_mismatch = []
    for t in TASKS:
        ref_seeds = by_mt.get(("A", t), set())
        for m in METHODS:
            if m != "A" and by_mt.get((m, t), set()) != ref_seeds:
                seed_mismatch.append(f"{m}@{t}({len(by_mt.get((m, t), set()))} vs A:{len(ref_seeds)})")

    complete = (
        len(rows) == EXPECTED_TOTAL
        and not dups
        and not bad_bind
        and not missing_m
        and not missing_cells
        and not partial_cells
        and not incomplete_blocks
    )

    print("\n== 1. 完整性校验 ==")
    print(f"总行数: {len(rows)} / 期望 {EXPECTED_TOTAL}（8 方法 × 4 任务 × 20 种子）")
    if hard:
        for h in hard:
            print(f"[FAIL] {h}")
        print("存在结构性数据错误，已中止统计计算；请修正 CSV 后重跑。")
        return hard, warns, False

    for m in METHODS:
        cnt = sum(1 for r in rows if r["method"] == m)
        tag = "OK" if cnt == EXPECTED_PER_METHOD else "不完整"
        print(f"  方法 {m} ({METHOD_INFO[m][0]}): {cnt}/{EXPECTED_PER_METHOD} 回合 [{tag}]")

    if not missing_cells and not partial_cells:
        print("[PASS] 每个 (method, task) 格均恰为 20 回合，种子集合恰为 160120–160139。")
    else:
        if missing_cells:
            warns.append(f"整格缺失 {len(missing_cells)} 个: {missing_cells}")
        for name, n, miss, extra in partial_cells:
            warns.append(f"{name} 有 {n}/20 种子"
                         + (f"，缺 {miss}" if miss else "")
                         + (f"，越界 {extra}" if extra else ""))

    if not incomplete_blocks:
        print("[PASS] 全部 80 个 (task, seed) 初态块均齐备 A–H 共 8 臂，可整块配对。")
    else:
        warns.append(f"(task, seed) 块未凑齐 8 臂: {len(incomplete_blocks)}/80 块不完整，"
                     f"如 {incomplete_blocks[:3]}")

    if seed_mismatch:
        warns.append("跨方法种子集合不一致（配对统计将仅取两臂共同种子）: " + ", ".join(seed_mismatch))
    elif not missing_m:
        print("[PASS] 各任务内 A–H 种子集合一致，满足同初态配对。")

    for w in warns:
        print(f"[WARN] {w}")
    if complete:
        print("[PASS] 640 回合冻结网格完整性校验全部通过。")
    else:
        print("[WARN] 数据尚未达到 640 回合完整网格；以下统计仅基于已采集且两臂共同种子的配对子集，"
              "不可作为最终冻结结论（加 --strict 可在不完整时返回非零退出码）。")
    return hard, warns, complete


def cell_counts(rows):
    cells = defaultdict(lambda: [0, 0])
    for r in rows:
        c = cells[(r["method"], r["task"])]
        c[0] += r["success"]
        c[1] += 1
    return cells


def disp_width(s):
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in s)


def ljust_disp(s, width):
    return s + " " * max(0, width - disp_width(s))


def rjust_disp(s, width):
    return " " * max(0, width - disp_width(s)) + s


def fmt_cell(k, n):
    if n == 0:
        return "    -    "
    return f"{k:>2d}/{n:<2d} {100*k/n:5.1f}%"


def print_success_table(rows):
    print("\n== 2. 成功率复核（每格 成功数/回合数 成功率；Wilson 95% CI 见总计） ==")
    cells = cell_counts(rows)
    print(ljust_disp("方法", 4) + " " + ljust_disp("说明", 23) + " "
          + " ".join(rjust_disp(f"{t}@{TASK_VIEW[t]}", 14) for t in TASKS)
          + " " + rjust_disp("总计", 14) + "  总计 Wilson 95% CI")
    for m in METHODS:
        parts = []
        tot_k = tot_n = 0
        for t in TASKS:
            k, n = cells.get((m, t), [0, 0])
            tot_k += k
            tot_n += n
            parts.append(rjust_disp(fmt_cell(k, n), 14))
        _, lo, hi = wilson_ci(tot_k, tot_n)
        ci = f"[{100*lo:5.1f}%, {100*hi:5.1f}%]" if tot_n else "-"
        print(ljust_disp(m, 4) + " " + ljust_disp(METHOD_INFO[m][0], 23) + " "
              + " ".join(parts) + " " + rjust_disp(fmt_cell(tot_k, tot_n), 14) + f"  {ci}")
    print("注：仅 C-F 为合并后完全相同的共享主干；A、G、H 含任务私有部件，B 为 Goal 基线。")


def seed_map(rows, method, task):
    return {r["seed"]: r["success"] for r in rows
            if r["method"] == method and r["task"] == task
            and r["view"] == TASK_VIEW[task]}


def paired_task(rows, m, ref, task):
    da, db = seed_map(rows, m, task), seed_map(rows, ref, task)
    return [(s, da[s], db[s]) for s in sorted(set(da) & set(db))]


def report_drops_vs_a(rows):
    print("\n== 3. 逐任务成功数与相对 A 的最大任务跌幅 ==")
    print("口径：按 (task, seed) 共同配对种子计算；任务跌幅 = A - 方法（正数=落后于 A，负数=超过 A）。")
    print(ljust_disp("方法", 4) + " " + " ".join(rjust_disp(f"{t}(A-m)", 16) for t in TASKS)
          + " " + rjust_disp("最大任务跌幅", 12) + " " + rjust_disp("最差任务", 8)
          + " " + rjust_disp("跌幅回合", 8))
    for m in METHODS:
        drops = {}
        counts = {}
        ns = {}
        for t in TASKS:
            pairs = paired_task(rows, m, "A", t)
            n = len(pairs)
            ns[t] = n
            if n == 0:
                drops[t] = None
                counts[t] = None
            else:
                km = sum(a for _, a, _ in pairs)
                ka = sum(b for _, _, b in pairs)
                counts[t] = ka - km
                drops[t] = 100.0 * (ka - km) / n
        valid = [t for t in TASKS if drops[t] is not None]
        if not valid:
            print(ljust_disp(m, 4) + " 无与 A 的共同配对种子")
            continue
        max_drop = max(drops[t] for t in valid)
        worst = [t for t in valid if abs(drops[t] - max_drop) < 1e-9]
        if m == "A":
            worst_s, cnt_s = "-", f"0/{ns[worst[0]]}"
        else:
            worst_s = "/".join(worst) + ("*" if len(valid) < 4 else "")
            cnt_s = f"{counts[worst[0]]:+d}/{ns[worst[0]]}"
            if len({counts[t] for t in worst}) > 1:
                cnt_s += "*"
        cells_s = []
        for t in TASKS:
            if drops[t] is None:
                cells_s.append(rjust_disp("NA", 16))
            else:
                mark = "*" if ns[t] != len(EXPECTED_SEEDS) else ""
                cells_s.append(rjust_disp(f"{drops[t]:+.1f}pp ({counts[t]:+d}/{ns[t]}){mark}", 16))
        print(ljust_disp(m, 4) + " " + " ".join(cells_s)
              + " " + rjust_disp(f"{max_drop:+.1f}pp", 12) + " " + rjust_disp(worst_s, 8)
              + " " + rjust_disp(cnt_s, 8))
    print("注：最大任务跌幅 = max_t [rate_A(t) - rate_m(t)]；若为负值，表示该方法在全部任务上均不低于 A，"
          "其绝对值为领先 A 的最小幅度。* 表示有任务缺少配对种子。")


def cluster_ci_rate(block_sums, n_pairs):
    b = len(block_sums)
    if b < 2 or n_pairs == 0:
        return (0.0, 0.0)
    d = sum(block_sums)
    mean_s = d / b
    var_d = sum((s - mean_s) ** 2 for s in block_sums) * b / (b - 1)
    se = math.sqrt(var_d) / n_pairs
    est = d / n_pairs
    return (est - Z_95 * se, est + Z_95 * se)


def compare_pair(rows, m, ref):
    by_task = {t: paired_task(rows, m, ref, t) for t in TASKS}
    all_pairs = [(t, s, a, b) for t in TASKS for (s, a, b) in by_task[t]]
    if not all_pairs:
        return None
    per_seed = defaultdict(int)
    for _, s, a, b in all_pairs:
        per_seed[s] += (a - b)
    block_sums = [per_seed[s] for s in sorted(per_seed)]
    full_seeds = {s for (s, _, _) in by_task[TASKS[0]]}
    for t in TASKS[1:]:
        full_seeds &= {s for (s, _, _) in by_task[t]}
    n_full_blocks = len(full_seeds)

    k_m = sum(a for _, _, a, _ in all_pairs)
    k_ref = sum(b for _, _, _, b in all_pairs)
    n = len(all_pairs)
    b10 = sum(1 for _, _, a, b in all_pairs if a == 1 and b == 0)
    b01 = sum(1 for _, _, a, b in all_pairs if a == 0 and b == 1)
    b11 = sum(1 for _, _, a, b in all_pairs if a == 1 and b == 1)
    b00 = sum(1 for _, _, a, b in all_pairs if a == 0 and b == 0)
    p_flip, obs, ge, total = exact_block_signflip_p(block_sums)
    p_mc = exact_mcnemar_p([(a, b) for _, _, a, b in all_pairs])
    lo, hi = cluster_ci_rate(block_sums, n)
    task_stats = {}
    for t in TASKS:
        prs = [(a, b) for _, a, b in by_task[t]]
        task_stats[t] = {
            "n": len(prs),
            "k_m": sum(a for a, _ in prs),
            "k_ref": sum(b for _, b in prs),
            "p_mc": exact_mcnemar_p(prs),
        }
    return {
        "m": m, "ref": ref, "n": n, "k_m": k_m, "k_ref": k_ref,
        "diff": k_m - k_ref, "b10": b10, "b01": b01, "b11": b11, "b00": b00,
        "p_flip": p_flip, "ge": ge, "total": total, "n_blocks": len(block_sums),
        "n_full_blocks": n_full_blocks, "p_mc": p_mc, "ci": (lo, hi),
        "tasks": task_stats,
    }


def report_comparisons(rows):
    print("\n== 4. 配对比较（差值方向：前者 - 后者；正数表示前者成功更多） ==")
    print(f"正式推断：按 seed 整块翻转符号的双侧精确检验（同种子 4 任务共享一个翻转符号，α={ALPHA}）；")
    print("敏感性复核：双侧精确 McNemar（将回合对视为独立，忽略跨任务同种子相关，仅供对照）。")
    results = {}
    for m, ref, role in COMPARISONS:
        res = compare_pair(rows, m, ref)
        if res is None:
            print(f"\n[{role}] {m} vs {ref}: 无共同配对种子，跳过。")
            continue
        results[(m, ref)] = res
        sig_flip = " *显著" if res["p_flip"] < ALPHA else ""
        sig_mc = " *显著" if res["p_mc"] < ALPHA else ""
        lo, hi = res["ci"]
        print(f"\n[{role}] {m} ({METHOD_INFO[m][0]}) vs {ref} ({METHOD_INFO[ref][0]})")
        print(f"  配对回合 N={res['n']}（期望 80）：{m} {res['k_m']}/{res['n']} vs {ref} {res['k_ref']}/{res['n']} | "
              f"净差 {res['diff']:+d} 回合（{100*res['diff']/res['n']:+.1f} pp，"
              f"种子聚类正态 95% CI [{100*lo:+.1f}, {100*hi:+.1f}] pp）")
        print(f"  四格表：两者皆成 {res['b11']}，仅 {m} 成 {res['b10']}，仅 {ref} 成 {res['b01']}，两者皆败 {res['b00']}")
        print(f"  种子整块符号翻转检验：完整4任务块 {res['n_full_blocks']}/{res['n_blocks']}，"
              f"精确枚举 2^{res['n_blocks']}={res['total']} 种翻转，"
              f"|D_perm|>=|{res['diff']:+d}| 占 {res['ge']}/{res['total']} → 双侧 p={res['p_flip']:.6f}{sig_flip}")
        print(f"  精确 McNemar（敏感性）：不一致对 {res['b10']} vs {res['b01']} → 双侧 p={res['p_mc']:.6f}{sig_mc}")
        t_parts = []
        for t in TASKS:
            ts = res["tasks"][t]
            if ts["n"] == 0:
                t_parts.append(f"{t}: NA")
            else:
                d = ts["k_m"] - ts["k_ref"]
                t_parts.append(f"{t} {ts['k_m']}/{ts['n']}vs{ts['k_ref']}/{ts['n']}({d:+d},McNemar p={ts['p_mc']:.4f})")
        print("  逐任务: " + " | ".join(t_parts))

    expl_keys = [("D", "B"), ("E", "B"), ("F", "B")]
    if all(k in results for k in expl_keys):
        raw = {k: results[k]["p_flip"] for k in expl_keys}
        adj = holm_adjust(raw)
        print("\n探索性 D–F vs B 种子整块检验 p 值（原始 → Holm 校正，仅供多重性参考）："
              + "；".join(f"{k[0]} vs B: {raw[k]:.6f} → {adj[k]:.6f}" for k in expl_keys))
    return results


def print_caveats(complete):
    print("\n== 5. 统计口径与解读约束 ==")
    notes = [
        "主要结论以 C vs B 的种子整块符号翻转双侧检验为准；A vs B 为独立专家上界参照。",
        "同一 seed 在 T1–T4 间复用且可能相关，整块翻转保留这种跨任务依赖；合并 McNemar 忽略该相关性，仅作敏感性复核。",
        "D–F vs B 为探索性比较，G、H 为任务私有对照（G 含 TALL 任务掩码，H 为未折叠私有 LoRA+AQ），不与 C–F 共享主干组混同。",
        "不显著 ≠ 统计等效/非劣效；实验16设计未设等效界值，禁止由 p≥0.05 推断等效。",
        "成功率与最大任务跌幅为闭环权重合并后评测结果；本脚本仅复核逐回合 CSV，不涉及训练轨迹、选层或超参搜索。",
    ]
    if not complete:
        notes.insert(0, "当前 CSV 未通过 640 回合完整性校验，所有数值均为部分数据子集统计，须待采集补齐后复跑。")
    for i, s in enumerate(notes, 1):
        print(f"  {i}. {s}")


def run_analysis(rows, strict=False):
    hard, warns, complete = validate_structure(rows)
    if hard:
        return 1
    print_success_table(rows)
    report_drops_vs_a(rows)
    report_comparisons(rows)
    print_caveats(complete)
    if strict and not complete:
        return 1
    return 0


def _brute_force_signflip(block_sums):
    obs = sum(block_sums)
    ge = 0
    for signs in itertools.product((-1, 1), repeat=len(block_sums)):
        if abs(sum(sg * s for sg, s in zip(signs, block_sums))) >= abs(obs):
            ge += 1
    total = 1 << len(block_sums)
    return ge / total, obs, ge, total


def selftest():
    print("== SYNTHETIC SELF-TEST（合成数据，非实验结果） ==")
    sums12 = [3, -1, 0, 2, -4, 1, 1, -2, 0, 4, -3, 2]
    dp_res = exact_block_signflip_p(sums12)
    bf_res = _brute_force_signflip(sums12)
    assert dp_res == bf_res, f"DP 与暴力枚举不一致: {dp_res} vs {bf_res}"
    print(f"[PASS] 种子块符号翻转 DP 与暴力枚举一致（12 块 4096 种）: {dp_res}")

    p_all4, obs_all4, ge_all4, tot_all4 = exact_block_signflip_p([4] * 20)
    assert obs_all4 == 80 and ge_all4 == 2 and tot_all4 == 2 ** 20
    assert abs(p_all4 - 2 / (2 ** 20)) < 1e-15
    p_zero, obs_zero, ge_zero, _ = exact_block_signflip_p([0] * 20)
    assert obs_zero == 0 and p_zero == 1.0 and ge_zero == 2 ** 20
    print(f"[PASS] 20 块边界情形正确：全 +4 时 p={p_all4:.9f}（2/1048576）；全 0 时 p={p_zero:.1f}")

    assert abs(exact_mcnemar_p([(1, 0)] * 10) - 2 * (0.5 ** 10)) < 1e-15
    assert exact_mcnemar_p([(1, 0)] * 5 + [(0, 1)] * 5) == 1.0
    assert exact_mcnemar_p([(1, 1), (0, 0)]) == 1.0
    holm = holm_adjust({("D", "B"): 0.01, ("E", "B"): 0.04, ("F", "B"): 0.03})
    assert abs(holm[("D", "B")] - 0.03) < 1e-12
    assert abs(holm[("F", "B")] - 0.06) < 1e-12
    assert abs(holm[("E", "B")] - 0.06) < 1e-12
    print("[PASS] 精确 McNemar 与 Holm 校正单元检查通过。")

    det_rows = []
    for t in TASKS:
        for i, s in enumerate(EXPECTED_SEEDS):
            det_rows.append({"method": "A", "task": t, "view": TASK_VIEW[t], "seed": s,
                             "success": int(i < 18)})
            det_rows.append({"method": "B", "task": t, "view": TASK_VIEW[t], "seed": s,
                             "success": int(i < 8)})
            det_rows.append({"method": "C", "task": t, "view": TASK_VIEW[t], "seed": s,
                             "success": int(i < 14)})
    res_cb = compare_pair(det_rows, "C", "B")
    assert res_cb["k_m"] == 56 and res_cb["k_ref"] == 32 and res_cb["diff"] == 24
    assert res_cb["b10"] == 24 and res_cb["b01"] == 0
    res_aa = compare_pair(det_rows, "A", "A")
    assert res_aa["diff"] == 0 and res_aa["p_flip"] == 1.0 and res_aa["p_mc"] == 1.0
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report_drops_vs_a(det_rows)
    drop_txt = buf.getvalue()
    assert "+50.0pp (+10/20)" in drop_txt, f"B 相对 A 跌幅方向错误:\n{drop_txt}"
    assert "+20.0pp (+4/20)" in drop_txt, f"C 相对 A 跌幅方向错误:\n{drop_txt}"
    print("[PASS] 配对差方向（C-B=+24）与相对 A 跌幅方向（B: +50.0pp/+10 回合）确定性断言通过。")

    rng = random.Random(16)
    base_p = {
        "A": {"T1": 0.90, "T2": 0.85, "T3": 0.80, "T4": 0.90},
        "B": {"T1": 0.45, "T2": 0.40, "T3": 0.35, "T4": 0.45},
        "C": {"T1": 0.80, "T2": 0.75, "T3": 0.60, "T4": 0.85},
        "D": {"T1": 0.65, "T2": 0.60, "T3": 0.55, "T4": 0.70},
        "E": {"T1": 0.70, "T2": 0.65, "T3": 0.55, "T4": 0.75},
        "F": {"T1": 0.75, "T2": 0.70, "T3": 0.60, "T4": 0.80},
        "G": {"T1": 0.85, "T2": 0.80, "T3": 0.75, "T4": 0.85},
        "H": {"T1": 0.90, "T2": 0.85, "T3": 0.80, "T4": 0.90},
    }
    rows = []
    for m in METHODS:
        for t in TASKS:
            for s in EXPECTED_SEEDS:
                latent = rng.gauss(0, 0.08)
                p = min(0.99, max(0.01, base_p[m][t] + latent))
                rows.append({"method": m, "task": t, "view": TASK_VIEW[t],
                             "seed": s, "success": int(rng.random() < p)})
    rng.shuffle(rows)
    print("\n--- SYNTHETIC 完整 640 行流程 ---")
    rc_full = run_analysis(rows, strict=True)
    assert rc_full == 0, f"完整合成数据返回码异常: {rc_full}"

    partial = [r for r in rows if not (r["method"] == "H" and r["task"] == "T3" and r["seed"] >= 160137)]
    print("\n--- SYNTHETIC 缺失 3 行流程 ---")
    rc_part = run_analysis(partial, strict=False)
    assert rc_part == 0
    assert run_analysis(partial, strict=True) == 1

    dup_rows = rows + [dict(rows[0])]
    print("\n--- SYNTHETIC 重复键拦截 ---")
    assert run_analysis(dup_rows) == 1
    bad_bind = [dict(r, view="V2") if r["task"] == "T1" and r["seed"] == 160120 else r for r in rows]
    print("\n--- SYNTHETIC 视角绑定违例拦截 ---")
    assert run_analysis(bad_bind) == 1
    print("\n== SELF-TEST DONE（全部为合成自测，未生成或暗示任何真实实验数值） ==")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="MergeVLA 实验16 独立配对统计复核")
    ap.add_argument("csv", nargs="?", help="逐回合 CSV 路径（列 method,task,view,seed,success，多余列忽略）")
    ap.add_argument("--strict", action="store_true", help="若未通过 640 回合完整性校验则返回退出码 1")
    ap.add_argument("--selftest", action="store_true", help="运行内存合成数据自测（非实验结果）")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.csv:
        ap.error("请提供逐回合 CSV 路径，或使用 --selftest 运行合成自测")
    path = Path(args.csv)
    if not path.exists():
        print(f"数据文件不存在：{path}\n实验16数据尚在采集；本脚本不内置任何结果。"
              f"可先运行 python exp16_review.py --selftest 验证脚本。", file=sys.stderr)
        sys.exit(2)
    rows, ignored, extra_unnamed, parse_errors = load_rows(path)
    print(f"载入文件：{path}")
    if ignored:
        print(f"已忽略多余列：{ignored}")
    if extra_unnamed:
        print(f"[WARN] 存在无表头的多余字段列：{extra_unnamed}")
    if parse_errors:
        for e in parse_errors[:15]:
            print(f"[FAIL] {e}")
        if len(parse_errors) > 15:
            print(f"[FAIL] 其余 {len(parse_errors) - 15} 条取值错误从略")
        print("存在列取值/格式错误，已中止统计计算。", file=sys.stderr)
        sys.exit(1)
    if not rows:
        print("CSV 无逐回合数据（0 行）。实验16数据尚在采集；本脚本不输出任何虚构结果。", file=sys.stderr)
        sys.exit(2)
    sys.exit(run_analysis(rows, strict=args.strict))


if __name__ == "__main__":
    main()
