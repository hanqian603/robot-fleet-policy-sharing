"""Generate all Experiment 12 figures and LaTeX tables directly from archived CSV/JSON files."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG_COPY = ROOT.parents[1] / "02_图片与回放/数据图"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_fig(fig, stem: str):
    FIG_COPY.mkdir(parents=True, exist_ok=True)
    for out_dir in (ROOT, FIG_COPY):
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}.png", dpi=320, bbox_inches="tight")
    plt.close(fig)


def build_fig1_cliff_and_holdout():
    cliff_json = json.loads((DATA / "exp12a/dense_cliff_and_loto.json").read_text(encoding="utf-8"))
    probe_rows = read_csv(DATA / "exp12a/dense_offline_probe.csv")
    holdout_deep = json.loads((DATA / "exp12a/holdout_deep_sensitivity.json").read_text(encoding="utf-8"))
    exp11_holdout = json.loads((DATA / "exp11_ref/holdout_summary.json").read_text(encoding="utf-8"))

    cuts = [
        "head_0_15", "head_0_16", "head_0_17", "head_0_18", "head_0_19",
        "head_0_20", "head_0_21", "head_0_22", "head_0_23", "head_all", "all_goal",
    ]
    x_labels = ["0-15", "0-16", "0-17", "0-18", "0-19", "0-20", "0-21", "0-22", "0-23", "ln2+fc2", "AllGoal"]

    rates, err_lo, err_hi, maes = [], [], [], []
    dev_sum = cliff_json["dev_summary"]
    for c in cuts:
        d = dev_sum[c]
        r = d["rate"] * 100.0
        cp = d["clopper_pearson_95"]
        rates.append(r)
        err_lo.append(max(0.0, r - cp[0] * 100.0))
        err_hi.append(max(0.0, cp[1] * 100.0 - r))
        c_maes = [float(p["motion_mae_6d"]) for p in probe_rows if p["config"] == c]
        maes.append(float(np.mean(c_maes)))

    tau_mae = float(cliff_json["loto"]["motion_mae_6d"]["full_fit_tau"])

    plt.rcParams.update({"font.size": 7.4, "pdf.fonttype": 42, "axes.spines.top": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(wspace=0.44, top=0.77, bottom=0.22, left=0.07, right=0.98)

    x = np.arange(len(cuts))
    ax1.errorbar(x, rates, yerr=[err_lo, err_hi], fmt="-o", ms=4.2, lw=1.5, capsize=2.2,
                 color="#1D70B8", ecolor="#74A9CF", label="Dev succ. (%) +/- CP CI", zorder=3)
    ax1.axhline(dev_sum["0_none"]["rate"] * 100.0, color="#264653", ls=":", lw=1.0, label="Independent (87.5%)")
    ax1.scatter([4], [rates[4]], s=55, facecolor="none", edgecolor="#2A9D8F", lw=1.8, zorder=4)
    ax1.annotate("k*=19 peak: 92.5%\n(50.6 MiB/task)", xy=(4, rates[4]), xytext=(2.0, 56),
                 fontsize=6.2, color="#1B6A5E", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=0.9))
    ax1.annotate("ln2+fc2: 0/80 cliff", xy=(9, rates[9]), xytext=(5.6, 20),
                 fontsize=6.2, color="#B22222", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#C84B31", lw=0.9))

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, maes, "--s", ms=3.5, lw=1.25, color="#C84B31", label="6D MAE (right)", zorder=2)
    ax1_r.axhline(tau_mae, color="#E9A825", ls="-.", lw=1.1, label=f"tau_MAE={tau_mae:.3f}")
    ax1_r.set_ylabel("Mean 6D MAE", color="#C84B31")
    ax1_r.tick_params(axis="y", labelcolor="#C84B31")
    ax1_r.set_ylim(-0.01, 0.25)

    ax1.set_xticks(x, x_labels, rotation=32, ha="right", fontsize=6.4)
    ax1.set_ylim(-6, 108)
    ax1.set_ylabel("Dev success rate (%)")
    ax1.set_title("(a) Action-head block cliff (dev, 80 rollouts/cut)", fontsize=8.0, pad=22)
    ax1.grid(axis="y", alpha=0.22, zorder=0)

    # Panel (b): 20-seed holdout comparison across T1..T4 + Overall
    tasks = ("T1", "T2", "T3", "T4", "All")
    methods = (
        ("Independent (0% sh.)", exp11_holdout["methods"]["independent"], "#4A5568"),
        ("Sel+H0-15 (99.7 MiB)", exp11_holdout["methods"]["selective_shared_head_0_15"], "#457B9D"),
        ("Sel+H0-19 (50.6 MiB)", holdout_deep["candidates"]["head_0_19"], "#2A9D8F"),
        ("Sel+H0-22 (13.8 MiB)", holdout_deep["candidates"]["head_0_22"], "#E07A5F"),
    )
    ax2.spines["right"].set_visible(False)
    xb = np.arange(len(tasks))
    bw = 0.20
    for idx, (lbl, mdict, col) in enumerate(methods):
        vals = [mdict["tasks"][tk]["rate"] * 100.0 for tk in ("T1", "T2", "T3", "T4")] + [mdict["rate"] * 100.0]
        bars = ax2.bar(xb + (idx - 1.5) * bw, vals, bw, color=col, label=lbl, zorder=3)
        for j, (b, v) in enumerate(zip(bars, vals)):
            if j == 4:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", rotation=90, fontsize=5.3, fontweight="bold")
    ax2.set_xticks(xb, tasks)
    ax2.set_ylim(60, 107)
    ax2.set_ylabel("Holdout success rate (%)")
    ax2.set_title("(b) 20-seed fresh holdout (160/arm)", fontsize=8.0, pad=22)
    ax2.grid(axis="y", alpha=0.22, zorder=0)

    h1, lb1 = ax1.get_legend_handles_labels()
    h1r, lb1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, lb1 + lb1r, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=5.5, ncol=2, columnspacing=0.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=5.4, ncol=2, columnspacing=0.7)

    save_fig(fig, "fig1_block_cliff_loto")

    # Auto-generate Table 12-A (key cuts dev + holdout + param cost)
    ind_h = exp11_holdout["methods"]["independent"]
    h15_h = exp11_holdout["methods"]["selective_shared_head_0_15"]
    h19_h = holdout_deep["candidates"]["head_0_19"]
    h22_h = holdout_deep["candidates"]["head_0_22"]
    hold_map = {"0_none": ind_h, "head_0_15": h15_h, "head_0_19": h19_h, "head_0_22": h22_h}
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Configuration & Priv./Task & 4-Fleet (GiB) & Dev (80) & Worst Drop & Mean 6D MAE & Holdout (160) \\",
        r"\midrule",
    ]
    rows_meta = [
        ("0_none", "Independent (Spec)", "1413.4M", "10.53", "--"),
        ("head_0_15", "Selective + Head 0--15", "99.7 MiB", "2.92", "head_0_15"),
        ("head_0_18", "Selective + Head 0--18", "62.9 MiB", "2.82", "head_0_18"),
        ("head_0_19", r"\textbf{Selective + Head 0--19 (k\_deploy)}", r"\textbf{50.6 MiB}", r"\textbf{2.78}", "head_0_19"),
        ("head_0_22", "Selective + Head 0--22 (LOTO tau)", "13.8 MiB", "2.67", "head_0_22"),
        ("head_0_23", "Selective + Head 0--23", "1.56 MiB", "2.64", "head_0_23"),
        ("head_all", "VLM + Full Head (spec proj)", "1.55 MiB", "2.64", "head_all"),
    ]
    for key, label, priv, fleet_g, mae_k in rows_meta:
        d = dev_sum[key]
        dev_str = f"{d['successes']}/80 ({d['rate']*100:.1f}\\%)"
        drop_str = f"{d['worst_task_drop_vs_ind_pp']:+.1f} pp"
        mae_val = "--" if mae_k == "--" else f"{np.mean([float(p['motion_mae_6d']) for p in probe_rows if p['config'] == mae_k]):.4f}"
        if key in hold_map:
            hm = hold_map[key]
            hold_str = f"{hm['successes']}/160 ({hm['rate']*100:.1f}\\%)"
        else:
            hold_str = "--"
        lines.append(f"{label} & {priv} & {fleet_g} & {dev_str} & {drop_str} & {mae_val} & {hold_str} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (ROOT / "table_12a_cliff.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fig2_cross_regime():
    pref_rows = read_csv(DATA / "exp12b/cross_suite_prefix_metrics.csv")
    cs_sum = json.loads((DATA / "exp12b/cross_suite_summary.json").read_text(encoding="utf-8"))
    tau_norm = float(cs_sum["tau_norm_mae"])

    suites = ("Spatial", "Object", "Goal", "Long10")
    stages = ("1_v_feat", "2_v_fused", "3_v_proj", "4_lm_early", "5_lm_mid", "6_full_vlm_no_aq", "7_full_vlm_aq", "8_vlm_head_kstar")
    st_lbls = ["V-Feat", "V-Fus", "V-Proj", "LM-E", "LM-M", "LM-L", "VLM+AQ", "+H0-15"]
    scols = {"Spatial": "#C84B31", "Object": "#E9A825", "Goal": "#2A9D8F", "Long10": "#1D70B8"}

    plt.rcParams.update({"font.size": 7.4, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.50), gridspec_kw={"width_ratios": [1.16, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.78, bottom=0.22, left=0.07, right=0.98)

    xs = np.arange(len(stages))
    for s in suites:
        ys = []
        for st in stages:
            row = next(r for r in pref_rows if r["suite"] == s and r["base"] == "Mean-VLM" and r["stage"] == st)
            ys.append(float(row["norm_mae_6d"]))
        ax1.plot(xs, ys, "-o", ms=3.6, lw=1.4, color=scols[s], label=s, zorder=3)

    ax1.axhline(tau_norm, color="#111111", ls="--", lw=1.1, label=f"Frozen tau={tau_norm:.4f}")
    ax1.fill_between([-0.3, len(stages) - 0.7], 0, tau_norm, color="#2A9D8F", alpha=0.10, zorder=1)
    ax1.annotate("Goal & Long10 V-Feat\npass (<tau): share 303.2M", xy=(0, 0.018), xytext=(1.5, 0.045),
                 fontsize=6.1, color="#1B6A5E", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=0.9))
    ax1.set_xticks(xs, st_lbls, rotation=28, ha="right", fontsize=6.4)
    ax1.set_ylim(-0.005, 0.265)
    ax1.set_ylabel("Offline norm. 6D MAE (Mean-VLM)")
    ax1.set_title("(a) Zero-shot frozen threshold transfer", fontsize=8.0, pad=20)
    ax1.grid(axis="y", alpha=0.22, zorder=0)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=5.6, ncol=3, columnspacing=0.8)

    # Panel (b): Closed-loop 4 suites + Total
    arms_meta = (
        ("independent", "Independent (10.53G)", "#264653"),
        ("fixed_deep_mean", "Fixed-Deep (2.92G)", "#C84B31"),
        ("fixed_full_vlm_mean", "Fixed-Full-VLM (3.53G)", "#E07A5F"),
        ("adaptive_selective", "Adaptive-Sel. (9.97G)", "#2A9D8F"),
    )
    cats = ("Spatial", "Object", "Goal", "Long10", "All (120)")
    xb = np.arange(len(cats))
    bw = 0.19
    for idx, (akey, lbl, col) in enumerate(arms_meta):
        ad = cs_sum["arms"][akey]
        vals = [ad["suites"][s]["rate"] * 100.0 for s in suites] + [ad["rate"] * 100.0]
        bars = ax2.bar(xb + (idx - 1.5) * bw, vals, bw, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            if v > 0:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}" if v < 100 else "100", ha="center", va="bottom", fontsize=4.8)
    ax2.set_xticks(xb, cats, fontsize=6.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Closed-loop success rate (%)")
    ax2.set_title("(b) High-drift cross-suite rollouts (480 total)", fontsize=8.0, pad=20)
    ax2.grid(axis="y", alpha=0.22, zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=5.4, ncol=2, columnspacing=0.8)

    save_fig(fig, "fig2_cross_regime_h3")

    # Auto-generate Table 12-B
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Policy Arm & Shared Strategy & Fleet (GiB) & Spatial & Object & Goal & Long10 & All (120) [95\% CI] \\",
        r"\midrule",
    ]
    pretty = {
        "independent": ("Independent Specialists", "None (0\\%)"),
        "fixed_deep_mean": ("Fixed-Deep (Mean+GoalHead)", "Full VLM + H0--15"),
        "fixed_full_vlm_mean": ("Fixed-Full-VLM (Mean+Spec)", "Full VLM + AQ"),
        "adaptive_selective": (r"\textbf{Adaptive-Selective (H3)}", r"\textbf{Auto V-Feat (G/L10)}"),
    }
    for akey in ("independent", "fixed_deep_mean", "fixed_full_vlm_mean", "adaptive_selective"):
        ad = cs_sum["arms"][akey]
        nm, strat = pretty[akey]
        scols_tex = [f"{ad['suites'][s]['successes']}/30" for s in suites]
        ci = ad["wilson_95"]
        tot = f"{ad['successes']}/120 ({ad['rate']*100:.1f}\\%, [{ci[0]*100:.1f}, {ci[1]*100:.1f}])"
        lines.append(f"{nm} & {strat} & {ad['fleet_4_bf16_gib']:.2f} & " + " & ".join(scols_tex) + f" & {tot} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (ROOT / "table_12b_regime.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fig3_system_tallmask_livefleet():
    srv_rows = read_csv(DATA / "exp12c/tallmasks_serving_benchmark.csv")
    srv_sum = json.loads((DATA / "exp12c/serving_scaling_summary.json").read_text(encoding="utf-8"))
    live_sum = json.loads((DATA / "exp12c/live_fleet_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 7.2, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.50), gridspec_kw={"width_ratios": [1.08, 0.96, 1.06]})
    fig.subplots_adjust(wspace=0.35, top=0.80, bottom=0.20, left=0.06, right=0.96)

    # Panel (a): B=4 Balanced Throughput vs E2E P95 Latency
    modes_a = [
        ("tallmask_cpu_grouped", "TallMask-CPU", "#9B2226", "^", (470, 13.5)),
        ("tallmask_gpu_grouped", "TallMask-GPU", "#AE2012", "v", (255, 7.5)),
        ("4_experts_resident_grouped", "4-Exp Grouped", "#6C757D", "s", (280, 21.0)),
        ("shared_vlm_mixed_batch", "Shared-VLM Mix", "#457B9D", "D", (265, 28.5)),
        ("selective_shared_head_0_15_mixed_batch", "Sel+H0-15 Mix", "#1D70B8", "P", (265, 35.0)),
        ("selective_head_0_19_mixed", "Sel+H0-19 Mix", "#2A9D8F", "o", (245, 41.5)),
    ]
    b4 = [r for r in srv_rows if r["batch_size"] == "4" and r["traffic"] == "balanced"]
    for mkey, lbl, col, mk, (tx, ty) in modes_a:
        r = next(x for x in b4 if x["mode"] == mkey)
        p95 = float(r["e2e_p95_ms"])
        tput = float(r["throughput_e2e_chunks_s"])
        static_g = float(r["static_alloc_gib"])
        ax1.scatter([p95], [tput], s=max(30, static_g * 7.0), color=col, marker=mk, zorder=4)
        ax1.annotate(f"{lbl} ({static_g:.1f}G)", xy=(p95, tput), xytext=(tx, ty),
                     fontsize=5.2, color=col, fontweight="bold" if "19" in lbl else "normal",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6))
    ax1.set_xlim(40, 790)
    ax1.set_ylim(0, 46)
    ax1.set_xlabel("Balanced B=4 E2E P95 (ms)")
    ax1.set_ylabel("Throughput (chunks/s)")
    ax1.set_title("(a) Single-GPU B=4 serving", fontsize=7.8, pad=18)
    ax1.grid(True, alpha=0.22, zorder=0)

    # Panel (b): K=1..32 Scaling Peak CUDA Alloc (GiB)
    sc_modes = [
        ("independent", "Indep. (OOM@16)", "#6C757D", "s"),
        ("tallmask_gpu", "TallMask-GPU (OOM@32)", "#C84B31", "^"),
        ("selective_kstar", "Sel+H0-19 (K=32: 4.5G)", "#2A9D8F", "o"),
    ]
    for mkey, lbl, col, mk in sc_modes:
        pts = [x for x in srv_sum["scaling"] if x["mode"] == mkey and x["status"] == "ok"]
        ks = [p["K"] for p in pts]
        pks = [p["peak_alloc_gib"] for p in pts]
        ax2.plot(ks, pks, f"-{mk}", ms=4.0, lw=1.4, color=col, label=lbl, zorder=3)
        oom_pts = [x for x in srv_sum["scaling"] if x["mode"] == mkey and x["status"] == "oom"]
        for op in oom_pts:
            ax2.scatter([op["K"]], [37.5], marker="x", s=46, color=col, lw=1.7, zorder=5)
            ax2.text(op["K"], 39.2, f"OOM\nK={op['K']}", ha="center", va="bottom", fontsize=5.0, color=col, fontweight="bold")
    ax2.axhline(8.0, color="#1D70B8", ls="--", lw=1.0, label="8 GB Edge GPU")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax2.set_ylim(0, 48)
    ax2.set_xlabel("Concurrent specialists K")
    ax2.set_ylabel("Peak CUDA Alloc (GiB)")
    ax2.set_title("(b) Multi-policy VRAM scaling", fontsize=7.8, pad=18)
    ax2.grid(True, alpha=0.22, zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=4.8, ncol=2, columnspacing=0.6)

    # Panel (c): Live Concurrent Multi-Env Fleet (N=1,2,4,8)
    ns = [1, 2, 4, 8]
    ind_runs = [next(r for r in live_sum["runs"] if r["N"] == n and r["mode"] == "independent_grouped") for n in ns]
    sel_runs = [next(r for r in live_sum["runs"] if r["N"] == n and r["mode"] != "independent_grouped") for n in ns]

    xn = np.arange(len(ns))
    bw = 0.34
    ax3.bar(xn - bw / 2, [r["episodes_per_hour"] for r in ind_runs], bw, color="#6C757D", label="Ind. (ep/hr)", zorder=3)
    ax3.bar(xn + bw / 2, [r["episodes_per_hour"] for r in sel_runs], bw, color="#2A9D8F", label="Sel+H19 (ep/hr)", zorder=3)
    ax3.text(xn[-1] + bw / 2, sel_runs[-1]["episodes_per_hour"] + 90, f"{int(round(sel_runs[-1]['episodes_per_hour']))}", ha="center", va="bottom", fontsize=5.5, color="#1B6A5E", fontweight="bold")
    ax3.text(xn[-1] - bw / 2, 1600, f"{int(round(ind_runs[-1]['episodes_per_hour']))}", ha="center", va="center", fontsize=5.2, color="#FFFFFF", fontweight="bold", rotation=90)

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.plot(xn, [r["rtt_p95_ms"] for r in ind_runs], "--s", ms=3.5, lw=1.2, color="#C84B31", label="Ind P95")
    ax3_r.plot(xn, [r["rtt_p95_ms"] for r in sel_runs], "-o", ms=3.8, lw=1.35, color="#1D70B8", label="Sel P95")
    ax3_r.axhline(200.0, color="#777777", ls=":", lw=0.9)
    ax3_r.text(0.05, 206.0, "200ms SLA", fontsize=5.0, color="#555555")
    ax3_r.set_ylabel("Client P95 RTT (ms)", color="#1D70B8")
    ax3_r.tick_params(axis="y", labelcolor="#1D70B8")
    ax3_r.set_ylim(0, 295)

    ax3.set_xticks(xn, [f"N={n}" for n in ns])
    ax3.set_ylim(0, 4800)
    ax3.set_ylabel("Fleet throughput (ep/hr)")
    ax3.set_title("(c) Live multi-env fleet", fontsize=7.8, pad=18)
    ax3.grid(axis="y", alpha=0.22, zorder=0)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=4.8, ncol=2, columnspacing=0.6)

    save_fig(fig, "fig3_system_tallmask_livefleet")

    # Auto-generate Table 12-C (Serving B=4) & Table 12-C Live
    t_lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Serving Architecture ($B=4$) & Static (GiB) & Switch (ms) & Bal. P95 (ms) & Bal. c/s & Skew P95 (ms) & Skew c/s \\",
        r"\midrule",
    ]
    rows_t = [
        ("tallmask_cpu_grouped", "Stock TallMask-CPU (Grouped)", f"{srv_sum['tallmask_cpu_switch']['mean_ms']:.1f}"),
        ("tallmask_gpu_grouped", "Stock TallMask-GPU (Grouped)", f"{srv_sum['tallmask_gpu_switch']['mean_ms']:.1f}"),
        ("4_experts_resident_grouped", "4-Expert Resident (Grouped)", "0.0"),
        ("shared_vlm_mixed_batch", "Shared-VLM (Mixed-Batch)", "0.0"),
        ("selective_shared_head_0_15_mixed_batch", "Selective+Head 0--15 (Mixed)", "0.0"),
        ("selective_head_0_19_mixed", r"\textbf{Selective+Head 0--19 (Mixed)}", r"\textbf{0.0}"),
    ]
    for mkey, lbl, sw in rows_t:
        rb = next(x for x in srv_rows if x["mode"] == mkey and x["batch_size"] == "4" and x["traffic"] == "balanced")
        rs = next(x for x in srv_rows if x["mode"] == mkey and x["batch_size"] == "4" and x["traffic"] == "skewed")
        t_lines.append(
            f"{lbl} & {float(rb['static_alloc_gib']):.2f} & {sw} & {float(rb['e2e_p95_ms']):.1f} & "
            f"{float(rb['throughput_e2e_chunks_s']):.2f} & {float(rs['e2e_p95_ms']):.1f} & {float(rs['throughput_e2e_chunks_s']):.2f} " + r"\\"
        )
    t_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (ROOT / "table_12c_serving.tex").write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    # Live fleet table
    l_lines = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Fleet $N$ & Backend & Success & Ep/hr & P50 / P95 RTT (ms) & Queue / GPU (ms) & $>200$\,ms Miss & Peak VRAM (GiB) \\",
        r"\midrule",
    ]
    for n in ns:
        ri = next(r for r in live_sum["runs"] if r["N"] == n and r["mode"] == "independent_grouped")
        rs = next(r for r in live_sum["runs"] if r["N"] == n and r["mode"] != "independent_grouped")
        for tag, r in (("Ind-Grp", ri), (r"\textbf{Sel+H19-Mix}", rs)):
            q_ms = r["ipc_req_mean_ms"] + r["coalesce_mean_ms"]
            l_lines.append(
                f"N={n} & {tag} & {r['successes']}/{r['episodes']} ({r['success_rate']*100:.1f}\\%) & "
                f"{r['episodes_per_hour']:.0f} & {r['rtt_p50_ms']:.1f} / {r['rtt_p95_ms']:.1f} & "
                f"{q_ms:.1f} / {r['gpu_compute_mean_ms']:.1f} & {r['miss_gt_200ms_pct']:.2f}\\% & {r['peak_alloc_gib']:.2f} " + r"\\"
            )
    l_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (ROOT / "table_12c_live.tex").write_text("\n".join(l_lines) + "\n", encoding="utf-8")


def main():
    build_fig1_cliff_and_holdout()
    build_fig2_cross_regime()
    build_fig3_system_tallmask_livefleet()
    print("Generated all Experiment 12 figures and LaTeX tables cleanly.")


if __name__ == "__main__":
    main()
