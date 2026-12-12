"""Generate all figures and LaTeX tables directly from archived Exp 11 CSV/JSON outputs."""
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


def build_fig1_p0():
    p0 = json.loads((DATA / "p0/summary.json").read_text(encoding="utf-8"))
    tasks = ("T1", "T2", "T3", "T4")
    variants = (
        ("spec_vlm__spec_aq__spec_head", "Orig. Specialist", "#264653"),
        ("goal_vlm__spec_aq__spec_head", "Goal VLM + Spec AQ", "#2A9D8F"),
        ("goal_vlm__goal_aq__spec_head", "100% Goal VLM + Spec Head", "#1D70B8"),
        ("goal_vlm__goal_aq__exp10_frozen_head", "Goal VLM + Exp10 BC Head", "#C84B31"),
    )

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.20, left=0.07, right=0.98)

    x = np.arange(len(tasks))
    w = 0.19
    for idx, (vkey, label, color) in enumerate(variants):
        rates = [p0["tasks"][tk]["closed_loop"][vkey]["total"] / 20.0 * 100.0 for tk in tasks]
        bars = ax1.bar(x + (idx - 1.5) * w, rates, w, color=color, label=label, zorder=3)
        for b, r in zip(bars, rates):
            ax1.text(b.get_x() + b.get_width() / 2, r + 1.8, f"{int(round(r))}", ha="center", va="bottom", fontsize=6.2)

    ax1.set_xticks(x, tasks)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Dev success rate (%)")
    ax1.set_title("(a) Closed-loop 2x2 swap (80 rollouts/bar set)", fontsize=8.5, pad=6)
    ax1.grid(axis="y", alpha=0.25, zorder=0)

    # Right panel: offline 6D MAE vs Orig Specialist
    off_variants = variants[1:]
    w2 = 0.27
    for idx, (vkey, label, color) in enumerate(off_variants):
        maes = [p0["tasks"][tk]["offline"][vkey]["motion_mae_6d"] * 1000.0 for tk in tasks]
        bars = ax2.bar(x + (idx - 1.0) * w2, maes, w2, color=color, zorder=3)
        for b, m in zip(bars, maes):
            ax2.text(b.get_x() + b.get_width() / 2, m + 0.6, f"{m:.1f}", ha="center", va="bottom", fontsize=5.2)

    ax2.set_xticks(x, tasks)
    ax2.set_ylim(0, 35)
    ax2.set_ylabel("Offline 6D MAE (x1e-3)")
    ax2.set_title("(b) Open-loop action drift vs. Spec", fontsize=8.5, pad=6)
    ax2.grid(axis="y", alpha=0.25, zorder=0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7.0,
               columnspacing=1.0, handlelength=1.2)
    save_fig(fig, "fig1_p0_deconfounding")

    # Also write P0 LaTeX table rows
    lines = [r"\begin{tabular}{lccccc}", r"\hline",
             r"Variant (VLM / AQ / Head) & T1 & T2 & T3 & T4 & Total \\", r"\hline"]
    pretty = {
        "spec_vlm__spec_aq__spec_head": "Spec / Spec / Spec",
        "spec_vlm__goal_aq__spec_head": "Spec / Goal / Spec",
        "goal_vlm__spec_aq__spec_head": "Goal / Spec / Spec",
        "goal_vlm__goal_aq__spec_head": r"\textbf{Goal / Goal / Spec}",
        "goal_vlm__goal_aq__exp10_frozen_head": "Goal / Goal / Exp10-BC",
    }
    for vkey in p0["variants"]:
        cols = [f"{p0['tasks'][tk]['closed_loop'][vkey]['total']}/20" for tk in tasks]
        tot = sum(p0["tasks"][tk]["closed_loop"][vkey]["total"] for tk in tasks)
        lines.append(f"{pretty[vkey]} & " + " & ".join(cols) + f" & {tot}/80 " + r"\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    (ROOT / "table_p0.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fig2_compatibility():
    mod_rows = read_csv(DATA / "p1/module_metrics.csv")
    loto = json.loads((DATA / "p1/loto_validation.json").read_text(encoding="utf-8"))
    tasks = ("T1", "T2", "T3", "T4")
    vlm_groups = ("vision_featurizer", "vision_fused", "vision_projector", "lm_early", "lm_mid", "lm_late", "action_queries")
    g_short = {
        "vision_featurizer": "Vis-Feats", "vision_fused": "Vis-Fused", "vision_projector": "Vis-Proj",
        "lm_early": "LM-0..7", "lm_mid": "LM-8..15", "lm_late": "LM-16..23", "action_queries": "AQ",
    }
    colors = {"T1": "#1D70B8", "T2": "#2A9D8F", "T3": "#E9A825", "T4": "#C84B31"}

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.40), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(wspace=0.33, top=0.84, bottom=0.22, left=0.08, right=0.93)

    # Panel (a): Rel Frobenius vs Offline 6D MAE across 7 VLM groups x 4 tasks
    for tk in tasks:
        xs, ys = [], []
        for r in mod_rows:
            if r["task"] == tk and r["module"] in vlm_groups:
                xs.append(float(r["rel_frobenius"]) * 100.0)
                ys.append(float(r["motion_mae_6d"]) * 1000.0)
        ax1.scatter(xs, ys, s=26, color=colors[tk], label=tk, alpha=0.88, zorder=3)
    # Annotate vision_projector vs vision_fused clearly
    vp_x = np.mean([float(r["rel_frobenius"]) * 100.0 for r in mod_rows if r["module"] == "vision_projector"])
    vp_y = np.mean([float(r["motion_mae_6d"]) * 1000.0 for r in mod_rows if r["module"] == "vision_projector"])
    vf_x = np.mean([float(r["rel_frobenius"]) * 100.0 for r in mod_rows if r["module"] == "vision_fused"])
    vf_y = np.mean([float(r["motion_mae_6d"]) * 1000.0 for r in mod_rows if r["module"] == "vision_fused"])
    ax1.annotate("Vis-Proj\n(high drift, low MAE)", xy=(vp_x, vp_y), xytext=(vp_x - 0.65, vp_y + 2.4),
                 fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.7, color="#444"))
    ax1.annotate("Vis-Fused\n(low drift, high MAE)", xy=(vf_x, vf_y), xytext=(vf_x + 0.18, vf_y + 1.0),
                 fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.7, color="#444"))
    r_val = loto["correlations"]["vlm_rel_frobenius_vs_module_mae_pearson"]
    ax1.text(0.97, 0.94, f"Pearson r = {r_val:.2f}", transform=ax1.transAxes, ha="right", va="top", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.25", fc="#f4f6f8", ec="#cbd5e1"))
    ax1.set_xlabel("Relative parameter drift (%)")
    ax1.set_ylabel("Leave-one-shared 6D MAE (x1e-3)")
    ax1.set_title("(a) Parameter distance vs. functional sensitivity", fontsize=8.3, pad=6)
    ax1.set_xlim(0.0, 1.80)
    ax1.set_ylim(0.0, 12.2)
    ax1.grid(alpha=0.25, zorder=0)
    ax1.legend(frameon=False, fontsize=6.8, loc="center right", ncol=2)

    # Panel (b): Prefix sharing depth curve (Success rate & 4-robot BF16 footprint)
    stages = [
        ("0_none", "Orig.\n(0%)"),
        ("2_vision_proj", "Vis+Proj\n(47%)"),
        ("6_full_vlm_plus_aq", "Full VLM\n(66%)"),
        ("7_full_vlm_head_0_15", "+Head 0-15\n(72%)"),
        ("8_all_goal", "All Goal\n(75%)"),
    ]
    xs2 = np.arange(len(stages))
    rates = [
        np.mean([loto["closed_loop_dev_rates"][tk][sk] for tk in tasks]) * 100.0
        for sk, _ in stages
    ]
    gibs = [loto["configs_fleet_footprint"][sk]["fleet_4_bf16_gib"] for sk, _ in stages]

    ax2.plot(xs2, rates, "-o", color="#1D70B8", lw=1.8, ms=5, label="Closed-loop success (%)", zorder=4)
    for xi, ri in zip(xs2, rates):
        if xi == 0:
            ax2.text(xi, ri - 13.5, f"{ri:.1f}%", ha="center", va="bottom", fontsize=6.4, color="#1D70B8", fontweight="bold")
        elif xi == 4:
            ax2.text(xi - 0.16, ri + 1.5, f"{ri:.1f}%", ha="right", va="bottom", fontsize=6.4, color="#1D70B8", fontweight="bold")
        else:
            ax2.text(xi, ri + 4.2, f"{ri:.1f}%", ha="center", va="bottom", fontsize=6.4, color="#1D70B8", fontweight="bold")
    ax2.set_xticks(xs2, [lbl for _, lbl in stages], fontsize=6.8)
    ax2.set_ylim(-6, 112)
    ax2.set_ylabel("Mean dev success (%)", color="#1D70B8")
    ax2.grid(alpha=0.25, zorder=0)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xs2, gibs, "--s", color="#C84B31", lw=1.4, ms=4.5, label="4-robot BF16 weights (GiB)", zorder=3)
    for xi, gi in zip(xs2, gibs):
        ax2_r.text(xi, gi + 0.45, f"{gi:.2f}G", ha="center", va="bottom", fontsize=6.2, color="#C84B31")
    ax2_r.set_ylim(0, 12.8)
    ax2_r.set_ylabel("4-robot footprint (GiB)", color="#C84B31")
    ax2.set_title("(b) Depth-accuracy-memory phase transition", fontsize=8.3, pad=6)
    ax2.axvline(3.5, color="#64748b", ls=":", lw=1.0)
    ax2.text(3.45, 36, "Blocks 16-23\ncliff", ha="right", fontsize=6.3, color="#475569")

    save_fig(fig, "fig2_compatibility_depth")

    # Write 20-seed holdout + unseen-station LaTeX table
    hold = json.loads((DATA / "p1/holdout_summary.json").read_text(encoding="utf-8"))
    unseen_path = DATA / "p1/unseen_5station_summary.json"
    unseen = json.loads(unseen_path.read_text(encoding="utf-8")) if unseen_path.is_file() else None
    foot = loto["configs_fleet_footprint"]
    map_foot = {
        "independent": ("Independent (4x)", foot["0_none"]),
        "shared_vlm_zero_retrain": ("Shared-VLM (ours)", foot["6_full_vlm_plus_aq"]),
        "selective_shared_head_0_15": (r"\textbf{Selective+Head0-15}", foot["7_full_vlm_head_0_15"]),
    }
    tlines = [
        r"\begin{tabular}{lccccccc}",
        r"\hline",
        r"Method & GiB (4x) & T1 & T2 & T3 & T4 & Total & Worst $\Delta$ \\",
        r"\hline",
    ]
    for mk, (mlabel, fm) in map_foot.items():
        m = hold["methods"][mk]
        tcols = [f"{m['tasks'][tk]['successes']}/40" for tk in tasks]
        tlines.append(
            f"{mlabel} & {fm['fleet_4_bf16_gib']:.2f} & " + " & ".join(tcols) +
            f" & {m['successes']}/160 ({m['rate']*100:.1f}\\%) & {m['worst_task_drop_vs_ind_pp']:+.1f}pp " + r"\\"
        )
    tlines.extend([r"\hline", r"\end{tabular}"])
    (ROOT / "table_holdout.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    if unseen is not None:
        ulines = [
            r"\begin{tabular}{lccc}",
            r"\hline",
            r"Method (5 Unseen Offsets) & Moving & Fixed & Total (320) \\",
            r"\hline",
            f"Exp09 Independent & 124/160 & 84/160 & {unseen['exp09_independent_successes']}/320 " + r"\\",
            f"Exp09 MergeVLA (Goal) & 121/160 & 83/160 & {unseen['exp09_merged_goal_base_successes']}/320 " + r"\\",
            f"Selective+Head0-15 (ours) & {unseen['chosen_moving']}/160 & {unseen['chosen_fixed']}/160 & {unseen['chosen_successes']}/320 " + r"\\",
            r"\hline",
            r"\end{tabular}",
        ]
        (ROOT / "table_unseen.tex").write_text("\n".join(ulines) + "\n", encoding="utf-8")


def build_fig3_serving():
    rows = read_csv(DATA / "p2/serving_benchmark.csv")
    srv = json.loads((DATA / "p2/serving_summary.json").read_text(encoding="utf-8"))

    modes = (
        ("4_experts_resident_seq", "4-Exp Seq (10.76G)", "#7f8c8d", "--o"),
        ("4_experts_resident_grouped", "4-Exp Grouped (10.76G)", "#C84B31", "-^"),
        ("shared_vlm_grouped", "Shared-VLM Grouped (3.69G)", "#E9A825", "-s"),
        ("shared_vlm_mixed_batch", "Shared-VLM Mixed (3.69G)", "#2A9D8F", "-d"),
        ("selective_shared_head_0_15_mixed_batch", "Selective+Head0-15 Mixed (3.28G)", "#1D70B8", "-o"),
    )

    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.48, 2.92), gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.subplots_adjust(hspace=0.62, top=0.82, bottom=0.11, left=0.16, right=0.97)

    for mkey, label, color, fmt in modes:
        sub = sorted([r for r in rows if r["mode"] == mkey and r["traffic"] == "balanced"], key=lambda x: int(x["batch_size"]))
        p95 = [float(r["e2e_p95_ms"]) for r in sub]
        tput = [float(r["throughput_e2e_chunks_s"]) for r in sub]
        ax1.plot(p95, tput, fmt, color=color, lw=1.6, ms=4.2, label=label, zorder=3)
        # Annotate B=4 points cleanly for key curves
        if mkey in ("4_experts_resident_grouped", "selective_shared_head_0_15_mixed_batch"):
            b4 = next(r for r in sub if int(r["batch_size"]) == 4)
            dx, dy = (14, -1.8) if mkey.startswith("4_experts") else (-14, 2.2)
            ax1.annotate("B=4", xy=(float(b4["e2e_p95_ms"]), float(b4["throughput_e2e_chunks_s"])),
                         xytext=(float(b4["e2e_p95_ms"]) + dx, float(b4["throughput_e2e_chunks_s"]) + dy),
                         fontsize=6.4, color=color, fontweight="bold")
    ax1.axvline(120, color="#64748b", ls=":", lw=1.0)
    ax1.text(124, 19.6, "120ms budget", fontsize=6.4, color="#475569")
    ax1.set_xlabel("End-to-end P95 latency (ms)")
    ax1.set_ylabel("Throughput (H8 chunks/s)")
    ax1.set_xlim(25, 455)
    ax1.set_ylim(18.5, 46.5)
    ax1.set_title("(a) Balanced traffic throughput-latency Pareto", fontsize=8.3, pad=6)
    ax1.grid(alpha=0.25, zorder=0)

    # Panel (b): Static and B=4 Peak Allocated Memory
    mem_modes = (
        ("4_experts_resident_grouped", "4-Exp\nResident"),
        ("shared_vlm_mixed_batch", "Shared-VLM\nMixed"),
        ("selective_shared_head_0_15_mixed_batch", "Selective\n+Head0-15"),
    )
    xm = np.arange(len(mem_modes))
    stat_g = [next(float(r["static_alloc_gib"]) for r in rows if r["mode"] == mk) for mk, _ in mem_modes]
    peak4_g = [next(float(r["peak_alloc_gib"]) for r in rows if r["mode"] == mk and r["traffic"] == "balanced" and int(r["batch_size"]) == 4) for mk, _ in mem_modes]
    peak16_g = [next(float(r["peak_alloc_gib"]) for r in rows if r["mode"] == mk and r["traffic"] == "balanced" and int(r["batch_size"]) == 16) for mk, _ in mem_modes]

    wb = 0.25
    b1 = ax2.bar(xm - wb, stat_g, wb, color="#64748b", label="Static weights", zorder=3)
    b2 = ax2.bar(xm, peak4_g, wb, color="#2A9D8F", label="Peak (B=4)", zorder=3)
    b3 = ax2.bar(xm + wb, peak16_g, wb, color="#1D70B8", label="Peak (B=16)", zorder=3)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0)
    ax2.axhline(8.0, color="#C84B31", ls="--", lw=1.0)
    ax2.text(1.0, 8.65, "8 GB GPU limit", ha="center", fontsize=6.4, color="#C84B31")
    ax2.set_xticks(xm, [lbl for _, lbl in mem_modes], fontsize=7.0)
    ax2.set_ylim(0, 14.2)
    ax2.set_ylabel("GPU allocated memory (GiB)")
    ax2.set_title("(b) Measured GPU footprint (RTX 5880 Ada)", fontsize=8.3, pad=6)
    ax2.grid(axis="y", alpha=0.25, zorder=0)
    ax2.legend(frameon=False, fontsize=6.3, loc="upper right")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=6.1,
               columnspacing=0.6, handlelength=1.2)
    save_fig(fig, "fig3_serving_pareto")

    # Write P2 B=4 / B=8 / B=16 LaTeX summary table
    tlines = [
        r"\begin{tabular}{lcccccc}",
        r"\hline",
        r"Serving Mode & Static & Peak$_{B=4}$ & P95$_{B=4}$ & Tput$_{B=4}$ & P95$_{B=8}$ & Tput$_{B=8}$ \\",
        r"\hline",
    ]
    short_m = {
        "4_experts_resident_seq": "4-Exp Seq",
        "4_experts_resident_grouped": "4-Exp Grouped",
        "shared_vlm_grouped": "Shared-VLM Grouped",
        "shared_vlm_mixed_batch": "Shared-VLM Mixed",
        "selective_shared_head_0_15_mixed_batch": r"\textbf{Selective+Head0-15}",
    }
    for mkey, _, _, _ in modes:
        r4 = next(r for r in rows if r["mode"] == mkey and r["traffic"] == "balanced" and int(r["batch_size"]) == 4)
        r8 = next(r for r in rows if r["mode"] == mkey and r["traffic"] == "balanced" and int(r["batch_size"]) == 8)
        tlines.append(
            f"{short_m[mkey]} & {float(r4['static_alloc_gib']):.2f}G & {float(r4['peak_alloc_gib']):.2f}G & "
            f"{float(r4['e2e_p95_ms']):.1f}ms & {float(r4['throughput_e2e_chunks_s']):.1f} & "
            f"{float(r8['e2e_p95_ms']):.1f}ms & {float(r8['throughput_e2e_chunks_s']):.1f} " + r"\\"
        )
    tlines.extend([r"\hline", r"\end{tabular}"])
    (ROOT / "table_serving.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")


def main():
    build_fig1_p0()
    build_fig2_compatibility()
    build_fig3_serving()
    print("All figures and LaTeX tables generated cleanly.")


if __name__ == "__main__":
    main()
