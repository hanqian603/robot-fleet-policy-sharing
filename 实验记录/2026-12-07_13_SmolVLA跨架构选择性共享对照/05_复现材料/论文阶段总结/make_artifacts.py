import csv
import json
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
TAB_DIR = os.path.join(BASE_DIR, "tables")
IMG_ARCHIVE_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "02_图片与回放"))

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(IMG_ARCHIVE_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(name):
    with open(os.path.join(DATA_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(name):
    with open(os.path.join(DATA_DIR, name), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_fig(fig, stem):
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    shutil.copy2(png_path, os.path.join(IMG_ARCHIVE_DIR, f"{stem}.png"))
    shutil.copy2(pdf_path, os.path.join(IMG_ARCHIVE_DIR, f"{stem}.pdf"))
    plt.close(fig)


def make_fig1():
    # MergeVLA module drift vs MAE from Exp 11
    m11_rows = load_csv("exp11_module_metrics.csv")
    mod_agg = {}
    for r in m11_rows:
        if r["rel_frobenius"] in ("NA", ""):
            continue
        m = r["module"]
        mod_agg.setdefault(m, []).append((float(r["rel_frobenius"]), float(r["motion_mae_6d"])))
    m_names = list(mod_agg.keys())
    m_rf = [np.mean([x[0] for x in mod_agg[m]]) * 100.0 for m in m_names]
    m_mae = [np.mean([x[1] for x in mod_agg[m]]) for m in m_names]
    m_r = float(np.corrcoef(m_rf, m_mae)[0, 1])

    # SmolVLA module drift vs MAE from Exp 13-B
    s_rows = load_csv("exp13_b_module_audit.csv")
    s_corr = load_json("exp13_b_corr.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Panel (a) MergeVLA
    colors_m = ["#d95f02" if "vision" in m else ("#1b9e77" if "lm_" in m else "#7570b3") for m in m_names]
    ax1.scatter(m_rf, m_mae, c=colors_m, s=85, edgecolors="black", linewidths=0.7, zorder=4)
    offsets_m = {
        "vision_featurizer": (-0.12, 0.00055),
        "vision_fused": (0.04, -0.00005),
        "vision_projector": (-0.34, 0.00050),
        "lm_early": (0.04, 0.00030),
        "lm_mid": (0.05, -0.00015),
        "lm_late": (0.05, -0.00010),
        "action_queries": (0.05, -0.00025),
    }
    for m, x, y in zip(m_names, m_rf, m_mae):
        dx, dy = offsets_m.get(m, (0.03, 0.0002))
        ax1.annotate(m.replace("_", "\n" if m == "vision_projector" else " "), (x, y), xytext=(x + dx, y + dy), fontsize=7.5)
    ax1.set_title(f"(a) MergeVLA / OpenVLA-OFT (Pearson $r={m_r:.2f}$)", fontweight="bold")
    ax1.set_xlabel("Relative Frobenius Weight Drift (%)")
    ax1.set_ylabel("Single-Module Swap 6D MAE")
    ax1.set_xlim(0.0, 1.45)
    ax1.set_ylim(0.0, 0.0085)
    ax1.grid(True, linestyle="--", alpha=0.3)

    # Panel (b) SmolVLA
    vlm_pts = [r for r in s_rows if int(r["is_vlm"]) == 1]
    exp_pts = [r for r in s_rows if r["group"].startswith("lm_expert_layer_")]
    oth_pts = [r for r in s_rows if int(r["is_vlm"]) == 0 and not r["group"].startswith("lm_expert_layer_")]

    ax2.scatter(
        [float(r["mean_rel_F"]) * 100 for r in vlm_pts],
        [float(r["mae_6d"]) for r in vlm_pts],
        c="#1b9e77", marker="o", s=60, edgecolors="black", linewidths=0.6, label="VLM (Vision / Conn. / Text)", zorder=4
    )
    ax2.scatter(
        [float(r["mean_rel_F"]) * 100 for r in exp_pts],
        [float(r["mae_6d"]) for r in exp_pts],
        c="#d95f02", marker="s", s=55, edgecolors="black", linewidths=0.6, label="Flow-Matching lm_expert (0..15)", zorder=4
    )
    ax2.scatter(
        [float(r["mean_rel_F"]) * 100 for r in oth_pts],
        [float(r["mae_6d"]) for r in oth_pts],
        c="#7570b3", marker="^", s=75, edgecolors="black", linewidths=0.6, label="Projections & Time MLP", zorder=5
    )

    ann_map = {
        "vision_layers_0_5": (-0.28, 0.0022, "vision_layers_0_5"),
        "vision_layers_6_11": (0.05, -0.0012, "vision_layers_6_11"),
        "connector": (0.08, -0.0003, "connector"),
        "lm_expert_layer_4": (0.08, -0.0008, "exp_layer_4"),
        "lm_expert_layer_14": (-0.22, 0.0028, "exp_layer_14"),
        "lm_expert_layer_15": (0.14, 0.0020, "exp_layer_15"),
        "action_out_proj": (0.06, 0.0006, "action_out_proj"),
        "action_time_mlp": (-0.65, -0.0013, "action_time_mlp"),
    }
    for r in s_rows:
        g = r["group"]
        if g in ann_map:
            dx, dy, lbl = ann_map[g]
            x, y = float(r["mean_rel_F"]) * 100, float(r["mae_6d"])
            ax2.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=7.5,
                         arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    r_all = s_corr["all_modules"]["pearson_r_relF_vs_mae6d"]
    rho_exp = s_corr["expert_modules_only"]["spearman_rho_relF_vs_mae6d"]
    ax2.set_title(f"(b) SmolVLA (All $r={r_all:.2f}$, Expert $\\rho={rho_exp:.2f}$)", fontweight="bold")
    ax2.set_xlabel("Relative Frobenius Weight Drift (%)")
    ax2.set_ylabel("Single-Module Swap 6D MAE")
    ax2.set_xlim(-0.1, 2.65)
    ax2.set_ylim(-0.0005, 0.0168)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig1_cross_arch_drift_vs_mae")


def make_fig2():
    exp12_loto = load_json("exp12a_dense_cliff_and_loto.json")
    exp12_hold = load_json("exp12a_holdout_deep_sensitivity.json")
    exp13_loto = load_json("exp13_b_loto.json")
    exp13_hold = load_json("exp13_b_holdout_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))

    # Panel (a): Normalized action-head sharing depth sweep (VLM shared + fraction of action expert/head shared)
    m_cuts = [
        ("6_vlm_only", 0.0),
        ("head_0_15", 16.0 / 25.0),
        ("head_0_16", 17.0 / 25.0),
        ("head_0_17", 18.0 / 25.0),
        ("head_0_18", 19.0 / 25.0),
        ("head_0_19", 20.0 / 25.0),
        ("head_0_20", 21.0 / 25.0),
        ("head_0_21", 22.0 / 25.0),
        ("head_0_22", 23.0 / 25.0),
        ("head_0_23", 24.0 / 25.0),
        ("head_all", 1.0),
    ]
    mx = [x[1] * 100 for x in m_cuts]
    my = [exp12_loto["dev_summary"][c]["rate"] * 100 for c, _ in m_cuts]

    s_cuts = [
        ("vlm_only", 0.0),
        ("vlm_exp_0_3", 4.0 / 17.0),
        ("vlm_exp_0_7", 8.0 / 17.0),
        ("vlm_exp_0_11", 12.0 / 17.0),
        ("vlm_exp_0_13", 14.0 / 17.0),
        ("vlm_exp_0_15", 16.0 / 17.0),
        ("full_mean", 1.0),
    ]
    sx = [x[1] * 100 for x in s_cuts]
    sy = [exp13_loto["dev_sweep_summary"][c]["rate"] * 100 for c, _ in s_cuts]

    m_ind = exp12_loto["dev_summary"]["0_none"]["rate"] * 100
    s_ind = exp13_loto["dev_sweep_summary"]["independent"]["rate"] * 100

    ax1.axhline(m_ind, color="#1f77b4", linestyle=":", alpha=0.65, lw=1.2, label=f"MergeVLA Indep. ({m_ind:.1f}%)")
    ax1.axhline(s_ind, color="#d62728", linestyle=":", alpha=0.65, lw=1.2, label=f"SmolVLA Indep. ({s_ind:.1f}%)")
    ax1.plot(mx, my, "-o", color="#1f77b4", lw=2.1, ms=5.5, label="MergeVLA (Feedforward MLPResNet)")
    ax1.plot(sx, sy, "-s", color="#d62728", lw=2.1, ms=5.5, label="SmolVLA (Flow-Matching Expert)")

    ax1.scatter([80.0], [92.5], s=140, facecolors="none", edgecolors="#1f77b4", lw=2.0, zorder=6)
    ax1.annotate("MergeVLA Optimal\nHead0-19 (92.5%)", (80.0, 92.5), xytext=(36.0, 97.5),
                 fontsize=7.5, fontweight="bold", color="#1f77b4",
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0))

    ax1.scatter([0.0], [80.0], s=140, facecolors="none", edgecolors="#d62728", lw=2.0, zorder=6)
    ax1.annotate("SmolVLA Optimal\nVLM-Only (80.0%)", (0.0, 80.0), xytext=(8.0, 40.0),
                 fontsize=7.5, fontweight="bold", color="#d62728",
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0))

    ax1.set_title("(a) Action-Module Sharing Cliff vs. Erosion (Dev)", fontweight="bold")
    ax1.set_xlabel("Action-Head / Expert Modules Shared (% beyond VLM)")
    ax1.set_ylabel("Closed-Loop Dev Success (%)")
    ax1.set_xlim(-5, 105)
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel (b): 20-Seed Holdout Paired Bar + Wilson CIs + Storage
    m11_hold = load_json("exp11_holdout_summary.json")
    m_ind = m11_hold["methods"]["independent"]
    m_ind_rate = m_ind["rate"] * 100.0
    m_ind_lo = m_ind["ci_95"][0] * 100.0
    m_ind_hi = m_ind["ci_95"][1] * 100.0
    m_sel_rate = exp12_hold["candidates"]["head_0_19"]["rate"] * 100.0
    m_sel_lo = exp12_hold["candidates"]["head_0_19"]["wilson_95"][0] * 100.0
    m_sel_hi = exp12_hold["candidates"]["head_0_19"]["wilson_95"][1] * 100.0
    m_full_rate = exp12_loto["dev_summary"]["all_goal"]["rate"] * 100.0  # 0.0%

    s_ind_rate = exp13_hold["arms"]["independent"]["rate"] * 100.0
    s_ind_lo = exp13_hold["arms"]["independent"]["wilson_95"][0] * 100.0
    s_ind_hi = exp13_hold["arms"]["independent"]["wilson_95"][1] * 100.0

    s_sel_rate = exp13_hold["arms"]["vlm_only"]["rate"] * 100.0
    s_sel_lo = exp13_hold["arms"]["vlm_only"]["wilson_95"][0] * 100.0
    s_sel_hi = exp13_hold["arms"]["vlm_only"]["wilson_95"][1] * 100.0

    s_full_rate = exp13_hold["arms"]["full_mean"]["rate"] * 100.0
    s_full_lo = exp13_hold["arms"]["full_mean"]["wilson_95"][0] * 100.0
    s_full_hi = exp13_hold["arms"]["full_mean"]["wilson_95"][1] * 100.0

    x = np.arange(3)
    w = 0.34
    m_vals = [m_ind_rate, m_sel_rate, m_full_rate]
    m_err_lo = [m_ind_rate - m_ind_lo, m_sel_rate - m_sel_lo, 0.0]
    m_err_hi = [m_ind_hi - m_ind_rate, m_sel_hi - m_sel_rate, 0.0]

    s_vals = [s_ind_rate, s_sel_rate, s_full_rate]
    s_err_lo = [s_ind_rate - s_ind_lo, s_sel_rate - s_sel_lo, s_full_rate - s_full_lo]
    s_err_hi = [s_ind_hi - s_ind_rate, s_sel_hi - s_sel_rate, s_full_hi - s_full_rate]

    b1 = ax2.bar(x - w / 2, m_vals, w, yerr=[m_err_lo, m_err_hi], capsize=3.5,
                 color="#1f77b4", alpha=0.88, edgecolor="black", lw=0.7, label="MergeVLA (n=160 holdout)")
    b2 = ax2.bar(x + w / 2, s_vals, w, yerr=[s_err_lo, s_err_hi], capsize=3.5,
                 color="#d62728", alpha=0.88, edgecolor="black", lw=0.7, label="SmolVLA (n=80 holdout)")

    m_mem = ["10.53G", "2.78G\n(-74%)", "2.63G"]
    s_mem = ["3.35G", "1.40G\n(-58%)", "0.84G"]
    for idx_b, rect in enumerate(b1):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.03, h + m_err_hi[idx_b] + 2.0,
                 f"{h:.1f}%\n{m_mem[idx_b]}", ha="center", va="bottom", fontsize=6.8, color="#1f77b4", fontweight="bold")
    for idx_b, rect in enumerate(b2):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.03, h + s_err_hi[idx_b] + 2.0,
                 f"{h:.1f}%\n{s_mem[idx_b]}", ha="center", va="bottom", fontsize=6.8, color="#d62728", fontweight="bold")

    ax2.set_title("(b) 20-Seed Paired Holdout & 4-Task Storage", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Independent", "Selective-Best", "Full-Mean"])
    ax2.set_ylabel("Closed-Loop Holdout Success (%)")
    ax2.set_ylim(0, 122)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig2_cross_arch_cliff")


def make_fig3():
    exp12_srv = load_csv("exp12c_tallmasks_serving_benchmark.csv")
    exp12_scl = load_csv("exp12c_fleet_scaling.csv")
    exp13_srv = load_csv("exp13_c_serving.csv")
    exp13_scl = load_csv("exp13_c_scaling.csv")
    exp13_sum = load_json("exp13_c_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1))

    # Panel (a): Balanced Throughput across B=1..16
    bs = [1, 2, 4, 8, 16]
    def get_tps(rows, mode_name, col):
        mp = {int(r["batch_size"]): float(r[col]) for r in rows if r["mode"] == mode_name and r.get("traffic", "balanced") == "balanced"}
        return [mp[b] for b in bs]

    m_sel_tps = get_tps(exp12_srv, "selective_head_0_19_mixed", "throughput_e2e_chunks_s")
    m_ind_tps = get_tps(exp12_srv, "4_experts_resident_seq", "throughput_e2e_chunks_s")
    s_sel_tps = [float(r["throughput_chunks_s"]) for r in exp13_srv if r["mode"] == "selective_vlm_shared_mixed"]
    s_ind_tps = [float(r["throughput_chunks_s"]) for r in exp13_srv if r["mode"] == "independent_seq"]

    ax1.plot(bs, m_sel_tps, "-o", color="#1f77b4", lw=2.0, ms=5.5, label="MergeVLA Selective Mixed")
    ax1.plot(bs, m_ind_tps, "--o", color="#1f77b4", alpha=0.55, lw=1.6, ms=4.5, label="MergeVLA Ind-4 Seq")
    ax1.plot(bs, s_sel_tps, "-s", color="#d62728", lw=2.0, ms=5.5, label="SmolVLA VLM-Shared Mixed")
    ax1.plot(bs, s_ind_tps, "--s", color="#d62728", alpha=0.55, lw=1.6, ms=4.5, label="SmolVLA Ind-4 Seq")

    pf_ms = exp13_sum["b4_latency_breakdown_ms"]["vlm_prefill_mean_ms"]
    dn_ms = exp13_sum["b4_latency_breakdown_ms"]["expert_denoise_mean_ms"]
    pf_pct = exp13_sum["b4_latency_breakdown_ms"]["vlm_prefill_share"] * 100.0
    ax1.annotate(
        f"SmolVLA B=4 split:\nVLM prefill {pf_ms:.1f} ms ({pf_pct:.1f}%)\n10-step Expert {dn_ms:.1f} ms ({100-pf_pct:.1f}%)",
        xy=(4, s_sel_tps[2]), xytext=(5.8, 5.2),
        fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8f0", ec="#d62728", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
    )

    ax1.set_title("(a) Mixed-Task Serving Throughput (Balanced)", fontweight="bold")
    ax1.set_xlabel("Concurrent Batch Size B")
    ax1.set_ylabel("Throughput (action chunks / s)")
    ax1.set_xticks(bs)
    ax1.set_ylim(3, 51)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (b): K=1..32 Resident Policy Static VRAM Scaling
    ks_all = [1, 2, 4, 8, 16, 32]
    m_ind_k = [int(r["K"]) for r in exp12_scl if r["mode"] == "independent" and r["status"] == "ok"]
    m_ind_v = [float(r["static_alloc_gib"]) for r in exp12_scl if r["mode"] == "independent" and r["status"] == "ok"]
    m_sel_k = [int(r["K"]) for r in exp12_scl if r["mode"] == "selective_kstar" and r["status"] == "ok"]
    m_sel_v = [float(r["static_alloc_gib"]) for r in exp12_scl if r["mode"] == "selective_kstar" and r["status"] == "ok"]

    s_ind_k = [int(r["K"]) for r in exp13_scl if r["mode"] == "independent"]
    s_ind_v = [float(r["static_alloc_gib"]) for r in exp13_scl if r["mode"] == "independent"]
    s_sel_k = [int(r["K"]) for r in exp13_scl if r["mode"] == "selective_vlm_shared"]
    s_sel_v = [float(r["static_alloc_gib"]) for r in exp13_scl if r["mode"] == "selective_vlm_shared"]

    ax2.plot(m_ind_k, m_ind_v, "--o", color="#1f77b4", alpha=0.6, lw=1.7, ms=5, label="MergeVLA Indep. (OOM @ K=16)")
    ax2.plot(m_sel_k, m_sel_v, "-o", color="#1f77b4", lw=2.1, ms=5.5, label="MergeVLA Selective (4.20 GiB @ K=32)")
    ax2.plot(s_ind_k, s_ind_v, "--s", color="#d62728", alpha=0.6, lw=1.7, ms=5, label="SmolVLA Indep. (27.46 GiB @ K=32)")
    ax2.plot(s_sel_k, s_sel_v, "-s", color="#d62728", lw=2.1, ms=5.5, label="SmolVLA Selective (6.81 GiB @ K=32)")

    ax2.scatter([16], [24.0], marker="X", s=95, color="#1f77b4", zorder=6)
    ax2.annotate("Indep. OOM\nat K=16", (16, 24.0), xytext=(17.6, 21.5), fontsize=7.3, color="#1f77b4", fontweight="bold")
    ax2.annotate("-75.2% VRAM\n@ K=32", (32, s_sel_v[-1]), xytext=(21.5, 10.5), fontsize=7.5, color="#d62728", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    ax2.set_title("(b) Single-GPU Resident Fleet Scaling (K=1..32)", fontweight="bold")
    ax2.set_xlabel("Number of Resident Policies K")
    ax2.set_ylabel("Static Allocated VRAM (GiB, bf16)")
    ax2.set_xticks(ks_all)
    ax2.set_ylim(0, 38)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig3_cross_arch_serving_pareto")


def make_fig4():
    tasks = [
        ("T1", "Open middle drawer"),
        ("T2", "Push plate to stove"),
        ("T3", "Put bowl on plate"),
        ("T4", "Put bottle on rack"),
    ]
    phases = [("start", "Start"), ("mid", "Mid-Grasp / Transport"), ("end", "Task Complete")]
    fig, axes = plt.subplots(4, 3, figsize=(8.2, 8.8))
    frames_dir = os.path.join(DATA_DIR, "frames")
    for r, (tl, tname) in enumerate(tasks):
        for c, (ph, pname) in enumerate(phases):
            ax = axes[r, c]
            img = Image.open(os.path.join(frames_dir, f"{tl}_{ph}.png"))
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.8)
            if r == 0:
                ax.set_title(pname, fontsize=9.5, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(f"{tl}\n{tname}", fontsize=8.5, fontweight="bold", labelpad=6)
    fig.suptitle("SmolVLA Selective (VLM-Shared) Paired Holdout Rollouts (LIBERO-Goal T1–T4)", fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, "fig4_smolvla_rollout_mosaic")


def make_tables():
    exp12_loto = load_json("exp12a_dense_cliff_and_loto.json")
    exp12_hold = load_json("exp12a_holdout_deep_sensitivity.json")
    exp12_srv = load_csv("exp12c_tallmasks_serving_benchmark.csv")
    exp12_scl = load_csv("exp12c_fleet_scaling.csv")
    exp12_m11 = load_json("exp11_holdout_summary.json")

    exp13_a = load_json("exp13_a_summary.json")
    exp13_zs = load_json("exp13_0_zeroshot.json")
    exp13_corr = load_json("exp13_b_corr.json")
    exp13_loto = load_json("exp13_b_loto.json")
    exp13_hold = load_json("exp13_b_holdout_summary.json")
    exp13_srv = load_csv("exp13_c_serving.csv")
    exp13_scl = load_csv("exp13_c_scaling.csv")
    exp13_onb = load_json("exp13_c_onboarding.json")
    exp13_c = load_json("exp13_c_summary.json")

    m_ind_rate = exp12_m11["methods"]["independent"]["rate"] * 100.0
    m_sel_rate = exp12_hold["candidates"]["head_0_19"]["rate"] * 100.0
    m_k32 = [float(r["static_alloc_gib"]) for r in exp12_scl if r["mode"] == "selective_kstar" and int(r["K"]) == 32][0]
    m_b4_sel = [r for r in exp12_srv if r["mode"] == "selective_head_0_19_mixed" and r["traffic"] == "balanced" and int(r["batch_size"]) == 4][0]
    m_b4_ind = [r for r in exp12_srv if r["mode"] == "4_experts_resident_seq" and r["traffic"] == "balanced" and int(r["batch_size"]) == 4][0]

    s_ind_rate = exp13_hold["arms"]["independent"]["rate"] * 100.0
    s_sel_rate = exp13_hold["arms"]["vlm_only"]["rate"] * 100.0
    s_full_rate = exp13_hold["arms"]["full_mean"]["rate"] * 100.0
    s_b4_sel = [r for r in exp13_srv if r["mode"] == "selective_vlm_shared_mixed" and int(r["batch_size"]) == 4][0]
    s_b4_ind = [r for r in exp13_srv if r["mode"] == "independent_seq" and int(r["batch_size"]) == 4][0]
    s_k32_sel = [float(r["static_alloc_gib"]) for r in exp13_scl if r["mode"] == "selective_vlm_shared" and int(r["K"]) == 32][0]
    s_k32_ind = [float(r["static_alloc_gib"]) for r in exp13_scl if r["mode"] == "independent" and int(r["K"]) == 32][0]

    # Table 1: Cross-Architecture Summary
    t1 = r"""\begin{tabular}{lcc}
\hline
\textbf{Architectural Property / Result} & \textbf{MergeVLA (OpenVLA-OFT)} & \textbf{SmolVLA (Control)} \\
\hline
VLM Backbone & Qwen2.5-0.5B + SigLIP/DINOv2 & SmolVLM2-500M (12V + 16T) \\
Action Head Architecture & 24-block MLPResNet (L1, 1-step) & 16-layer Cross-Attn Flow Expert (10 Euler) \\
Total Parameters (per expert) & 1.41B (2.63 GiB bf16) & 450.0M (0.84 GiB bf16) \\
Drift vs. Sensitivity Correlation & $r = -0.15$ (decoupled) & All $r = %.2f$; Expert $\rho = %.2f$ \\
Lossless Shared Boundary & VLM + MLP Blocks 0--19 & Full VLM (Vision + Conn. + Text) \\
Per-Task Private Footprint & 50.6 MiB (3.6\%%) & 190.5 MiB (22.2\%%) \\
4-Task Static Storage (Ind $\to$ Sel) & 10.53 $\to$ 2.78 GiB ($-$73.6\%%) & 3.35 $\to$ 1.40 GiB ($-$58.4\%%) \\
Holdout Success (Ind $\to$ Sel) & %.2f\%% $\to$ %.2f\%% ($+$%.2f pp) & %.2f\%% $\to$ %.2f\%% ($+$%.2f pp) \\
Full-Mean Merging Failure & 0.00\%% (abrupt terminal cliff) & %.2f\%% (gradual expert erosion) \\
$B=4$ Mixed Throughput (vs. Ind-Seq) & %.2f vs. %.2f c/s ($%.2f\times$) & %.2f vs. %.2f c/s ($%.2f\times$) \\
$K=32$ Resident Static VRAM (bf16) & %.2f GiB (Ind OOM @ $K=16$) & %.2f vs. %.2f GiB ($-$75.2\%%) \\
\hline
\end{tabular}
""" % (
        exp13_corr["all_modules"]["pearson_r_relF_vs_mae6d"],
        exp13_corr["expert_modules_only"]["spearman_rho_relF_vs_mae6d"],
        m_ind_rate, m_sel_rate, m_sel_rate - m_ind_rate,
        s_ind_rate, s_sel_rate, s_sel_rate - s_ind_rate,
        s_full_rate,
        float(m_b4_sel["throughput_e2e_chunks_s"]), float(m_b4_ind["throughput_e2e_chunks_s"]),
        float(m_b4_sel["throughput_e2e_chunks_s"]) / float(m_b4_ind["throughput_e2e_chunks_s"]),
        float(s_b4_sel["throughput_chunks_s"]), float(s_b4_ind["throughput_chunks_s"]),
        float(s_b4_sel["throughput_chunks_s"]) / float(s_b4_ind["throughput_chunks_s"]),
        m_k32, s_k32_sel, s_k32_ind,
    )
    with open(os.path.join(TAB_DIR, "tab1_cross_arch_summary.tex"), "w", encoding="utf-8") as f:
        f.write(t1)

    # Table 2: SmolVLA Holdout Detailed Breakdown
    zs_map = {x["task_label"]: f"{x['successes']}/{x['episodes']}" for x in exp13_zs["zeroshot_dev"]}
    dev_ind = exp13_a["tasks"]
    arms = exp13_hold["arms"]
    t2_lines = [
        r"\begin{tabular}{lccccc|c|c}",
        r"\hline",
        r"\textbf{SmolVLA Policy Arm} & \textbf{T1} & \textbf{T2} & \textbf{T3} & \textbf{T4} & \textbf{Total} & \textbf{Wilson 95\% CI} & \textbf{4-Task GiB} \\",
        r"\hline",
    ]
    for arm_key, arm_lbl in [
        ("independent", "Independent Specialists"),
        ("vlm_only", "Selective (VLM-Shared)"),
        ("full_mean", "Full-Mean (All Shared)"),
    ]:
        a = arms[arm_key]
        ts = a["tasks"]
        ci = a["wilson_95"]
        t2_lines.append(
            f"{arm_lbl} & {ts['T1']['successes']}/20 & {ts['T2']['successes']}/20 & "
            f"{ts['T3']['successes']}/20 & {ts['T4']['successes']}/20 & "
            f"{a['successes']}/{a['n']} ({a['rate']*100:.2f}\\%) & "
            f"[{ci[0]*100:.1f}, {ci[1]*100:.1f}]\\% & {a['fleet4_gib_bf16']:.2f} \\\\"
        )
    t2_lines.extend([r"\hline", r"\end{tabular}"])
    with open(os.path.join(TAB_DIR, "tab2_smolvla_holdout.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t2_lines) + "\n")

    # Table 3: SmolVLA Serving & Onboarding Summary
    t3_lines = [
        r"\begin{tabular}{lccccc}",
        r"\hline",
        r"\textbf{Serving Mode} & \textbf{Batch $B$} & \textbf{Chunks/s} & \textbf{P50 (ms)} & \textbf{P95 (ms)} & \textbf{Peak VRAM (GiB)} \\",
        r"\hline",
    ]
    for b in [1, 4, 8, 16]:
        rs = [r for r in exp13_srv if r["mode"] == "selective_vlm_shared_mixed" and int(r["batch_size"]) == b][0]
        ri = [r for r in exp13_srv if r["mode"] == "independent_seq" and int(r["batch_size"]) == b][0]
        t3_lines.append(
            f"Indep-4 Sequential & {b} & {float(ri['throughput_chunks_s']):.2f} & {float(ri['p50_ms']):.1f} & {float(ri['p95_ms']):.1f} & {float(ri['peak_vram_gib']):.2f} \\\\"
        )
        t3_lines.append(
            f"VLM-Shared Mixed & {b} & {float(rs['throughput_chunks_s']):.2f} & {float(rs['p50_ms']):.1f} & {float(rs['p95_ms']):.1f} & {float(rs['peak_vram_gib']):.2f} \\\\"
        )
    t3_lines.extend([
        r"\hline",
        f"\\multicolumn{{6}}{{l}}{{B=4 Latency Split: VLM Prefill {exp13_c['b4_latency_breakdown_ms']['vlm_prefill_mean_ms']:.2f} ms ({exp13_c['b4_latency_breakdown_ms']['vlm_prefill_share']*100:.1f}\\%); 10-Step Expert {exp13_c['b4_latency_breakdown_ms']['expert_denoise_mean_ms']:.2f} ms ({(1-exp13_c['b4_latency_breakdown_ms']['vlm_prefill_share'])*100:.1f}\\%)}} \\\\",
        f"\\multicolumn{{6}}{{l}}{{Live 5th-Policy Onboarding: Reg {exp13_onb['register_only_ms']:.1f} ms; First-Chunk {exp13_onb['register_to_first_service_ms']:.1f} ms; Drops: {exp13_onb['dropped_requests']}}} \\\\",
        r"\hline",
        r"\end{tabular}",
    ])
    with open(os.path.join(TAB_DIR, "tab3_cross_arch_serving.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t3_lines) + "\n")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_tables()
    print("Generated all 4 figures and 3 tables cleanly.")
