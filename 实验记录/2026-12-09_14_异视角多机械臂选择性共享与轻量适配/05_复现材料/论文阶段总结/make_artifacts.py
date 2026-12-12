"""Rebuild the Exp 14 paper figures, optionally limiting output to A/B."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
RAW = BASE / "06_原始归档"
RES = RAW / "results"
FRM = RAW / "frames"
FIG = BASE / "02_图片与回放" / "数据图"
FIG.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.spines.left":False, "axes.spines.bottom":False,
                     "axes.axisbelow":True, "xtick.major.size":0, "ytick.major.size":0,
                     "axes.titleweight":"bold", "axes.titlesize":9, "axes.titlepad":10,
                     "axes.labelcolor":"#233747", "text.color":"#162c3c", "pdf.fonttype":42})
ink, blue, green, orange, muted = "#18334c", "#365f9a", "#007968", "#b54a26", "#a3b7c7"


def load(name):
    return json.loads((RES / f"exp14_{name}.json").read_text(encoding="utf8"))


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    for suffix in ("pdf", "png"):
        path = FIG / f"{stem}.{suffix}"
        fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=0.04, metadata={"Creator":"MergeVLA"})
        if suffix == "pdf":
            (HERE / path.name).write_bytes(path.read_bytes())
    plt.close(fig)


def boundary():
    a = load("a_summary")
    dual = [p for p in a["poses"] if not p["ext_only"]]
    selected = {p["pose"]: p["view_id"] for p in a["selected_views"]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 1.98), gridspec_kw={"width_ratios":[1.6, 1], "wspace":0.40})
    xs = np.arange(len(dual))
    ax.bar(xs, [p["rate"]*100 for p in dual], width=.74, color=[
        green if p["pose"] in selected else ink if i == 0 else muted for i,p in enumerate(dual)])
    for x,p in enumerate(dual):
        if p["pose"] in selected:
            ax.text(x, p["rate"]*100+3, selected[p["pose"]], ha="center", color=green, weight="bold")
    def label(p):
        y, pitch = int(p["yaw_deg"]), int(p["pitch_deg"])
        return f"{y:+d}" + (f"/{pitch:+d}" if pitch else "") if y else "Base"
    ax.set_xticks(xs, [label(p) for p in dual], rotation=48, ha="right", fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_yticks([0,25,50,75,100])
    ax.set_ylabel("Success (%)")
    ax.grid(axis="y", color="#e0e9ee")
    ax.set_title("A    Camera yaw and pitch (degrees)", loc="left")
    audit = csv_rows(RES / "exp14_b1_module_audit.csv")
    names = {"head_20_23":"Blocks 20–23", "vision_fused":"Fused vision", "head_ln2_fc2":"Output layers",
             "lm_late":"Late LM", "lm_mid":"Middle LM", "lm_early":"Early LM",
             "vision_projector":"Visual proj.", "vision_featurizer":"Vision encoder"}
    top = sorted(audit, key=lambda r: -float(r["swap_base_mae6d"]))[:6]
    vals = [float(r["swap_base_mae6d"]) for r in top]
    bx.barh(range(6), vals, height=.65, color=[orange]+[blue]*5)
    for i,v in enumerate(vals):
        bx.text(v+.0005, i, f"{v:.4f}", ha="left", va="center", fontsize=7)
    bx.set_yticks(range(6), [names[r["module"]] for r in top], fontsize=7)
    bx.invert_yaxis()
    bx.set_xlim(0,.036)
    bx.set_xticks([0,.01,.02,.03],["0",".01",".02",".03"])
    bx.grid(axis="x", color="#e0e9ee")
    bx.set_title("B    Module swap  /  MAE", loc="left")
    save(fig, "fig1_boundary_probe_audit")


def holdout():
    stats = load("b2_holdout_summary")["holdout_summary"]
    keys = ["zero_shot","fullft_sel_vlm","fullft_view_sel","light_vislora_proj_headtail",
            "light_proj_headtail","fullft_indep"]
    labels = ["Unadapted Goal","Shared VLM","Private vision","Adapter + vision LoRA","Frozen-trunk adapter","Independent expert"]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(5.66,1.85), sharey=True, gridspec_kw={"width_ratios":[1,1.65],"wspace":.12})
    vals = np.array([[stats[k]["per_task_out_of_20"][f"T{i}"] for i in range(1,5)] for k in keys])
    ax.imshow(vals, cmap="Blues", vmin=0, vmax=23, aspect="auto")
    for i,j in np.ndindex(vals.shape):
        ax.text(j,i,str(vals[i,j]),ha="center",va="center",color="white" if vals[i,j]>=14 else ink)
    ax.set_yticks(range(len(keys)), labels)
    ax.set_xticks(range(4), [f"T{i}/V{i}" for i in range(1,5)], fontsize=7)
    ax.set_title("A    Successes out of 20", loc="left")
    bx.tick_params(labelleft=False)
    for i,k in enumerate(keys):
        s = stats[k]
        lo,hi = s["ci95"]
        col = green if k == "light_proj_headtail" else blue if k=="fullft_indep" else ink
        bx.plot([lo*100,hi*100],[i,i],c=col,lw=1.5)
        bx.scatter(s["rate"]*100,i,c=col,s=27,zorder=3)
        bx.text(101,i,f"{s['successes']}/80",va="center",color=col,weight="bold")
    bx.set_xlim(0,119)
    bx.set_xticks([0,25,50,75,100])
    bx.grid(axis="x",color="#dbe4eb")
    bx.set_title("B    Pooled success (%)  /  95% Wilson interval",loc="left")
    save(fig,"fig2_holdout_efficiency")


def mosaic():
    fig,axs = plt.subplots(3,4,figsize=(3.15,2.36),gridspec_kw={"hspace":.045,"wspace":.045})
    for i,v in enumerate(load("a_selected_views")):
        t = f"T{i+1}"
        paths = [f"pose_{v['pose']}.png",f"holdout_zero_shot_{t}_end.png",f"holdout_light_proj_headtail_{t}_end.png"]
        for j,name in enumerate(paths):
            ax=axs[j,i]
            ax.imshow(np.asarray(Image.open(FRM/name)))
            ax.set_xticks([])
            ax.set_yticks([])
            if j==0:
                ax.set_title(f"{t} / V{i+1}",pad=4,fontsize=7)
            if i==0:
                ax.set_ylabel(["View","Goal","Adapter"][j],fontsize=7)
    save(fig,"fig4_multiview_mosaic")


def systems():
    srv = csv_rows(RES/"exp14_c_serving.csv")
    scale = csv_rows(BASE/"03_实验数据"/"scaling_verified.csv")
    assert len(scale)==18 and all(r["status"] in {"ok","oom"} for r in scale)
    fig,axes = plt.subplots(1,3,figsize=(7.03,1.94),gridspec_kw={"wspace":.28})
    fmt = [("independent_fullft","Independent",blue,"s"),("fullft_view_selective","Private vision",orange,"^"),
           ("multiview_selective","Frozen-trunk adapter",green,"o")]
    for i,(ax,key,title) in enumerate(zip(axes,["throughput_e2e_chunks_s","e2e_p95_ms","peak_alloc_gib"],
            ["A    Action chunks/s","B    Batch p95 (ms)","C    Peak allocation (GiB)"])):
        x = "batch_size" if i<2 else "K"
        for mode,lbl,col,marker in fmt:
            rr = sorted([r for r in (srv if i<2 else scale) if r["mode"].startswith(mode)],key=lambda r:int(r[x]))
            ok = [r for r in rr if r.get("status","ok")=="ok"]
            ax.plot([int(r[x]) for r in ok],[float(r[key]) for r in ok],marker=marker,ms=4,
                    c=col,lw=1.45, label=lbl)
            for r in rr:
                if r.get("status")=="oom":
                    ax.scatter(int(r[x]),46 if col==blue else 40,c=col,marker="x",s=26)
        ax.set_xscale("log",base=2)
        ticks = [1,2,4,8,16] + ([32] if i==2 else [])
        ax.set_xticks(ticks,list(map(str,ticks)))
        ax.set_ylim([(15,29),(0,820),(0,50)][i])
        ax.set_xlabel("Batch size B" if i<2 else "Resident policies K")
        ax.set_title(title,loc="left")
        ax.grid(axis="y",color="#e0e9ee")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.09),frameon=False)
    save(fig,"fig3_serving_scaling_fleet")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ab-only", action="store_true", help="Render A/B without any C files")
    args=parser.parse_args()
    boundary()
    holdout()
    mosaic()
    if not args.ab_only:
        systems()
