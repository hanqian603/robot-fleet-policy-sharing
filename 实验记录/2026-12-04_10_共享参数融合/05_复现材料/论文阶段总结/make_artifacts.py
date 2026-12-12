"""Build the report figure and tables from recorded simulator results."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
METHODS = {
    "baseline": ("Original experts", "#22527B"),
    "frozen": ("Frozen backbone", "#00827B"),
    "joint": ("Joint LoRA", "#BB592A"),
}
TASKS = ("T1", "T2", "T3", "T4")
LAYOUTS = ("moving_table", "fixed_table")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    home = read_csv(DATA / "home-comparison.csv")
    by_cell = {
        (row["method"], row["task"], row["layout"]): (
            int(row["successes"]), int(row["trials"])
        )
        for row in home
    }
    expected = {(method, task, layout) for method in METHODS for task in TASKS for layout in LAYOUTS}
    if len(home) != len(expected) or set(by_cell) != expected:
        raise ValueError("Incorrect home-station coverage")
    if any(trials != 20 or not 0 <= wins <= trials for wins, trials in by_cell.values()):
        raise ValueError("Incorrect home-station trial counts")

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.44, 1.62))
    fig.subplots_adjust(left=0.139, right=0.99, bottom=0.15, top=0.81)
    table = [r"\begin{tabular}{lrr}", r"\hline",
             r"Expert set & Exact agreement & Successes \\", r"\hline"]
    for index, (method, (label, color)) in enumerate(METHODS.items()):
        counts = [sum(by_cell[method, task, layout][0] for layout in LAYOUTS) for task in TASKS]
        bars = ax.bar([slot + (index - 1) * 0.25 for slot in range(len(TASKS))],
                      counts, 0.22, color=color, label=label, zorder=3)
        ax.bar_label(bars, padding=2, fontsize=7)
        sharing = json.loads((DATA / f"{method}-parameter-sharing.json").read_text(encoding="utf-8"))
        modules = [sharing[module] for module in ("backbone", "action_head")]
        equal = sum(module["equal_across_all"] for module in modules)
        measured = sum(module["parameters"] for module in modules)
        table.append(f"{label} & {equal / measured:.2%}".replace("%", r"\%") +
                     f" & {sum(counts)}/{sum(by_cell[method, task, layout][1] for task in TASKS for layout in LAYOUTS)} " + r"\\")
    table.extend([r"\hline", r"\end{tabular}"])
    (ROOT / "home_results.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    ax.set_xticks(range(len(TASKS)), TASKS)
    ax.set_yticks(range(0, 41, 10))
    ax.set_ylim(0, 46)
    ax.set_ylabel("Successful trials")
    ax.grid(axis="y", alpha=0.22)
    ax.tick_params(axis="both", length=0)
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="upper center", fontsize=7,
               frameon=False, columnspacing=1.05, handlelength=1.15)
    fig.savefig(ROOT / "home_success.pdf")
    fig.savefig(ROOT / "home_success.png", dpi=400)
    plt.close(fig)

    conditions = {}
    for method in ("frozen", "joint"):
        smoke = read_csv(DATA / f"{method}-fusion-smoke.csv")
        scenes = {(row["task"], row["layout"], row["reset_seed"], row["initial_state_sha256"])
                  for row in smoke}
        if (len(smoke) != 8 or {(row["task"], row["layout"]) for row in smoke}
                != {(task, layout) for task in TASKS for layout in LAYOUTS}
                or any(row["success"] not in ("0", "1") for row in smoke)):
            raise ValueError(f"Incorrect development coverage for {method}")
        conditions[method] = (scenes, sum(int(row["success"]) for row in smoke))
    if conditions["frozen"][0] != conditions["joint"][0]:
        raise ValueError("Development initial states do not match")
    (ROOT / "fusion_results.tex").write_text(
        f'{conditions["frozen"][1]}/8 (frozen) and {conditions["joint"][1]}/8 (joint) '
        "on a separate set of eight paired development trials\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
