"""Plot measured T4 fixed-table development failure traces."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    archive = Path(__file__).resolve().parents[2]
    data = archive / "03_实验数据/home-acceptance-v7/T4/development-failures"
    figure, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, layout="constrained")
    for path in sorted(data.glob("seed-*.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        steps = [int(row["step"]) for row in rows]
        assert steps == list(range(300)), path
        label = path.stem.removeprefix("seed-")
        for key, axis in zip(("gap_m", "lift_m"), axes):
            axis.plot(steps, [100 * float(row[key]) for row in rows], label=label, linewidth=1.4)
            axis.grid(axis="y", color="#e6e9eb")
    axes[0].set_ylabel("Gripper to bottle neck [cm]")
    axes[1].set_ylabel("Bottle lift [cm]")
    axes[1].set_xlabel("Policy step")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, title="Development seed", loc="outside lower center", ncols=6,
                  frameon=False)
    figure.suptitle("T4 fixed-table failures after native-trajectory training")
    figure.savefig(archive / "02_图片与回放/T4固定桌六个开发失败回合.png", dpi=220)


if __name__ == "__main__":
    main()
