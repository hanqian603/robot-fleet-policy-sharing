"""Plot measured approach distance and bottle lift from the paired T4 trace."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    archive = Path(__file__).resolve().parents[2]
    folder = archive / "03_实验数据" / "home-acceptance-v5" / "trace"
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.1), sharex=True, layout="constrained")
    for layout, label, color in (("moving_table", "Arm and table move", "#366784"),
                                  ("fixed_table", "Arm moves, table fixed", "#aa6a40")):
        with (folder / f"{layout}-65441.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        steps = [int(row["step"]) for row in rows]
        assert steps == list(range(len(rows)))
        for field, axis in zip(("gap", "lift"), axes):
            axis.plot(steps, [100 * float(row[field]) for row in rows], color=color, label=label)
            axis.grid(axis="y", color="#e5e8eb")
        first_close = next((int(row["step"]) for row in rows if float(row["sim_grip"]) > 0), None)
        if first_close is not None:
            for axis in axes:
                axis.axvline(first_close, linestyle=":", linewidth=1, color=color)
    axes[0].set_ylabel("Gripper to bottle neck [cm]")
    axes[1].set_ylabel("Bottle lift [cm]")
    axes[1].set_xlabel("Policy step")
    axes[0].legend(loc="upper right", frameon=False)
    fig.suptitle("T4 policy trace for reset seed 65441")
    fig.savefig(archive / "02_图片与回放" / "T4同种子接近和起提轨迹.png", dpi=220)


if __name__ == "__main__":
    main()
