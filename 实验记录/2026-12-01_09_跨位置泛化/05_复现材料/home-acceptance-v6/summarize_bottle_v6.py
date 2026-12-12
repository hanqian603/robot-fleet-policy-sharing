"""Verify actual T4 screening rows and plot the fixed-table distance traces."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    archive = Path(__file__).resolve().parents[2]
    output = archive / "03_实验数据" / "home-acceptance-v6" / "T4"
    rows = []
    baseline = {}
    for screen in sorted(output.glob("*/head-*/screen")):
        counts = []
        for layout in ("moving_table", "fixed_table"):
            episodes = read(screen / f"T4-{layout}.csv")
            assert [int(row["seed"]) for row in episodes] == list(range(65440, 65446))
            hashes = [row["rendered_state_sha256"] for row in episodes]
            assert hashes == baseline.setdefault(layout, hashes)
            assert all(row["success"] in ("0", "1") for row in episodes)
            counts.append(sum(int(row["success"]) for row in episodes))
        receipt = json.loads((screen.parent / "outcome.json").read_text())
        assert counts == [receipt["screen"][layout] for layout in ("moving_table", "fixed_table")]
        rows.append((screen.parent.parent.name, receipt["step"], *counts, 6))
    with (output / "screening-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("training", "step", "moving_successes", "fixed_successes", "trials_per_layout"))
        writer.writerows(rows)

    fig, axis = plt.subplots(figsize=(8.1, 4), layout="constrained")
    for key, label, color in (("original", "Original checkpoint", "#767676"),
                              ("two-block", "Last two blocks, 400 updates", "#366784"),
                              ("eight-block", "Last eight blocks, 720 updates", "#aa6a40")):
        episodes = read(output / f"trace-{key}-65441.csv")
        steps = [int(row["step"]) for row in episodes]
        assert steps == list(range(300))
        axis.plot(steps, [100 * float(row["gap_m"]) for row in episodes], label=label, color=color)
    axis.set(title="Fixed-table T4, development seed 65441", xlabel="Policy step", ylabel="Gripper to bottle neck [cm]")
    axis.grid(axis="y", color="#e5e8eb")
    axis.legend(frameon=False)
    fig.savefig(archive / "02_图片与回放" / "T4动作层重训接近距离.png", dpi=220)
    print(f"Verified {len(rows)} paired T4 checkpoint screens and three simulator traces.")


if __name__ == "__main__":
    main()
