"""Compare early H8 labels against the existing failed and successful T4 traces."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np


def rounded(x):
    return np.asarray(x).round(4).tolist()


def write(**fields):
    print(json.dumps(fields), flush=True)


for source in ("repair-data-T4/moving_table/T4", "home-acceptance-v5/T4/full-demos/fixed_table/T4",
               "home-acceptance-v5/T4/native-demos/fixed_table/T4",
               "home-acceptance-v6/T4/full/moving_table/T4"):
    paths = sorted(Path(source).glob("*.h5"))
    labels = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            labels.append(handle["action"][:32])
    if not labels:
        continue
    labels = np.stack(labels)
    for step0, step1 in ((0, 1), (0, 8), (8, 16), (16, 24), (24, 32)):
        block = labels[:, step0:step1].mean(axis=1)
        write(source=source, n=len(block), steps=[step0, step1], mean=rounded(block.mean(axis=0)),
              median=rounded(np.median(block, axis=0)),
              y_positive_episodes=int((block[:, 1] > 0).sum()),
              y_quantiles=rounded(np.quantile(block[:, 1], [.1, .5, .9])))

stats = json.loads(Path("repaired-experts/T4/dataset_statistics.json").read_text())["T4"]["proprio"]
low, high = (np.asarray(stats[key]) for key in ("q01", "q99"))
root = Path("home-acceptance-v6/diagnostic")
for path in sorted(Path("home-acceptance-v5/trace").glob("*.csv")):
    assert path.stem in ("fixed_table-65206", "fixed_table-65441", "moving_table-65441")
    with path.open(newline="") as inp:
        trace = list(csv.DictReader(inp))
    actions = np.array([[float(row[key]) for key in ("x", "y", "z", "rx", "ry", "rz", "sim_grip")]
                        for row in trace])
    gaps = np.array([float(row["gap"]) for row in trace])
    states = np.load(root / f"{path.stem}-proprio.npy")
    first_clipped = [(int(indices[0]) if (indices := np.flatnonzero(c)).size else None)
                   for c in ((states < low) | (states > high)).T]
    write(source=path.stem, first_clipped=first_clipped, trace_chunk_length=np.max(
        [int(row["chunk_index"]) for row in trace]).item() + 1,
        first_8_mean=rounded(actions[:8].mean(axis=0)), first_32_mean=rounded(actions[:32].mean(axis=0)),
        gap_cm=rounded(gaps[[0, 8, 16, 24, 32, 64, int(gaps.argmin())]] * 100))
