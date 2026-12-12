"""Resolve four frozen checkpoints only if each passes the declared gate."""
import csv
import json
from pathlib import Path
import sys

LAYOUTS = ("moving_table", "fixed_table")
ROOT = Path(".")
MANIFEST = json.loads((ROOT / "cross_station_seeds.json").read_text())
THRESHOLD = MANIFEST["qualification_threshold_per_layout"]


def results(task, seed_start):
    paths = [ROOT / f"gate-{seed_start}" / f"T{task}-{layout}.csv" for layout in LAYOUTS]
    counts = []
    expected = set(range(seed_start, seed_start + 20))
    for path, layout in zip(paths, LAYOUTS):
        if not path.is_file():
            return None
        with path.open(newline="") as stream:
            reader = list(csv.DictReader(stream))
        if len(reader) < 20:
            return None
        assert len(reader) == 20
        assert {int(row["reset_seed"]) for row in reader} == expected
        assert all(row["layout"] == layout and int(row["task"]) == int(row["station"]) == task
                   and row["mode"] == "specialist" and not row["state_index"]
                   and row["success"] in ("0", "1") for row in reader)
        hashes = {row["rendered_state_sha256"] for row in reader}
        assert len(hashes) == 20 and all(len(digest) == 64 for digest in hashes)
        counts.append(sum(int(row["success"]) for row in reader))
    return counts


selection = {}
for task in range(1, 5):
    key = f"T{task}"
    new_seed = MANIFEST["new_gate_seed_starts"][key]
    alternate = Path("alternate-expert" if task == 3 else "repaired-experts") / key
    candidates = [
        (alternate, new_seed),
        (Path("experts/dual") / key, MANIFEST["baseline_gate_seed_start"]),
    ]
    if task == 4:
        candidates.insert(0, (Path("aligned-experts/T4"), 63470))
    if task in (1, 4):
        candidates.insert(0, (Path("phase-experts") / key, {1: 63610, 4: 63670}[task]))
    for path, seed in candidates:
        observed = results(task, seed)
        print(key, path, seed, "pending" if observed is None else observed, flush=True)
        if observed is not None and min(observed) >= THRESHOLD:
            assert (path / "model.safetensors").is_file()
            selection[key] = dict(checkpoint=str(path.resolve()), gate_seed_start=seed,
                                  moving_table=observed[0], fixed_table=observed[1])
            break
if len(selection) != 4:
    print("Formal test seed list remains sealed. Both layouts must pass for all four tasks.", flush=True)
    sys.exit(2)
with Path("qualified-models.json").open("x") as file:
    json.dump(selection, file, indent=2)
