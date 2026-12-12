"""Record successful native-policy demonstrations at each expert's home station."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copy2
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from collect_home_demos import goal_demonstration
from qualify_experts import public_policy
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def stage_source(checkpoint, hashes, view):
    for name, expected in hashes.items():
        if digest(checkpoint / name) != expected:
            raise ValueError(f"Source differs from its qualification hash: {checkpoint / name}")
    view.mkdir(parents=True, exist_ok=True)
    for path in checkpoint.iterdir():
        target = view / path.name
        if not path.is_file() or ".back." in path.name or target.exists():
            continue
        if path.suffix in {".pt", ".safetensors", ".bin"}:
            target.symlink_to(path.resolve(strict=True))
        else:
            copy2(path, target)
    for name, expected in hashes.items():
        if digest(view / name) != expected:
            raise ValueError(f"Staged source differs from its qualification hash: {view / name}")


def commit_episode(path, rows, attrs):
    temporary = path.with_name(f"{path.name}.{os.getpid()}.pending")
    with h5py.File(temporary, "x") as file:
        for col, name in enumerate(("front", "wrist", "proprio", "action")):
            file.create_dataset(name, data=np.stack([row[col] for row in rows]), compression="lzf")
        file.attrs.update(attrs)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(1, 5))
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.count <= 80:
        parser.error("Each cell must request between one and 80 successful episodes")
    output = Path(__file__).resolve().parent
    qualified = json.loads((ROOT / "qualified-models.json").read_text())
    seeds = range(77500 + (args.task - 1) * 80, 77500 + args.task * 80)
    formal = json.loads((ROOT / "cross_station_seeds.json").read_text())["test_seeds"]
    excluded = set(formal)
    for record in qualified.values():
        start = record["gate_seed_start"]
        excluded.update(range(start, start + 20))
    if excluded.intersection(seeds):
        raise ValueError("Training seed overlaps a reserved evaluation batch")
    key, idx = f"T{args.task}", args.task - 1
    record = qualified[key]
    checkpoint = Path(record["checkpoint"]).resolve(strict=True)
    view = output / "source-views" / key
    stage_source(checkpoint, record["sha256"], view)
    policy = public_policy(view, key)
    task, _ = get_task(idx)
    for layout in LAYOUTS:
        folder = output / "demos" / layout / key
        folder.mkdir(parents=True, exist_ok=True)
        env = Station(task, layout, Y_CM[idx], 224)
        complete = 0
        try:
            for seed in seeds:
                path = folder / f"teacher-{seed}.h5"
                attrs = dict(task=TASKS[idx], layout=layout, station=args.task, seed=seed,
                             offset_cm=Y_CM[idx], teacher="qualified_native_policy",
                             success=1, state_format="libero_goal",
                             teacher_head_sha256=record["sha256"]["action_head--checkpoint.pt"])
                if path.exists():
                    with h5py.File(path, "r") as file:
                        if any(file.attrs[name] != value for name, value in attrs.items()):
                            raise ValueError(f"Existing demonstration has different provenance: {path}")
                    ok, steps = True, None
                else:
                    ok, rows = goal_demonstration(env, task, seed, policy)
                    steps = len(rows)
                    if ok:
                        commit_episode(path, rows, attrs)
                print(json.dumps(dict(task=key, layout=layout, seed=seed,
                                      success=int(ok), steps=steps)), flush=True)
                complete += int(ok)
                if complete == args.count:
                    break
        finally:
            env.close()
        if complete != args.count:
            raise RuntimeError(f"{key} {layout} collected {complete}/{args.count} successful episodes")


if __name__ == "__main__":
    main()
