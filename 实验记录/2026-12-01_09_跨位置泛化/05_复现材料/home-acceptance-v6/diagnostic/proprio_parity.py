"""Audit quantile clipping in T4 demos and trace replays, without model inference."""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from collect_home_demos import native_state
from experiments.robot import openvla_utils
from experiments.robot.libero import run_libero_eval as ev
from stations import Station, Y_CM, get_task

ROOT = Path("home-acceptance-v6/diagnostic")
stats = json.loads(Path("repaired-experts/T4/dataset_statistics.json").read_text())["T4"]["proprio"]
low, high = (np.asarray(stats[key]) for key in ("q01", "q99"))


def round_array(values):
    return np.asarray(values).round(4).tolist()


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}), flush=True)


def summarize(name, values, **extra):
    normalized = openvla_utils.normalize_proprio(values, stats)
    preclip = 2 * (values - low) / (high - low + 1e-8) - 1
    assert np.array_equal(normalized, np.clip(preclip, -1, 1))
    emit("proprio", source=name, n=len(values), below=round_array((values < low).mean(axis=0)),
         above=round_array((values > high).mean(axis=0)), preclip_min=round_array(preclip.min(axis=0)),
         preclip_max=round_array(preclip.max(axis=0)), raw_median=round_array(np.median(values, axis=0)), **extra)


for source in ("repair-data-T4/moving_table/T4", "home-acceptance-v5/T4/full-demos/fixed_table/T4",
               "home-acceptance-v5/T4/native-demos/fixed_table/T4",
               "home-acceptance-v4/T4/round-1/data/fixed_table/T4",
               "home-acceptance-v6/T4/moving-demos/moving_table/T4"):
    paths = sorted(Path(source).glob("*.h5"))
    arrays = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            arrays.append(handle["proprio"][:])
    if not arrays:
        continue
    summarize(source, np.concatenate(arrays), window="all")
    summarize(source, np.stack([arr[0] for arr in arrays]), window="frame0")
    summarize(source, np.concatenate([arr[:32] for arr in arrays]), window="first32")

task, _ = get_task(3)
trace_root = Path("home-acceptance-v5/trace")
writer_keys = ("step", "x", "y", "z", "rx", "ry", "rz", "sim_grip")
dummy = ev.get_libero_dummy_action("mergevla")
start_states = {}
for layout in ("moving_table", "fixed_table"):
    env = Station(task, layout, Y_CM[3], 224, camera=False)
    try:
        starts = []
        for seed in range(65440, 65446):
            ev.set_seed_everywhere(seed)
            obs = env.reset(seed=seed)
            for _ in range(12):
                obs, *_ = env.step(dummy)
            start = native_state(obs)
            starts.append(start)
            start_states[(layout, seed)] = start
        summarize(layout, np.stack(starts), window="dev_65440_65445_frame0")
        for path in sorted(trace_root.glob(f"{layout}-*.csv")):
            seed = int(path.stem.rsplit("-", 1)[1])
            assert seed in {65206, 65441}
            ev.set_seed_everywhere(seed)
            obs = env.reset(seed=seed)
            for _ in range(12):
                obs, *_ = env.step(dummy)
            trace_states = []
            with path.open(newline="") as inp:
                rows = list(csv.DictReader(inp))
            for row in rows:
                trace_states.append(native_state(obs))
                action = [float(row[key]) for key in writer_keys[1:]]
                obs, *_ = env.step(action)
            trace_states = np.stack(trace_states)
            np.save(ROOT / f"{path.stem}-proprio.npy", trace_states)
            summarize(path.stem, trace_states, window="all")
            summarize(path.stem, trace_states[:32], window="first32")
            emit("trace_start", source=path.stem, raw=round_array(trace_states[0]),
                 normalized=round_array(openvla_utils.normalize_proprio(trace_states[0], stats)))
    finally:
        env.close()
paired = np.stack([start_states["fixed_table", seed] - start_states["moving_table", seed]
                   for seed in range(65440, 65446)])
emit("layout_start_delta", median=round_array(np.median(paired, axis=0)),
     maximum_abs=round_array(np.max(abs(paired), axis=0)))
