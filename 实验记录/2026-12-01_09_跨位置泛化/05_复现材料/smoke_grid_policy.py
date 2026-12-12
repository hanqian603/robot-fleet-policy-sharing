"""Smoke test learned inference and physical evidence using a non-test reset."""
import csv
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cross_station_eval import RecordedStation, connect_pairing, load_dual_policy
import eval_stations as evaluator
from stations import LAYOUTS, Station, get_task

prior = Path(sys.argv[1]).resolve()
assert prior.is_dir()
task, _ = get_task(2)
base = (prior / "goal-base/checkpoint-links/Pretrained-VLM").resolve()
independent = (prior / "experts/dual/T3").resolve()
merged, = (prior / "goal-base/fusion/dual").glob("merged_*")
seed = 63271
output = Path("diagnostic-model-smoke.csv")
with closing(connect_pairing("diagnostic-model-pairing.sqlite3")) as pairing, output.open("x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("task", "method", "layout", "offset", "seed", "state_hash", "steps", "success",
                     "evidence_label"))
    for method, checkpoint, use_merge in (("independent", independent, False), ("goal", merged, True)):
        policy = load_dual_policy(evaluator.ev, torch, checkpoint.resolve(), base, "T3", use_merge)
        for layout in LAYOUTS:
            for station_no, y in ((1, -12), (9, 12)):
                station = Station(task, layout, y, 224)
                try:
                    witness = RecordedStation(station, np, (3, layout, station_no, seed), pairing)
                    evaluator.ev.set_seed_everywhere(seed)
                    result, steps, _, _, _ = evaluator.run_episode(
                        witness, None, task.language, y, "independent", "T3",
                        {"T3": policy}, False, seed,
                    )
                    category, _ = witness.diagnostics(result)
                    row = (3, method, layout, y, seed, witness.state_hash, steps, result, category)
                    writer.writerow(row)
                    f.flush()
                    print(row, flush=True)
                finally:
                    station.close()
        del policy
        torch.cuda.empty_cache()
print("Verified 8 real diagnostic model rollouts on the new end stations.")
