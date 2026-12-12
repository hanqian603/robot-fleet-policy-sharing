"""Paired scripted-physics control for the bottle at its training station."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from reference import episode
from stations import LAYOUTS, Station, Y_CM, get_task


class Witness:
    def __init__(self, station):
        self.station = station
        self.env = station.env

    def reset(self, seed):
        result = self.station.reset(seed)
        state = np.asarray(self.env.get_sim_state())
        self.initial_hash = hashlib.sha256(state.tobytes()).hexdigest()
        return result

    def step(self, action):
        return self.station.step(action)


task, _ = get_task(3)
with Path("T4-physics-63000.csv").open("x", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(("task", "layout", "reset_seed", "rendered_state_sha256", "success"))
    for layout in LAYOUTS:
        complete = 0
        station = Station(task, layout, Y_CM[3], camera=False)
        try:
            for seed in range(63000, 63020):
                witness = Witness(station)
                success, _, _ = episode(witness, 3, seed, compact=True)
                writer.writerow((4, layout, seed, witness.initial_hash, int(success)))
                file.flush()
                complete += int(success)
        finally:
            station.close()
        print(layout, complete, "/20", flush=True)
