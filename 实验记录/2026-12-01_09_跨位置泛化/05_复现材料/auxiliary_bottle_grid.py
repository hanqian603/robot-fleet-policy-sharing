"""Auxiliary T4 reachability control on the nine offsets using separate reset seeds."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from reference import episode
from stations import LAYOUTS, Station, get_task


class ResetWitness:
    def __init__(self, station):
        self.station = station
        self.env = station.env

    def reset(self, seed):
        obs = self.station.reset(seed)
        state = np.asarray(self.env.get_sim_state())
        self.digest = hashlib.sha256(state.tobytes()).hexdigest()
        return obs

    def step(self, action):
        return self.station.step(action)


task, _ = get_task(3)
path = Path("auxiliary-bottle-grid.csv")
partial = path.with_suffix(".partial.csv")
assert not path.exists()
with partial.open("x", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(("layout", "offset_cm", "reset_seed", "state_hash", "script_success"))
    for layout in LAYOUTS:
        for offset in range(-12, 13, 3):
            env = Station(task, layout, offset, camera=False)
            try:
                for seed in range(63280, 63284):
                    witness = ResetWitness(env)
                    success, _, _ = episode(witness, 3, seed, compact=True)
                    writer.writerow((layout, offset, seed, witness.digest, int(success)))
                    file.flush()
                    print(layout, offset, seed, int(success), flush=True)
            finally:
                env.close()
partial.rename(path)
