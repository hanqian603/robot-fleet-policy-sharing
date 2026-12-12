"""Verify the nine station translations and fixed external camera in MuJoCo."""
from pathlib import Path
import json

import numpy as np

from stations import LAYOUTS, TASKS, Station, get_task


def pose_matches(current, nominal, displacement):
    np.testing.assert_allclose(np.subtract(current[:3], nominal[:3]), displacement, atol=1e-7)
    np.testing.assert_allclose(current[3:], nominal[3:], atol=1e-7)


def probe(task, layout, offset, initial_state):
    env = Station(task, layout, offset, camera=False)
    try:
        env.reset(seed=7)
        env.set_init_state(initial_state)
        return env.geometry()
    finally:
        env.close()


manifest = json.loads(Path("cross_station_seeds.json").read_text())
results = []
for index, name in enumerate(TASKS):
    task, states = get_task(index)
    reference = probe(task, "fixed_table", 0, states[0])
    for layout in LAYOUTS:
        for offset in manifest["station_offsets_cm"]:
            actual = probe(task, layout, offset, states[0])
            translation = np.array([0., offset / 100, 0.])
            scene_translation = translation if layout == "moving_table" else np.zeros(3)
            pose_matches(actual["base"], reference["base"], translation)
            pose_matches(actual["front"], reference["front"], np.zeros(3))
            pose_matches(actual["wrist"], reference["wrist"], translation)
            np.testing.assert_allclose(actual["joints"], reference["joints"], atol=1e-7)
            for component, pose in reference["scene"].items():
                pose_matches(actual["scene"][component], pose, scene_translation)
            results.append(dict(task=index+1, name=name, layout=layout, offset_cm=offset,
                                paired_development_index=0, geometry=actual))
            print(f"T{index+1} {layout} {offset:+d} cm", flush=True)
assert len(results) == 72
Path("validated-geometry.json").write_text(json.dumps(results, indent=2))
print("Verified all 72 nine-station geometries.")
