"""Replay original commands and evaluate both parts of LIBERO's placement predicate."""
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(__file__).resolve().parent / "T4"
sys.path.insert(0, str(ROOT))
from collect_bottle_placement import reset
from stations import Station, Y_CM, get_task


def position(env):
    domain = env.env.env
    site = "wine_rack_1_top_region"
    rack_name, bottle_name = "wine_rack_1", "wine_bottle_1"
    data = domain.sim.data
    center, rotation = data.get_site_xpos(site), data.get_site_xmat(site)
    bottle = data.body_xpos[domain.obj_body_id[bottle_name]]
    within = bool(domain.object_sites_dict[site].under(center, rotation, bottle))
    contact = bool(domain.check_contact(domain.get_object(rack_name), domain.get_object(bottle_name)))
    cabinet = bool(domain.check_contact(domain.get_object("wooden_cabinet_1"), domain.get_object(bottle_name)))
    return within, contact, cabinet, rotation.T @ (bottle - center)


def evaluate(env, seed, actions, known_fail, expected_initial):
    _, initial, _ = reset(env, seed)
    if expected_initial:
        assert initial == expected_initial
    traces = []
    opened = None
    previous = -1
    for step, action in enumerate(actions):
        _, _, done, _ = env.step(action.tolist())
        near, rack, cabinet, offset = position(env)
        if previous > 0 and action[-1] < 0 and opened is None and step >= 100:
            opened = step
        previous = action[-1]
        traces.append((step, int(near), int(rack), int(cabinet), *offset, float(action[-1])))
        if done:
            break
    assert bool(done) is not known_fail
    last = traces[-1]
    return {"seed": seed, "expected_failure": known_fail, "initial_sha256": initial, "release_step": opened,
            "end_under_region": bool(last[1]), "end_rack_contact": bool(last[2]),
            "end_cabinet_contact": bool(last[3]), "end_site_offset_m": list(last[4:7]),
            "any_under_region": any(row[1] for row in traces), "any_rack_contact": any(row[2] for row in traces),
            "success": bool(done)}, traces


def main():
    reference = ROOT / "home-acceptance-v6/T4/native-lora/development-65440/T4-fixed_table.csv"
    with reference.open(newline="") as stream:
        entries = {int(r["reset_seed"]): r["rendered_state_sha256"] for r in csv.DictReader(stream) if r["success"] == "0"}
    fields = ("x", "y", "z", "rx", "ry", "rz", "grip")
    experiments = []
    for seed, digest in entries.items():
        with (STAGE / f"development-failures/seed-{seed}.csv").open(newline="") as stream:
            actions = [[float(row[key]) for key in fields] for row in csv.DictReader(stream)]
        experiments.append((seed, np.asarray(actions), True, digest))
    for path in sorted((STAGE / "fresh-native/fixed_table/T4").glob("goal-*.h5"))[:4]:
        with h5py.File(path, "r") as data:
            experiments.append((int(data.attrs["seed"]), data["action"][:], False, None))
    task, _ = get_task(3)
    env = Station(task, "fixed_table", Y_CM[3], 224, camera=False)
    target = STAGE / "placement-audit"
    target.mkdir()
    try:
        for seed, actions, failure, digest in experiments:
            result, traces = evaluate(env, seed, actions, failure, digest)
            with (target / f"seed-{seed}.csv").open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("step", "under_region", "rack_contact", "cabinet_contact",
                                 "site_local_x_m", "site_local_y_m", "site_local_z_m", "grip"))
                writer.writerows(traces)
            print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
