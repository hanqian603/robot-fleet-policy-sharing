"""Collect successful T4 transport corrections after a verified closed-gripper lift."""
import argparse
from collections import deque
import csv
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from collect_home_demos import native_state
from cross_station_eval import body_descends_from
from qualify_experts import predict, public_policy
from stations import Station, TASKS, Y_CM, get_task

BOTTLE = "wine_bottle_1_main"
TIP = "gripper0_grip_site"
RACK = "wine_rack_1_top_region"
DOWN = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])


def contact_pairs(sim):
    for index in range(sim.data.ncon):
        contact = sim.data.contact[index]
        if contact.efc_address >= 0 and contact.dist <= 0:
            yield int(contact.geom1), int(contact.geom2)


def control(env, obs, initial_height):
    from experiments.robot.libero import run_libero_eval as ev

    sim = env.env.sim
    tip = sim.data.get_site_xpos(TIP).copy()
    current_orientation = sim.data.get_site_xmat(TIP).copy()
    final = sim.data.get_site_xpos(RACK).copy() + [0, 0, .08]
    high = max(tip[2], min(1.32, max(tip[2] + .065, final[2] + .085, initial_height + .23)))
    lift = np.r_[tip[:2], high]
    transit = np.r_[final[:2], high]
    phases = [(lift, current_orientation, 1, 29), (lift, DOWN, 1, 24),
              (transit, DOWN, 1, 45), (final, DOWN, 1, 32), (final, DOWN, -1, 20)]
    rows = []
    for goal, orientation, grip, steps in phases:
        for _ in range(steps):
            delta = goal - sim.data.get_site_xpos(TIP)
            current = sim.data.get_site_xmat(TIP)
            turn = Rotation.from_matrix(orientation @ current.T).as_rotvec()
            action = np.r_[np.clip(delta * 13, -.7, .7), np.clip(turn * 2.2, -.7, .7), grip]
            rows.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(),
                         native_state(obs), action))
            obs, _, done, _ = env.step(action.tolist())
            if done:
                assert env.env.check_success()
                return True, rows
    return False, rows


def collect(env, task, policy, seed):
    obs = env.reset(seed=seed)
    for _ in range(12):
        obs, _, _, _ = env.step([0,0,0,0,0,0,-1])
    assert not env.env.check_success()
    sim = env.env.sim
    model = sim.model
    target = model.body_name2id(BOTTLE)
    target_geoms = {i for i, body in enumerate(model.geom_bodyid)
                    if body_descends_from(model, int(body), target)}
    tool_geoms = {i for i in range(model.ngeom)
                  if (model.geom_id2name(i) or "").startswith("gripper0_")}
    assert target_geoms and tool_geoms
    initial_height = float(sim.data.body_xpos[target][2])
    initial_x_y = sim.data.body_xpos[target][:2].copy()
    pending = deque()
    stable = 0
    peak = 0.
    touched = 0
    for step in range(1, 241):
        if not pending:
            pending.extend(predict(policy, obs, task.language))
        action = np.asarray(pending.popleft())
        assert action.shape == (7,) and np.isfinite(action).all()
        obs, _, done, _ = env.step(action.tolist())
        if done:
            assert env.env.check_success()
            return "policy_success", step, peak, touched, []
        bottle = sim.data.body_xpos[target]
        upward = float(bottle[2]) - initial_height
        peak = max(peak, upward)
        touching = any((a in tool_geoms and b in target_geoms) or (b in tool_geoms and a in target_geoms)
                       for a, b in contact_pairs(sim))
        touched += touching
        close = np.linalg.norm(bottle - sim.data.get_site_xpos(TIP)) < .14
        stable = stable + 1 if upward >= .035 and close and action[-1] > 0 and touching else 0
        if stable >= 4:
            ok, rows = control(env, obs, initial_height)
            return "recovered" if ok else "transport_failed", step, peak, touched, rows
        if np.linalg.norm(bottle[:2] - initial_x_y) > .22 and upward < .03:
            return "displaced_without_lift", step, peak, touched, []
    return "no_confirmed_lift", 240, peak, touched, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("repaired-experts/T4"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--attempts", type=int, default=100)
    args = parser.parse_args()
    assert 0 < args.count <= args.attempts <= 150
    root = Path("transport-v3/fixed_table/T4")
    root.mkdir(parents=True, exist_ok=False)
    task, _ = get_task(3)
    policy = public_policy(args.checkpoint, "T4")
    env = Station(task, "fixed_table", Y_CM[3], 224)
    successes = 0
    try:
        with Path("transport-T4-attempts.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("seed", "stage_outcome", "prefix_steps", "peak_lift_m", "target_contact_steps", "teacher_steps"))
            for seed in range(59000, 59000 + args.attempts):
                outcome, prefix, lift, contacts, rows = collect(env, task, policy, seed)
                line = (seed, outcome, prefix, lift, contacts, len(rows))
                writer.writerow(line)
                stream.flush()
                print(*line, flush=True)
                if outcome != "recovered":
                    continue
                path = root / f"transport-{seed}.h5"
                with h5py.File(path.with_suffix(".partial"), "x") as file:
                    for col, name in enumerate(("front", "wrist", "proprio", "action")):
                        file.create_dataset(name, data=np.stack([row[col] for row in rows]), compression="lzf")
                    file.attrs.update(task=TASKS[3], layout="fixed_table", station=4, seed=seed,
                                      teacher="transport-recovery", success=1, state_format="libero_goal",
                                      prefix_steps=prefix, lift_m=lift)
                path.with_suffix(".partial").rename(path)
                successes += 1
                if successes == args.count:
                    break
    finally:
        env.close()
    print(f"Recovered {successes} bottle transports.", flush=True)


if __name__ == "__main__":
    main()
