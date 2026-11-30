"""Collect verified drawer demonstrations with corrective actions after small perturbations."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from reference import waypoints
from stations import LAYOUTS, Station, Y_CM, get_task

NOOP = (0., 0., 0., 0., 0., 0., -1.)


def generate(env, seed, record, perturb):
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed)
    for _ in range(12):
        obs, _, _, _ = env.step(NOOP)
    assert not env.env.check_success()
    sim = env.env.sim
    rows = []
    steps = 0
    pulses = []
    for phase, (goal, orient, grip, limit) in enumerate(waypoints(env, 0)):
        noise = np.zeros(6)
        pulse_start = int(rng.integers(4, 11))
        if perturb and phase in (0, 1) and rng.random() < 0.82:
            noise[:3] = rng.uniform(-.30, .30, 3)
            noise[3:] = rng.uniform(-.14, .14, 3)
            pulses.append((phase, pulse_start, *noise.tolist()))
        for step in range(limit):
            position = sim.data.get_site_xpos("gripper0_grip_site")
            rotation = sim.data.get_site_xmat("gripper0_grip_site")
            error = goal-position
            angle = Rotation.from_matrix(orient @ rotation.T).as_rotvec()
            action = np.r_[np.clip(error*13, -.7, .7), np.clip(angle*2.2, -.7, .7), grip]
            applied = action.copy()
            if pulse_start <= step < pulse_start + 7:
                applied[:6] = np.clip(applied[:6]+noise,-1.,1.)
            if record:
                proprio = np.r_[obs["robot0_eef_pos"],
                                Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
                                obs["robot0_gripper_qpos"]]
                rows.append((obs["agentview_image"][::-1,::-1].copy(),
                             obs["robot0_eye_in_hand_image"][::-1,::-1].copy(),
                             proprio, action, applied, phase))
            obs, _, done, _ = env.step(applied)
            steps += 1
            if done:
                assert env.env.check_success()
                return True, rows, steps, pulses
            if phase in (0,1) and step >= max(4, pulse_start+8 if np.any(noise) else 4):
                if np.linalg.norm(error) < .010 and np.linalg.norm(angle) < .09:
                    break
    return False, rows, steps, pulses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--seed-start", type=int, default=3000)
    parser.add_argument("--root", type=Path, default=Path("recovery-data"))
    args = parser.parse_args()
    task, _ = get_task(0)
    env = Station(task, args.layout, Y_CM[0], 224, camera=args.record)
    folder = args.root / args.layout
    folder.mkdir(parents=True, exist_ok=True)
    successes = 0
    try:
        with (folder/"attempts.csv").open("x", newline="") as stream:
            log = csv.writer(stream)
            log.writerow(("layout","seed","success","steps","noise_pulses","wrote_h5"))
            for seed in range(args.seed_start, args.seed_start+args.count*3):
                use_noise = seed % 5 != 0
                ok, rows, steps, pulses = generate(env, seed, args.record, use_noise)
                save = ok and args.record
                if save:
                    with h5py.File(folder/f"seed-{seed}.h5","x") as file:
                        columns = ("front","wrist","proprio","action","applied_action","phase")
                        for k, name in enumerate(columns):
                            file.create_dataset(name, data=np.stack([row[k] for row in rows]),
                                                compression="lzf")
                        file.attrs.update(seed=seed,layout=args.layout,task="T1",perturbed=bool(pulses))
                log.writerow((args.layout,seed,int(ok),steps,len(pulses),int(save)))
                stream.flush()
                print(args.layout,seed,int(ok),steps,len(pulses),flush=True)
                successes += int(ok)
                if successes==args.count:
                    break
    finally:
        env.close()
    assert successes==args.count, successes


if __name__=="__main__":
    main()
