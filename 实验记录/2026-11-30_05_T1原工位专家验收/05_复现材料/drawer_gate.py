"""Evaluate the drawer expert from ordinary resets on 20 frozen states per layout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from drawer_probe import opening, predict
from eval_stations import ev, load_policy
from stations import LAYOUTS, Station, Y_CM, get_task

TEST_IDS = range(30, 50)
FOLLOWUP_IDS = (*range(2,10), *range(12,24))


def rollout(env, obs, policy, language, video=False, hold_steps=0, shorten_after=None,
            grip_threshold=0.5):
    steps = 0
    peak_opening = opening(env)
    first_close = None
    first_close_near = None
    near_close_error_m = None
    near_close_error_deg = None
    nearest = float("inf")
    frames = []
    sim = env.env.sim
    remaining_hold = 0
    dwell_started = False
    while steps < 300:
        holding = remaining_hold > 0
        if holding:
            commands = [np.array([0.,0.,0.,0.,0.,0.,1.])]*remaining_hold
        else:
            chunk = predict(policy,obs,language)
            if shorten_after is not None and steps >= shorten_after and first_close is None:
                chunk = chunk[:4]
            commands = [ev.process_action(raw,"mergevla") for raw in chunk]
            if grip_threshold != .5:
                for action,raw in zip(commands,chunk):
                    action[-1]=np.sign(grip_threshold-raw[-1])
        for action in commands:
            if hold_steps and not dwell_started and action[-1] > 0:
                dwell_started = True
                remaining_hold = hold_steps
                break
            if video:
                frames.append(ev.get_libero_image(obs))
            assert action.shape == (7,) and np.isfinite(action).all()
            handle = sim.data.get_body_xpos("wooden_cabinet_1_cabinet_middle") + [.0028,.1016,.1104]
            grip = sim.data.get_site_xpos("gripper0_grip_site")
            distance = float(np.linalg.norm(grip-handle))
            nearest = min(nearest,distance)
            if action[-1] > 0:
                if first_close is None:
                    first_close = steps
                if first_close_near is None and distance < .025:
                    first_close_near = steps
                    grasp_target = handle + [-.008,-.008,.001]
                    target_orientation = np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
                    gripper_orientation = sim.data.get_site_xmat("gripper0_grip_site")
                    near_close_error_m = float(np.linalg.norm(grip-grasp_target))
                    rotation_error = Rotation.from_matrix(target_orientation @ gripper_orientation.T)
                    near_close_error_deg = float(np.degrees(rotation_error.magnitude()))
            obs, _, done, _ = env.step(action.tolist())
            if holding:
                remaining_hold -= 1
            peak_opening = max(peak_opening,opening(env))
            steps += 1
            if done or steps == 300:
                break
        if done:
            break
    success = int(env.env.check_success())
    assert success == bool(done)
    if video:
        frames.append(ev.get_libero_image(obs))
    return (success,steps,peak_opening,nearest,first_close,first_close_near,
            near_close_error_m,near_close_error_deg), frames


def starting_observation(env, state=None, seed=7):
    obs = env.reset(seed)
    if state is not None:
        obs = env.set_init_state(state)
    for _ in range(12):
        obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
    assert not env.env.check_success()
    return obs


def main():
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--horizon",type=int,choices=(2,4,8),default=8)
    p.add_argument("--hold-steps",type=int,default=0)
    p.add_argument("--shorten-after",type=int)
    p.add_argument("--followup-states",action="store_true")
    p.add_argument("--fresh-start",type=int,help="20 ordinary resets with consecutive new seeds")
    p.add_argument("--raw-rgb",action="store_true")
    p.add_argument("--grip-threshold",type=float,default=.5)
    args=p.parse_args()
    assert 0 <= args.hold_steps <= 20
    assert args.shorten_after is None or 0 <= args.shorten_after < 300
    assert 0 < args.grip_threshold < 1
    assert args.fresh_start is None or not args.followup_states
    args.output.mkdir()
    (args.output/"protocol.json").write_text(json.dumps(
        {key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},
        indent=2))
    policy=load_policy(args.checkpoint,"T1","dual",False)
    policy[0].num_open_loop_steps=args.horizon
    policy[0].raw_rgb=args.raw_rgb
    task,states=get_task(0)
    indices=FOLLOWUP_IDS if args.followup_states else TEST_IDS
    if args.fresh_start is not None:
        indices=range(args.fresh_start,args.fresh_start+20)
    with (args.output/"gate.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("layout","state_index","state_sha256","success","steps","peak_opening_m",
                         "nearest_handle_m","first_close_step","first_close_within_25mm_step",
                         "near_close_position_error_m","near_close_orientation_error_deg"))
        for layout in LAYOUTS:
            env=Station(task,layout,Y_CM[0],224)
            saved=set()
            try:
                for index in indices:
                    if args.fresh_start is None:
                        state=states[index]
                        obs=starting_observation(env,state)
                    else:
                        obs=starting_observation(env,seed=index)
                        state=env.env.get_sim_state()
                    results,frames=rollout(env,obs,policy,task.language,video=len(saved)<2,
                                           hold_steps=args.hold_steps,shorten_after=args.shorten_after,
                                           grip_threshold=args.grip_threshold)
                    row=(layout,index,hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),*results)
                    writer.writerow(row)
                    f.flush()
                    print(row,flush=True)
                    if results[0] not in saved:
                        saved.add(results[0])
                        imageio.mimsave(args.output/f"{layout}-state{index}-success{results[0]}.mp4",
                                        frames,fps=20)
            finally:
                env.close()


if __name__=="__main__":
    main()
