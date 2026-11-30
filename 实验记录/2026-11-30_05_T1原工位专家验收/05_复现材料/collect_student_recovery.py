"""Collect teacher corrections after a frozen expert has visited off-demo states."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from drawer_gate import starting_observation
from drawer_probe import predict
from eval_stations import ev, load_policy
from reference import waypoints
from stations import LAYOUTS, Station, Y_CM, get_task


def collect(env, policy, task, seed):
    obs=starting_observation(env,seed=seed)
    rng=np.random.default_rng(seed)
    policy[0].num_open_loop_steps=4 if seed%2==0 else 8
    prefix_length=int(rng.choice((24,40,56,64,72,88)))
    prefix=[]
    while len(prefix)<prefix_length:
        for action in predict(policy,obs,task.language):
            command=ev.process_action(action,"mergevla")
            obs,_,done,_=env.step(command.tolist())
            prefix.append(command)
            if done:
                return prefix,[],None
            if len(prefix)==prefix_length:
                break

    sim=env.env.sim
    stages=waypoints(env,0)
    approach_gap=np.linalg.norm(sim.data.get_site_xpos("gripper0_grip_site")-stages[1][0])
    start_phase=int(approach_gap < .065)
    samples=[]
    for phase,(goal,orientation,grip,limit) in enumerate(stages):
        if phase<start_phase:
            continue
        for step in range(limit+15 if phase<2 else limit):
            pos=sim.data.get_site_xpos("gripper0_grip_site")
            orient=sim.data.get_site_xmat("gripper0_grip_site")
            delta=goal-pos
            angle=Rotation.from_matrix(orientation @ orient.T).as_rotvec()
            command=np.r_[np.clip(delta*13,-.7,.7),np.clip(angle*2.2,-.7,.7),grip]
            state=np.r_[obs["robot0_eef_pos"],
                        Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
                        obs["robot0_gripper_qpos"]]
            samples.append((obs["agentview_image"][::-1,::-1].copy(),
                            obs["robot0_eye_in_hand_image"][::-1,::-1].copy(),
                            state,command,phase))
            obs,_,done,_=env.step(command)
            if done:
                assert env.env.check_success()
                return prefix,samples,approach_gap
            if phase<2 and step>=4 and np.linalg.norm(delta)<.008 and np.linalg.norm(angle)<.085:
                break
    return prefix,[],approach_gap


def main():
    p=argparse.ArgumentParser()
    p.add_argument("layout",choices=LAYOUTS)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--count",type=int,default=16)
    a=p.parse_args()
    out=Path("student-recovery")/a.layout
    out.mkdir(parents=True)
    task,_=get_task(0)
    env=Station(task,a.layout,Y_CM[0],224)
    policy=load_policy(a.checkpoint,"T1","dual",False)
    success=0
    try:
        with (out/"attempts.csv").open("x",newline="") as log:
            writer=csv.writer(log)
            writer.writerow(("layout","seed","prefix_steps","teacher_success","teacher_steps","takeover_gap_m"))
            for seed in range(5100,5100+3*a.count):
                prefix,rows,gap=collect(env,policy,task,seed)
                writer.writerow((a.layout,seed,len(prefix),int(bool(rows)),len(rows),gap))
                log.flush()
                print(a.layout,seed,len(prefix),len(rows),gap,flush=True)
                if rows:
                    with h5py.File(out/f"seed-{seed}.h5","x") as f:
                        for i,name in enumerate(("front","wrist","proprio","action","phase")):
                            f.create_dataset(name,data=np.stack([r[i] for r in rows]),compression="lzf")
                        f.create_dataset("prefix_actions",data=np.stack(prefix))
                        f.attrs.update(seed=seed,layout=a.layout,task="T1")
                    success+=1
                if success==a.count:
                    break
    finally:
        env.close()
    assert success==a.count,success


if __name__=="__main__":
    main()
