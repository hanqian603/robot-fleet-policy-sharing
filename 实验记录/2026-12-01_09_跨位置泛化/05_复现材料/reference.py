"""Fresh state-feedback demonstrations. Only the demonstrator reads simulator poses."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from stations import LAYOUTS, TASKS, Y_CM, Station, get_task


def waypoints(s, task):
    sim = s.env.sim
    def body(name):
        return sim.data.get_body_xpos(name).copy()
    def site(name):
        return sim.data.get_site_xpos(name).copy()
    down = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
    forward = np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    if task == 0:
        handle = body("wooden_cabinet_1_cabinet_middle") + [.0028,.1016,.1104]
        return [(handle + [0,.11,.02],forward,-1,60), (handle + [-.008,-.008,.001],forward,-1,45),
                (handle + [-.008,-.008,.001],forward,1,20), (handle+[0,.15,.001],forward,1,65)]
    if task == 1:
        plate = body("plate_1_main")
        goal = site("main_table_stove_front_region")
        direction = goal[:2] - plate[:2]
        direction /= np.linalg.norm(direction)
        tilted = Rotation.from_rotvec([-.65,0.,0.]).as_matrix() @ down
        start = np.r_[plate[:2]-.080*direction, .914]
        end = np.r_[goal[:2]-.048*direction, .914]
        return [(start+[0,0,.14],tilted,1,46),(start,tilted,1,48)] + [
            (start+(end-start)*fraction,tilted,1,23) for fraction in (.25,.5,.75,1.)]
    if task == 2:
        bowl = body("akita_black_bowl_1_main")
        grip = bowl + [0.,-.044,.041]
        plate = body("plate_1_main")
        final = np.r_[plate[:2]+[0.,-.044],plate[2]+.058]
    else:
        bottle = body("wine_bottle_1_main")
        grip = bottle + [0.,0.,.068]
        goal = site("wine_rack_1_top_region")
        final = goal + [0.,0.,.08]
    high = max(grip[2]+.15,final[2]+.065)
    return [(np.r_[grip[:2],high],down,-1,32),(grip,down,-1,30),(grip,down,1,15),
            (np.r_[grip[:2],high],down,1,36),(np.r_[final[:2],high],down,1,36),
            (final,down,1,28),(final,down,-1,16)]


def episode(env,t,seed,record=False,initial_state=None,compact=False,encode_state=None,observation=None,
            bottle_alignment=False):
    obs = observation
    if obs is None:
        obs = env.reset(seed=seed)
        if initial_state is not None:
            obs = env.set_init_state(initial_state)
        for _ in range(12):
            obs,_,_,_ = env.step([0,0,0,0,0,0,-1])
    assert not env.env.check_success()
    sim = env.env.sim
    rows = []
    trace = []
    phases = waypoints(env,t)
    if bottle_alignment and t == 3 and observation is not None:
        neck, target_orientation, _, _ = phases[1]
        tip = sim.data.get_site_xpos("gripper0_grip_site")
        rotation = sim.data.get_site_xmat("gripper0_grip_site")
        upright = sim.data.get_body_xmat("wine_bottle_1_main")[2, 2]
        angular_error = Rotation.from_matrix(target_orientation @ rotation.T).magnitude()
        near_neck = np.linalg.norm(tip[:2] - neck[:2]) < .06 and .018 <= tip[2] - neck[2] <= .15
        if upright > .85 and near_neck and angular_error < .5:
            phases = phases[1:]
    for phase,(goal,orient,grip,count) in enumerate(phases):
        for step in range(count):
            pos = sim.data.get_site_xpos("gripper0_grip_site")
            matrix = sim.data.get_site_xmat("gripper0_grip_site")
            dp = (goal-pos) * 13
            dr = Rotation.from_matrix(orient @ matrix.T).as_rotvec() * 2.2
            action = np.r_[np.clip(dp,-.7,.7),np.clip(dr,-.7,.7),grip]
            if record:
                state = (encode_state(obs) if encode_state else
                         np.r_[obs["robot0_eef_pos"],Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
                               obs["robot0_gripper_qpos"]])
                rows.append((obs["agentview_image"][::-1,::-1].copy(),
                             obs["robot0_eye_in_hand_image"][::-1,::-1].copy(),state,action))
            obs,_,done,_=env.step(action)
            if done:
                assert env.env.check_success()
                return True, rows, trace
            if compact and t==0 and phase<2 and step>=4:
                if np.linalg.norm(goal-pos)<.010 and np.linalg.norm(dr)<.20:
                    break
        trace.append(dict(goal=goal.round(3).tolist(),eef=obs["robot0_eef_pos"].round(3).tolist(),
                          fingers=obs["robot0_gripper_qpos"].round(3).tolist(),
                          objects={n:sim.data.get_body_xpos(n+"_1_main").round(3).tolist()
                                   for n in ("akita_black_bowl","wine_bottle","plate")}))
    return False, rows, trace


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    p.add_argument("--attempts",type=int,default=1)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--tasks",type=int,nargs="+",default=list(range(4)))
    p.add_argument("--layouts",nargs="+",default=list(LAYOUTS))
    p.add_argument("--root",type=Path,default=Path("demonstrations"))
    p.add_argument("--seed-start",type=int,default=1500)
    p.add_argument("--compact",action="store_true")
    args=p.parse_args()
    for t in args.tasks:
        for layout in args.layouts:
            task,_=get_task(t)
            env=Station(task,layout,Y_CM[t],224,camera=args.record)
            try:
                num=0
                for seed in range(args.seed_start,args.seed_start+args.attempts):
                    result,rows,trace=episode(env,t,seed,args.record,compact=args.compact)
                    print(json.dumps(dict(task=t+1,layout=layout,seed=seed,success=result,trace=trace)),flush=True)
                    if result:
                        if args.record:
                            folder=args.root / layout / f"T{t+1}"
                            folder.mkdir(parents=True,exist_ok=True)
                            with h5py.File(folder/f"seed-{seed}.h5","x") as f:
                                for k,column in enumerate(("front","wrist","proprio","action")):
                                    f.create_dataset(column,data=np.stack([row[k] for row in rows]),compression="lzf")
                                f.attrs.update(task=TASKS[t],layout=layout,station=t+1,seed=seed)
                        num+=1
                    if num==args.count:
                        break
            finally:
                env.close()

if __name__=="__main__":
    main()
