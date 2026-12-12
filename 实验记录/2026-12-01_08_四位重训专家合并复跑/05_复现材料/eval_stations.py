"""Paired closed-loop evaluation of new experts and their merged variants."""
import argparse
import csv
import hashlib
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.robot.libero import run_libero_eval as ev
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task


def load_policy(path, key, camera, merged):
    cfg=ev.GenerateConfig(task_suite_name="libero_goal",pretrained_checkpoint=str(path.resolve()),
                          pretrained_vlm_checkpoint=str(Path("checkpoint-links/Pretrained-VLM").resolve()),
                          load_moe=merged,num_images_in_input=2 if camera=="dual" else 1,
                          center_crop=camera=="dual",env_img_res=224,num_steps_wait=12,seed=7)
    cfg.expert_name=key
    cfg.use_router=False
    if merged:
        mapping=torch.load(path/"task2idx.pt",weights_only=True)
        cfg.num_experts=len(mapping)
        cfg.expert_idx=mapping[key]
    fn=ev.initialize_moe_model if merged else ev.initialize_model
    model,head,projector,processor=fn(cfg)
    head.num_task_tokens=model.vision_backbone.get_num_patches()*cfg.num_images_in_input
    return cfg,model,head,projector,processor


def run_episode(env, state, language, y, method, key, policies, video, reset_seed=7):
    obs=env.reset(seed=reset_seed)
    if state is not None:
        obs=env.set_init_state(state)
    for _ in range(12):
        obs,_,_,_=env.step(ev.get_libero_dummy_action("mergevla"))
    assert not env.env.check_success()
    def observation(cfg):
        data,frame=ev.prepare_observation(obs,ev.get_image_resize_size(cfg))
        if cfg.num_images_in_input==1:
            # The older wrist-only reference retains its training input convention.
            data["state"][1] -= y/100
            data["state"][3:6]=Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec()
            data["full_image"]=data["wrist_image"]
        return data,frame

    def predict(policy):
        cfg,model,head,projector,processor=policy
        data,_=observation(cfg)
        return ev.get_action(cfg,model,data,language,processor,head,projector,True)

    router_scores={}
    chosen=key
    if method=="router":
        for candidate,policy in policies.items():
            policy[2].model.use_router=True
            try:
                score=predict(policy)[candidate]
                router_scores[candidate]=float(score.item())
                assert np.isfinite(router_scores[candidate])
            finally:
                policy[2].model.use_router=False
        chosen=max(router_scores,key=router_scores.get)
    policy=policies[chosen]
    cfg=policy[0]
    queue=deque()
    frames=[]
    max_steps=ev.TASK_MAX_STEPS[cfg.task_suite_name]
    for step in range(max_steps):
        if video:
            frames.append(ev.get_libero_image(obs))
        if not queue:
            queue.extend(predict(policy))
        action=ev.process_action(queue.popleft(),cfg.model_family)
        assert action.shape==(7,) and np.isfinite(action).all()
        obs,_,done,_=env.step(action.tolist())
        if done:
            break
    success=int(env.env.check_success())
    assert bool(done)==bool(success), "LIBERO early termination disagrees with BDDL predicate"
    if video:
        frames.append(ev.get_libero_image(obs))
    return success,step+1,chosen,frames,router_scores


def main():
    p=argparse.ArgumentParser()
    p.add_argument("method",choices=["independent","merged","mean","router"])
    p.add_argument("--camera",choices=["dual","wrist"],default="dual")
    p.add_argument("--experts",default="experts")
    p.add_argument("--fusion",default="fusion")
    p.add_argument("--out",default="station-eval")
    p.add_argument("--start",type=int,default=10)
    p.add_argument("--trials",type=int,default=2)
    p.add_argument("--tasks",nargs="+",type=int,choices=range(1,5),default=list(range(1,5)))
    args=p.parse_args()
    out=Path(args.out)/args.camera/args.method
    out.mkdir(parents=True,exist_ok=True)
    pending=[]
    for t in args.tasks:
        path=out/f"T{t}-{args.start}-{args.trials}.csv"
        if path.exists():
            with path.open(newline="") as stream:
                completed=list(csv.DictReader(stream))
            assert len(completed)==len(LAYOUTS)*len(Y_CM)*args.trials,path
        else:
            pending.append((t,path))
    if not pending:
        print(f"All {len(args.tasks)} task files already complete under {out}.")
        return

    policies={}
    if args.method=="router":
        directory=next((Path(args.fusion)/args.camera).glob("merged_*"))
        for key in ("T1","T2","T3","T4"):
            policies[key]=load_policy(directory,key,args.camera,True)
    for t,path in pending:
        key=f"T{t}"
        if args.method=="independent":
            directory=Path(args.experts)/args.camera/key
        elif args.method=="mean":
            directory=Path(args.fusion)/args.camera/"mean"
        else:
            directory=next((Path(args.fusion)/args.camera).glob("merged_*"))
        if args.method!="router":
            policies={key:load_policy(directory,key,args.camera,args.method=="merged")}
        task,states=get_task(t-1)
        indices=range(args.start,args.start+args.trials)
        assert indices.start>=0 and indices.stop<=len(states)
        ev.set_seed_everywhere(7)
        partial=path.with_suffix(".partial.csv")
        cols=["layout","station","base_y_cm","task","name","state_index","state_sha256",
              "success","steps","selected_task","router_scores"]
        with partial.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=cols)
            writer.writeheader()
            for layout in LAYOUTS:
                for station,y in enumerate(Y_CM,1):
                    env=Station(task,layout,y,224)
                    try:
                        for j in indices:
                            capture=j==indices.start
                            ev.set_seed_everywhere(7+j)
                            success,steps,chosen,frames,scores=run_episode(
                                env,states[j],task.language,y,args.method,key,policies,capture)
                            row=dict(layout=layout,station=station,base_y_cm=y,task=t,name=TASKS[t-1],state_index=j,
                                     state_sha256=hashlib.sha256(np.asarray(states[j]).tobytes()).hexdigest(),
                                     success=success,steps=steps,selected_task=chosen,router_scores=scores)
                            writer.writerow(row)
                            stream.flush()
                            print("ROLLOUT",row,flush=True)
                            if capture:
                                imageio.mimsave(out/f"{layout}-S{station}-{key}-state{j}-success{success}.mp4",frames,fps=20)
                    finally:
                        env.close()
        partial.rename(path)
        if args.method!="router":
            policies.clear()
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
