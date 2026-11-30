"""Compare native inference with recorded simulator commands at demonstration frames."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from experiments.robot.libero import run_libero_eval as ev
from eval_stations import load_policy
from stations import Y_CM, get_task

p=argparse.ArgumentParser()
p.add_argument("task",type=int,choices=range(1,5))
p.add_argument("--experts",type=Path,default=Path("experts"))
p.add_argument("--camera",choices=["dual","wrist"],default="dual")
a=p.parse_args()
key=f"T{a.task}"
folder=a.experts/a.camera/key
cfg,model,head,projector,processor=load_policy(folder,key,a.camera,False)
task,_=get_task(a.task-1)
metadata=json.loads((folder/"training.json").read_text())
for layout in metadata["split"]:
    for partition in ("train","dev"):
        name=metadata["split"][layout][partition][0]
        with h5py.File(Path("demonstrations")/layout/key/name) as ep:
            actual=ep["action"][:]
            for i in np.linspace(0,len(actual)-1,16,dtype=int):
                state=ep["proprio"][i]
                state[1]-=Y_CM[a.task-1]/100
                wrist=ep["wrist"][i]
                front=ep["front"][i] if a.camera=="dual" else wrist
                obs={"state":state,"full_image":front,"wrist_image":wrist}
                actions=ev.get_action(cfg,model,obs,task.language,processor,head,projector,True)
                raw=np.asarray(actions[0],dtype=np.float64)
                command=ev.process_action(raw.copy(),cfg.model_family)
                print(json.dumps(dict(layout=layout,partition=partition,index=int(i),steps=len(actual),
                                     control=actual[i].round(3).tolist(),prediction=raw.round(3).tolist(),
                                     applied=command.round(3).tolist())),flush=True)
