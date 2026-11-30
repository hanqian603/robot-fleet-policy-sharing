"""Run at the training station using the simulation seeds of the held-out demonstrations."""
import argparse
import json
from pathlib import Path

from eval_stations import load_policy, run_episode
from stations import LAYOUTS,Y_CM,Station,get_task

p=argparse.ArgumentParser()
p.add_argument("task",type=int,choices=range(1,5))
p.add_argument("--experts",type=Path,default=Path("experts"))
p.add_argument("--camera",choices=["dual","wrist"],default="dual")
p.add_argument("--open-loop",type=int,choices=(1,2,4,8),default=8)
a=p.parse_args()
key=f"T{a.task}"
folder=a.experts/a.camera/key
task,_=get_task(a.task-1)
y=Y_CM[a.task-1]
policies={key:load_policy(folder,key,a.camera,False)}
policies[key][0].num_open_loop_steps=a.open_loop
metadata=json.loads((folder/"training.json").read_text())
for layout in LAYOUTS:
    env=Station(task,layout,y,224)
    try:
        for name in metadata["split"][layout]["dev"]:
            seed=int(Path(name).stem.split("-")[1])
            ok,steps,_,_,_=run_episode(env,None,task.language,y,"independent",key,policies,False,seed)
            print(json.dumps(dict(experts=str(a.experts),camera=a.camera,task=a.task,
                                  seed=seed,layout=layout,success=ok,steps=steps,open_loop=a.open_loop)),flush=True)
    finally:
        env.close()
