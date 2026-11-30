"""Check a saved intermediate adapter on development seeds at a fixed action horizon."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from drawer_gate import rollout, starting_observation
from eval_stations import load_policy
from stations import LAYOUTS, Station, Y_CM, get_task


def load_adapter(root, step):
    cfg,base,head,projector,processor=load_policy(Path("prior-expert-long"),"T1","dual",False)
    checkpoint=root/f"checkpoint-{step}"
    with torch.no_grad():
        queries=torch.load(checkpoint/"action_queries.pt",weights_only=True)
        base.action_queries.weight.copy_(queries)
    head.load_state_dict(torch.load(checkpoint/"action_head--checkpoint.pt",weights_only=True))
    projector.load_state_dict(torch.load(checkpoint/"proprio_projector--checkpoint.pt",weights_only=True))
    model=PeftModel.from_pretrained(base,root/f"adapter-{step}").eval()
    cfg.num_open_loop_steps=8
    return cfg,model.base_model.model,head.eval(),projector.eval(),processor


def main():
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    p.add_argument("--horizon",type=int,default=4)
    p.add_argument("--hold-steps",type=int,default=0)
    p.add_argument("--shorten-after",type=int)
    args=p.parse_args()
    policy=load_adapter(Path("drawer-recovery"),args.step)
    policy[0].num_open_loop_steps=args.horizon
    task,_=get_task(0)
    for layout in LAYOUTS:
        env=Station(task,layout,Y_CM[0],224)
        try:
            for seed in (4200,4201):
                obs=starting_observation(env,seed=seed)
                result,_=rollout(env,obs,policy,task.language,hold_steps=args.hold_steps,
                                 shorten_after=args.shorten_after)
                print(json.dumps(dict(step=args.step,horizon=args.horizon,hold=args.hold_steps,seed=seed,layout=layout,
                    shorten_after=args.shorten_after,
                    success=result[0],steps=result[1],peak_m=result[2],nearest_m=result[3],
                    first_close=result[4],close_near=result[5],close_error_m=result[6],
                    close_error_deg=result[7])),flush=True)
        finally:
            env.close()


if __name__=="__main__":
    main()
