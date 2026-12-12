"""Compare the same-batch prompt templates and direct vs routed policy on calibration frames."""
import csv, json, shutil
from pathlib import Path
import numpy as np
import torch
import eval15 as x
import exp14_c_multiview_serving as c
from exp14_b2_lightweight_and_holdout import load_lightweight_payload_into_policy

root=Path(__file__).resolve().parent
x.res=root/"calibration"
x.res.mkdir(exist_ok=True)
# Keep all staged configuration copies separate from the main experiment.
x.root=x.res
srv,c=x.server()
assert (x.res/"sha256.json").read_bytes()==(root/"results/sha256.json").read_bytes()
policy=c.public_policy(c.STAGED_BASE,"libero_goal",horizon=8,center_crop=True)
cfg,model,head,prop,proc=policy
views=json.loads((x.prev/"results/exp14_a_selected_views.json").read_text())
langs=[c.get_task(i)[0].language for i in range(4)]
pools=[c.load_real_requests([v]*4, max_frames=2) for v in views]
rows=[]

def processed(array):
    return np.stack([c.ev.process_action(a.copy(),"mergevla") for a in array])

def compare(a,b):
    assert a.shape==b.shape==(8,7) and np.isfinite(a).all() and np.isfinite(b).all()
    diff=np.abs(a[:,:6]-b[:,:6])
    return [float(diff.mean()),float(diff.max()),int(np.count_nonzero((a[:,6]>0)!=(b[:,6]>0)))]

def payload(i,j):
    name=("light" if i==j else "ablation")+f"_proj_headtail_T{i}_V{j}_n16.pt"
    return torch.load(x.prev/"models"/name,map_location="cpu",weights_only=False)

with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
    for method in ["goal","task","anchor","compose"]:
        for j in range(1,5):
            for fi in range(2):
                reqs=[]
                for i in range(1,5):
                    route={"goal":"goal","task":f"T{i}V{i}","anchor":f"mix{i}{i}","compose":f"mix{i}{j}"}[method]
                    reqs.append(dict(pools[j-1][f"T{i}"][fi],task=route))
                short=srv.infer_batch(reqs)
                long=srv.infer_batch([dict(req,prompt=f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to {lang.lower()}?<|im_end|>\n<|im_start|>assistant\n") for req,lang in zip(reqs,langs)])
                for i,req in enumerate(reqs,1):
                    if method!="goal":
                        motor=payload(i,i)
                        if method in ("anchor","compose"):
                            motor["projector"]=payload(1,i if method=="anchor" else j)["projector"]
                        load_lightweight_payload_into_policy(policy,motor)
                    obs={"full_image":req["front"],"wrist_image":req["wrist"],"state":req["proprio"].copy()}
                    direct=processed(c.ev.get_action(cfg,model,obs,langs[i-1],proc,head,prop,False))
                    a,b=processed(short[i-1]),processed(long[i-1])
                    rows.append([method,i,j,fi,*compare(a,direct),*compare(a,b)])
        print("DONE",method,len(rows),flush=True)
with (x.res/"actions.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow("method task view frame direct_mae direct_max direct_flips prompt_mae prompt_max prompt_flips".split())
    w.writerows(rows)
print("CALIBRATION",len(rows),np.array([r[4:] for r in rows]).mean(0),flush=True)
