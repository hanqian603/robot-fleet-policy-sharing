"""Experiment 15. Fully crossed simulator evaluation on frozen weight files."""
import csv, hashlib, json, multiprocessing as mp, os, shutil, time
from pathlib import Path
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parent
prev=root.parent/"exp14-viewpoint-20261209"
res=root/"results"
fields="method task view seed success steps state_sha settled_sha wrist_sha front_sha visual_source motor_source".split()
methods=["task","compose","goal"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()


def server():
    import torch
    import exp14_c_multiview_serving as c
    from exp14_b2_lightweight_and_holdout import head_tail_state
    c.ev.set_seed_everywhere(7)
    c.STAGED_BASE=root/"goal"
    if not c.STAGED_BASE.exists():
        shutil.copytree(prev/"staged_base/goal",c.STAGED_BASE,symlinks=True,ignore=shutil.ignore_patterns("*.back.*","__pycache__"))
    srv=c.MultiViewSelectiveServer(use_vislora=False)
    goal_key=next(k for k in srv.shared_model.norm_stats if k in {"libero_goal","libero_goal_no_noops"})
    payload={"projector":srv.tpl_vis_proj.state_dict(),"proprio":srv.tpl_proprio.state_dict(),
             "head_tail":head_tail_state(srv.tpl_head),"stats":srv.shared_model.norm_stats[goal_key]}
    srv.register_payload("goal",payload)
    manifest={}
    for i,j in [(1,1),(2,2),(3,3),(4,4),(1,2),(1,3),(1,4)]:
        prefix="light" if i==j else "ablation"
        p=prev/"models"/f"{prefix}_proj_headtail_T{i}_V{j}_n16.pt"
        data=torch.load(p,map_location="cpu",weights_only=False)
        assert (data["task_label"],data["view_id"],data["n_demos"],data["variant"])==(f"T{i}",f"V{j}",16,"proj_headtail")
        manifest[p.name]=sha(p)
        srv.register_payload(f"T{i}V{j}",data)
    for i in range(1,5):
        for j in range(1,5):
            k=f"mix{i}{j}"
            base=f"T{i}V{i}"
            srv.vis_projectors[k]=srv.vis_projectors[f"T1V{j}"]
            srv.proprio_projectors[k]=srv.proprio_projectors[base]
            srv.late_heads[k]=srv.late_heads[base]
            srv.shared_model.norm_stats[k]=srv.shared_model.norm_stats[base]
    for p in [*prev.glob("scripts/exp14_*.py"),prev/"results/exp14_a_selected_views.json",
              *[c.STAGED_BASE/name for name in ("model.safetensors","action_head--checkpoint.pt","proprio_projector--checkpoint.pt","dataset_statistics.json")]]:
        manifest[p.name]=sha(p)
    old=res/"sha256.json"
    if old.exists(): assert json.loads(old.read_text())==manifest
    old.write_text(json.dumps(manifest,indent=2))
    print("LOADED",goal_key,torch.cuda.get_device_name(0),flush=True)
    return srv,c


def get(pipe):
    if not pipe.poll(150): raise TimeoutError("No simulator response")
    return pipe.recv()


def main():
    from sim15 import worker,seeds
    assert (root/"logs/prepare.exit").read_text().strip()=="0"
    pipes=[]
    processes=[]
    ctx=mp.get_context("spawn")
    for i in range(4):
        parent,child=ctx.Pipe()
        p=ctx.Process(target=worker,args=(child,i),daemon=True)
        p.start()
        child.close()
        pipes.append(parent)
        processes.append(p)
    try:
        srv,c=server()
        languages=[get(pipe) for pipe in pipes]
        print(languages,flush=True)
        started=time.monotonic()
        initial={}
        first={}
        count=0
        for s,seed in enumerate(seeds):
            for j in range(4):
                for n in range(3):
                    method=methods[(n+s+j)%3]
                    path=res/f"{seed}_V{j+1}_{method}.json"
                    if path.exists():
                        rows=json.loads(path.read_text())
                        assert len(rows)==4
                    else:
                        for pipe in pipes: pipe.send((s,j))
                        rows=[]
                        batch=[get(pipe) for pipe in pipes]
                        for i,(o,h,*_) in enumerate(batch):
                            motor="goal" if method=="goal" else f"T{i+1}V{i+1}"
                            visual=f"T1V{j+1}" if method=="compose" else motor
                            rows.append(dict(method=method,task=f"T{i+1}",view=f"V{j+1}",seed=seed,
                                state_sha=h[0],settled_sha=h[1],wrist_sha=h[2],front_sha=h[3],
                                visual_source=visual,motor_source=motor))
                            if s==0 and n==0:
                                Image.fromarray(c.ev.get_libero_image(o)).save(root/f"frames/T{i+1}_V{j+1}.png")
                        active=list(range(4))
                        while active:
                            reqs=[]
                            for i in active:
                                o=batch[i][0]
                                k=f"mix{i+1}{j+1}" if method=="compose" else rows[i]["motor_source"]
                                reqs.append(dict(task=k,prompt=f"In: What action should the robot take to {languages[i].lower()}?\nOut:",
                                    front=c.ev.resize_image_for_policy(c.ev.get_libero_image(o),224),
                                    wrist=c.ev.resize_image_for_policy(c.ev.get_libero_wrist_image(o),224),
                                    proprio=c.native_state(o)))
                            preds=srv.infer_batch(reqs)
                            for i,out in zip(active,preds):
                                assert out.shape==(8,7) and np.isfinite(out).all()
                                actions=[c.ev.process_action(a,"mergevla").tolist() for a in out]
                                if i==0 and j==0 and batch[i][2]==0 and method!="goal":
                                    assert np.array_equal(first.setdefault(seed,actions),actions)
                                pipes[i].send(actions)
                            for i in active:
                                batch[i]=get(pipes[i])
                                obs,_,steps,finished,ok=batch[i]
                                if finished:
                                    rows[i].update(success=ok,steps=steps)
                            active=[i for i in active if not batch[i][3]]
                    for r in rows:
                        state=(r["state_sha"],r["settled_sha"],r["wrist_sha"])
                        key=(r["task"],seed)
                        assert initial.setdefault(key,state)==state, (r,initial[key])
                        assert initial.setdefault((*key,j),r["front_sha"])==r["front_sha"]
                    if not path.exists():
                        temp=path.with_suffix(".tmp")
                        temp.write_text(json.dumps(rows,indent=2))
                        temp.replace(path)
                    count+=4
                    print(f"{count}/384 {seed} V{j+1} {method} {[r['success'] for r in rows]} {time.monotonic()-started:.1f}s",flush=True)
        allrows=[r for f in sorted(res.glob("15*_V*.json")) for r in json.loads(f.read_text())]
        assert len(allrows)==384
        with (res/"episodes.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(allrows)
        print("COMPLETE",len(allrows))
    finally:
        for pipe in pipes:
            try: pipe.send(None)
            except (BrokenPipeError, OSError): pass
        for p in processes: p.join(timeout=5)


if __name__=="__main__":
    main()
