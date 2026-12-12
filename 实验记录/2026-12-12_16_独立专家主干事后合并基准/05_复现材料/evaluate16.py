"""Matched-view LIBERO rollout. One homogeneous task, four seeds per batch."""
import json, multiprocessing as mp, shutil, sys, time
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
results=root/"results"


def read(pipe):
    if not pipe.poll(240): raise TimeoutError("Simulator stalled")
    return pipe.recv()


def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def install(module,sd):
    module.load_state_dict(sd,strict=True)
    for key,value in module.state_dict().items():
        assert value.equal(sd[key].to(value)),key
    module.eval()


def rollout(t,method,pipes,lang,c,policy,torch,seeds):
    from PIL import Image
    cfg,model,head,prop,proc=policy
    tk=f"T{t}"
    prompt=f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to {lang.lower()}?<|im_end|>\n<|im_start|>assistant\n"
    for start in range(0,len(seeds),4):
        path=results/f"{method}_{tk}_{start:02}.json"
        if path.exists():continue
        ts=time.monotonic()
        for i,p in enumerate(pipes):p.send((start+i,t-1))
        batch=[read(p) for p in pipes]
        rows=[]
        for i,(o,h,*_) in enumerate(batch):
            rows.append(dict(method=method,task=tk,view=f"V{t}",seed=seeds[start+i],
                    state_sha=h[0],settled_sha=h[1],wrist_sha=h[2],front_sha=h[3]))
        if method!="A":
            ref=json.loads((results/f"A_{tk}_{start:02}.json").read_text())
            for row,r in zip(rows,ref):
                assert all(r[k]==v for k,v in row.items() if k!="method")
        active=list(range(4))
        while active:
            reqs=[]
            for i in active:
                o=batch[i][0]
                reqs.append(dict(task=tk,prompt=prompt,
                    front=c.ev.resize_image_for_policy(c.ev.get_libero_image(o),224),
                    wrist=c.ev.resize_image_for_policy(c.ev.get_libero_wrist_image(o),224),
                    proprio=c.native_state(o)))
            # Pad with copies and discard their predictions to fix the batch shape.
            reqs.extend([reqs[-1]]*(4-len(active)))
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                ids,mask,lbl,pix,props,lens,keys=c.prepare_mixed_vlm_inputs(reqs,proc,model)
                mh=c.multiview_vlm_batched_forward(model,ids,mask,lbl,pix,lens,keys)
                out=head.predict_action(mh,proprio=props,proprio_projector=prop)
                arr=out.float().cpu().numpy()
                preds=[model._unnormalize_actions(a,unnorm_key=tk) for a in arr]
            if method=="A" and start==0 and batch[0][2]==0:
                Image.fromarray(reqs[0]["front"]).save(root/f"frames/{tk}.png")
                checks=[]
                for req,pred in zip(reqs,preds):
                    obs=dict(full_image=req["front"],wrist_image=req["wrist"],state=req["proprio"].copy())
                    direct=np.asarray(c.ev.get_action(cfg,model,obs,lang,proc,head,prop,True))
                    diff=np.abs(direct-pred)
                    checks.append(dict(mae=float(diff.mean()),maximum=float(diff.max()),
                         flips=int(((direct[:,-1]>.5)!=(pred[:,-1]>.5)).sum())))
                print("NATIVE",tk,checks)
                write(results/f"native_{tk}.json",checks)
            for i,a in zip(active,preds):
                assert a.shape==(8,7) and np.isfinite(a).all()
                pipes[i].send([c.ev.process_action(x.copy(),"mergevla").tolist() for x in a])
            for i in active:
                batch[i]=read(pipes[i])
                _,_,steps,done,ok=batch[i]
                if done:rows[i].update(steps=steps,success=ok)
            active=[i for i in active if not batch[i][3]]
        write(path,rows)
        print("BATCH",tk,method,start,[r["success"] for r in rows],round(time.monotonic()-ts,2))


def evaluate(t,c,policy,torch,manifest,verified):
    from merge16 import goal,experts,prev,dest,sha
    from sim16 import worker,seeds
    from safetensors.torch import load_file
    from peft import PeftModel
    tk=f"T{t}"
    cfg,model,head,prop,proc=policy
    expert=experts[t-1]
    pipes,procs=[],[]
    ctx=mp.get_context("spawn")
    for _ in range(4):
        parent,child=ctx.Pipe()
        p=ctx.Process(target=worker,args=(child,t-1),daemon=True)
        p.start()
        child.close()
        pipes.append(parent)
        procs.append(p)
    try:
        def check(p):
            if p not in verified:
                expected=manifest["outputs"][p.stem] if p.parent==dest else manifest["sources"][str(p.relative_to(prev))]
                assert sha(p)==expected,p
                verified.add(p)
            return p
        def private(f):
            return torch.load(check(expert/f),map_location="cpu",weights_only=True)
        install(head,private("action_head--checkpoint.pt"))
        install(prop,private("proprio_projector--checkpoint.pt"))
        model.norm_stats[tk]=json.loads(check(expert/"dataset_statistics.json").read_text())[tk]
        cfg.expert_name=cfg.unnorm_key=tk
        langs=[read(p) for p in pipes]
        assert len(set(langs))==1
        print("READY",tk,langs[0])
        for method in "ABCDEFGH":
            if all((results/f"{method}_{tk}_{s:02}.json").exists() for s in range(0,len(seeds),4)):continue
            if method in "ABH":
                p=(expert if method=="A" else goal)/"model.safetensors"
            else:
                p=dest/(f"G{t}.safetensors" if method=="G" else f"{method}.safetensors")
            sd=load_file(str(check(p)))
            alias="language_model.lm_head.weight"
            if alias in model.state_dict() and alias not in sd:
                sd[alias]=sd["language_model.model.embed_tokens.weight"]
            install(model,sd)
            del sd
            if method=="H":
                adapter=expert/"selected-adapter"
                for file in ("adapter_model.safetensors","adapter_config.json"): check(adapter/file)
                with torch.no_grad():model.action_queries.weight.copy_(private("action_queries.pt"))
                wrapped=PeftModel.from_pretrained(model,str(adapter),is_trainable=False).eval()
                assert wrapped.get_base_model() is model
                n=sum("lora_A" in k for k in model.state_dict())
                assert n>0
                print("PRIVATE LORA",tk,n)
            rollout(t,method,pipes,langs[0],c,policy,torch,seeds)
            if method=="H":
                assert wrapped.unload() is model
                del wrapped
    finally:
        for p in pipes:
            try:p.send(None)
            except (BrokenPipeError,OSError):pass
        for p in procs:p.join(timeout=8)


def main(tasks):
    for stage in ("merge","prepare"):
        f=root/f"logs/{stage}.exit"
        while not f.is_file():time.sleep(3)
        assert f.read_text().strip()=="0",stage
    import torch
    import exp14_c_multiview_serving as c
    from merge16 import goal,sha
    c.ev.set_seed_everywhere(7)
    base=root/f"goal_{tasks[0]}"
    if not base.exists():
        shutil.copytree(goal,base,symlinks=True,ignore=shutil.ignore_patterns("*.back.*","__pycache__"))
    manifest=json.loads((results/"weights.json").read_text())
    assert manifest["protocol"]==sha(root/"protocol.txt")
    policy=c.public_policy(base,"libero_goal",horizon=8,center_crop=True)
    verified=set()
    for t in tasks:evaluate(t,c,policy,torch,manifest,verified)
    print("COMPLETE",tasks)

if __name__=="__main__":
    main(list(map(int,sys.argv[1:])))
