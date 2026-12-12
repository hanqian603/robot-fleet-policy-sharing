"""Four live LIBERO tasks. See protocol19.txt for interventions and timing."""
import copy
import gc
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from evaluate16 import read, write
from evaluate18 import setup, private, combine, shared, load_backbone, root

methods = ['A','S','M','B','D1','D2','D3','D4']
tasks = ['T1','T2','T3','T4']
results = root/'results'
hash_fields = ['state_sha','settled_sha','wrist_sha','front_sha']


def is_prefix(k):
    return k.startswith('vision_backbone.') and shared(k,2,0)


def make_prefix(name,states,goal,mean):
    # Replacing one expert with Goal leaves every other coefficient at 1/4.
    out = {}
    different = 0
    h = hashlib.sha256()
    for k in sorted(mean):
        if not is_prefix(k):
            continue
        if name == 'B':
            x = goal[k]
        else:
            src = [a[k] if name!=f'D{i+1}' else goal[k] for i,a in enumerate(states)]
            x = ((src[0].float()+src[1].float()+src[2].float()+src[3].float())*.25).to(mean[k].dtype)
        assert x.isfinite().all()
        different += int(not x.equal(mean[k]))
        h.update(k.encode())
        h.update(x.contiguous().view(torch.uint8).numpy().tobytes())
        out[k] = x
    assert len(out)==444 and (different==0)==(name in ('S','M'))
    return out, dict(hash=h.hexdigest(),changed_keys=different,elements=sum(x.numel() for x in out.values()))


def tie(policies):
    first = policies[0][1]
    for _,model,_,_,_ in policies[1:]:
        for attr,n in [('featurizer',16),('fused_featurizer',18)]:
            a,b = [getattr(m.vision_backbone,attr) for m in (first,model)]
            b.patch_embed = a.patch_embed
            for i in range(n):
                b.blocks[i] = a.blocks[i]
        model.projector = first.projector
        model.action_queries = first.action_queries


def prepare_weights(name,policies,states,goal,mean):
    if name=='M':
        tie(policies)
    mixed = name not in ('A','S')
    pref,info = ({},{}) if name=='A' else make_prefix(name,states,goal,mean)
    for p,a in zip(policies,states):
        sd = dict(a) if name=='A' else combine(a,mean,'V2L0')
        sd.update(pref)
        load_backbone(p[1],sd)
    sd = [p[1].state_dict() for p in policies]
    for k in mean:
        ptr = {x[k].data_ptr() for x in sd}
        assert len(ptr)==(1 if mixed and shared(k,2,0) else 4), k
    del sd
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    info.update(resident=torch.cuda.memory_allocated(),shared=mixed)
    return info


def mixed_features(vbs,inputs,level):
    pixels = torch.cat([arg[3] for arg in inputs],dim=0)
    assert pixels.shape == (len(vbs),12,224,224)
    features = [[] for _ in vbs]
    for camera in pixels.split(6,dim=1):
        parts = [[] for _ in vbs]
        for channel,attr,n in zip(camera.split(3,dim=1),('featurizer','fused_featurizer'),(level*8,level*9)):
            y = prefix(getattr(vbs[0],attr),channel,n)
            for i,vb in enumerate(vbs):
                parts[i].append(suffix(getattr(vb,attr),y[i:i+1],n))
        for i,p in enumerate(parts):
            features[i].append(torch.cat(p,dim=2))
    return [torch.cat(p,dim=1) for p in features]


def forward(api,policies,inputs,level):
    vbs = [p[1].vision_backbone for p in policies]
    if level:
        features = mixed_features(vbs,inputs,level)
    outputs = []
    for i,(_,model,head,prop,_) in enumerate(policies):
        ids,mask,lbl,pix,props,lens,keys = inputs[i]
        vb = vbs[i]
        if level:
            assert 'forward' not in vars(vb)
            vb.forward = lambda x: features[i]
        try:
            hidden = api.multiview_vlm_batched_forward(model,ids,mask,lbl,pix,lens,keys)
            outputs.append(head.predict_action(hidden,proprio=props,proprio_projector=prop))
        finally:
            if level:
                del vb.forward
    return outputs


def infer(api,policies,batch,active,prompts,mixed):
    start = time.perf_counter()
    inputs = []
    current = [policies[i] for i in active]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        for i,p in zip(active,current):
            obs = batch[i][0]
            req = dict(task=tasks[i],prompt=prompts[i],proprio=api.native_state(obs),
                       front=api.ev.resize_image_for_policy(api.ev.get_libero_image(obs),224),
                       wrist=api.ev.resize_image_for_policy(api.ev.get_libero_wrist_image(obs),224))
            inputs.append(api.prepare_mixed_vlm_inputs([req],p[4],p[1]))
        torch.cuda.synchronize()
        ready = time.perf_counter()
        pred = forward(api,current,inputs,2 if mixed else 0)
        torch.cuda.synchronize()
        end = time.perf_counter()
        actions = {}
        for i,p,x in zip(active,current,pred):
            a = p[1]._unnormalize_actions(x[0].float().cpu().numpy(),unnorm_key=tasks[i])
            assert a.shape==(8,7) and np.isfinite(a).all()
            actions[i] = [api.ev.process_action(y.copy(),'mergevla').tolist() for y in a]
    return actions,dict(mask=sum(1<<i for i in active),model_ms=1000*(end-ready),
                        service_ms=1000*(time.perf_counter()-start))


def cohort(name,j,pipes,api,policies,prompts,warmup):
    from sim19 import seeds
    for i,p in enumerate(pipes):
        p.send((j,i))
    batch = [read(p) for p in pipes]
    rows = [dict(method=name,task=t,view=f'V{i+1}',seed=seeds[j],**dict(zip(hash_fields,batch[i][1])))
            for i,t in enumerate(tasks)]
    if name!='A':
        ref = json.loads((results/f'A_{j:02}.json').read_text())['rows']
        for r,x in zip(rows,ref):
            assert all(x[k]==r[k] for k in r if k!='method')
    active = list(range(4))
    mixed = name not in ('A','S')
    if warmup:
        for _ in range(3):
            infer(api,policies,batch,active,prompts,mixed)
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    start = time.perf_counter()
    while active:
        actions,metrics = infer(api,policies,batch,active,prompts,mixed)
        times.append(metrics)
        if len(times)==1:
            first = [actions[i] for i in active]
        for i in active:
            pipes[i].send(actions[i])
        for i in active:
            batch[i] = read(pipes[i])
            _,_,steps,done,ok = batch[i]
            if done:
                rows[i].update(steps=steps,success=ok)
        active = [i for i in active if not batch[i][3]]
    duration = time.perf_counter()-start
    record = dict(rows=rows,times=times,elapsed_s=duration,peak=torch.cuda.max_memory_allocated(),first=first)
    write(results/f'{name}_{j:02}.json',record)
    print('BATCH',name,j,[r['success'] for r in rows],len(times),round(duration,3))


def main():
    from sim19 import worker,seeds
    from safetensors.torch import load_file
    from merge16 import goal,sha
    while not (root/'logs/prepare.exit').exists():
        time.sleep(3)
    assert (root/'logs/prepare.exit').read_text().strip()=='0'
    names = ['protocol19.txt','sim19.py','run19.py','env.sh','merge16.py','evaluate16.py','evaluate18.py','bench18.py']
    names += [str(p.relative_to(root)) for p in sorted((root/'inputs').glob('T*'))]
    assert len(names)==16
    api,policy,mean,manifest = setup('19')
    cfg,model,head,prop,proc = policy
    policies = [policy]
    for _ in range(3):
        policies.append((copy.copy(cfg),copy.deepcopy(model),copy.deepcopy(head),copy.deepcopy(prop),proc))
    for p in policies:
        vb = p[1].vision_backbone
        for tower in (vb.featurizer,vb.fused_featurizer):
            tower.forward = lambda x, t=tower: t.get_intermediate_layers(x,n={len(t.blocks)-2})[0]
    states,sources = zip(*(private(i+1,p,manifest,mean) for i,p in enumerate(policies)))
    base = load_file(str(goal/'model.safetensors'))
    design = dict(methods=methods,seeds=list(seeds),sources=list(sources),gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__,C=manifest['outputs']['C'],goal=manifest['sources']['staged_base/goal/model.safetensors'],
                  hashes={n:sha(root/n) for n in names})
    target = results/'design.json'
    if target.exists():
        assert json.loads(target.read_text())==design
    else:
        assert not list(results.glob('*.json'))
        write(target,design)
    print('LOCKED',sha(target))
    ctx = mp.get_context('spawn')
    pipes,procs = [],[]
    try:
        for i in range(4):
            parent,child = ctx.Pipe()
            p = ctx.Process(target=worker,args=(child,i),daemon=True)
            p.start()
            child.close()
            pipes.append(parent)
            procs.append(p)
        langs = [read(p) for p in pipes]
        assert len(set(langs))==4
        print('READY',langs)
        prompts = [f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to {lang.lower()}?<|im_end|>\n<|im_start|>assistant\n" for lang in langs]
        for name in methods:
            todo = [j for j in range(len(seeds)) if not (results/f'{name}_{j:02}.json').exists()]
            if not todo and name!='M':
                continue
            info = prepare_weights(name,policies,states,base,mean)
            if not todo:
                continue
            print('WEIGHTS',name,info)
            write(results/f'weights_{name}.json',info)
            for j in todo:
                cohort(name,j,pipes,api,policies,prompts,j==todo[0])
    finally:
        for p in pipes:
            try:
                p.send(None)
            except OSError:
                pass
        for p in procs:
            p.join(timeout=12)
    assert all(p.exitcode==0 for p in procs)
    print('COMPLETE',sha(target))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    import torch
    from bench18 import prefix,suffix
    main()
