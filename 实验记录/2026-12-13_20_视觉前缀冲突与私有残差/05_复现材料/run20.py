"""Four live LIBERO tasks. See protocol20.txt for interventions and timing."""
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

methods = ["A","N","H","M","P","Q","PQ","C","W","R"]
tasks = ['T1','T2','T3','T4']
results = root/'results'
hash_fields = ['state_sha','settled_sha','wrist_sha','front_sha']


def is_prefix(k):
    return k.startswith('vision_backbone.') and shared(k,2,0)


def block(k):
    return k.split('.blocks.')[0]+'.blocks.'+k.split('.blocks.')[1].split('.')[0] if '.blocks.' in k else None


def depth(name):
    return 0 if name in ('A','N') else 1 if name in ('H','W') else 2


def use_mean(k,name,excluded):
    if name=='A':
        return False
    if k.startswith('projector.'):
        return name not in ('P','PQ')
    if k.startswith('action_queries.'):
        return name not in ('Q','PQ')
    if not is_prefix(k) or name=='N':
        return False
    if name=='H':
        return shared(k,1,0)
    return block(k) not in excluded


def dispersion(states,goal):
    scores = {}
    for k in sorted(goal):
        if not is_prefix(k) or shared(k,1,0):
            continue
        b = block(k)
        assert b is not None
        d = torch.stack([a[k] for a in states]).cuda().float()-goal[k].cuda().float()
        row = scores.setdefault(b,[0.,0.])
        row[0] += (d-d.mean(0)).square().sum().item()
        row[1] += d.square().sum().item()
    assert len(scores)==17 and all(d>0 for _,d in scores.values())
    return {b:n/d for b,(n,d) in scores.items()}


def rewire(policies,name,excluded):
    # Undo a previous tie with a fresh module before installing private weights.
    first = policies[0][1]
    for _,model,_,_,_ in policies[1:]:
        for attr,n in [('featurizer',16),('fused_featurizer',18)]:
            a,b = [getattr(m.vision_backbone,attr) for m in (first,model)]
            stem = 'vision_backbone.'+attr+'.'
            if use_mean(stem+'patch_embed.proj.weight',name,excluded):
                b.patch_embed = a.patch_embed
            elif b.patch_embed is a.patch_embed:
                b.patch_embed = copy.deepcopy(a.patch_embed)
            for i in range(n):
                if use_mean(stem+f'blocks.{i}.attn.qkv.weight',name,excluded):
                    b.blocks[i] = a.blocks[i]
                elif b.blocks[i] is a.blocks[i]:
                    b.blocks[i] = copy.deepcopy(a.blocks[i])
        for attr in ('projector','action_queries'):
            layer = getattr(first,attr)
            if use_mean(attr+'.weight',name,excluded):
                setattr(model,attr,layer)
            elif layer is getattr(model,attr):
                setattr(model,attr,copy.deepcopy(layer))


# Single service loop: hooks use the ordered active task indices of the current call.
route = []


def attach_rank8(policies,states,mean):
    torch.manual_seed(200020)
    size = 0
    energy = [0.,0.]
    h = hashlib.sha256()
    count = 0
    for k in sorted(mean):
        if not is_prefix(k) or all(a[k].equal(mean[k]) for a in states):
            continue
        assert k.endswith('.weight')
        layer = policies[0][1].get_submodule(k[:-7])
        conv = isinstance(layer,torch.nn.Conv2d)
        assert conv or isinstance(layer,torch.nn.Linear),k
        assert all(p[1].get_submodule(k[:-7]) is layer for p in policies)
        if conv:
            assert layer.groups==1 and layer.padding==(0,0) and layer.dilation==(1,1)
        d = torch.stack([a[k] for a in states]).cuda().float()-mean[k].cuda().float()
        d = d.flatten(2)
        u,s,v = torch.svd_lowrank(d,q=24,niter=2)
        a = v[:,:,:8].to(torch.bfloat16).contiguous()
        b = (u[:,:,:8]*s[:,None,:8]).transpose(1,2).to(torch.bfloat16).contiguous()
        assert a.isfinite().all() and b.isfinite().all()
        energy[0] += (d-a.float().bmm(b.float()).transpose(1,2)).square().sum().item()
        energy[1] += d.square().sum().item()
        for x in (a,b):
            h.update(x.view(torch.uint8).cpu().numpy().tobytes())
            size += x.numel()

        def correction(module,args,out,left=a,right=b,image=conv):
            x = args[0]
            assert len(x)==len(route)
            if image:
                x = torch.nn.functional.unfold(x,module.kernel_size,stride=module.stride).transpose(1,2)
            if len(route)==4:
                z = x.bmm(left).bmm(right)
            else:
                z = x.bmm(torch.stack([left[i] for i in route])).bmm(torch.stack([right[i] for i in route]))
            if image:
                z = z.transpose(1,2).reshape_as(out)
            assert z.shape==out.shape
            return out+z.to(out.dtype)
        layer.register_forward_hook(correction)
        count += 1
    assert count==138 and 0<energy[0]<energy[1]
    return dict(matrices=count,private_elements=size,relative_sq_error=energy[0]/energy[1],factor_sha=h.hexdigest())


def prepare_weights(name,policies,states,goal,mean):
    scores = dispersion(states,goal) if name=='W' else {}
    excluded = sorted(scores,key=lambda b:(-scores[b],b))[:8]
    rewire(policies,name,excluded)
    chosen = {k:mean[k] for k in sorted(mean) if use_mean(k,name,excluded)}
    conflicts = 0
    changed = 0
    h = hashlib.sha256()
    for k in chosen:
        if name=='C' and is_prefix(k):
            base = goal[k].cuda()
            src = torch.stack([a[k] for a in states]).cuda()
            opposite = (src>base).any(0) & (src<base).any(0)
            conflicts += int(opposite.sum())
            changed += int((opposite & (mean[k].cuda()!=base)).sum())
            chosen[k] = torch.where(opposite,base,mean[k].cuda()).cpu()
            del base,src,opposite
        h.update(k.encode())
        h.update(chosen[k].contiguous().view(torch.uint8).numpy().tobytes())
    if name=='C':
        assert changed>0
    for p,a in zip(policies,states):
        load_backbone(p[1],{**a,**chosen})
    sd = [p[1].state_dict() for p in policies]
    for k in mean:
        ptr = {x[k].data_ptr() for x in sd}
        assert len(ptr)==(1 if k in chosen else 4), k
    del sd
    info = dict(mean_sha=h.hexdigest(),depth=depth(name),tied_keys=len(chosen),
                tied_elements=sum(x.numel() for x in chosen.values()),conflicts=conflicts,
                changed=changed,scores=scores,excluded=excluded)
    if name=='R':
        info.update(attach_rank8(policies,states,mean))
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    info.update(resident=torch.cuda.memory_allocated())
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
        route[:] = active
        pred = forward(api,current,inputs,mixed)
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
    from sim20 import seeds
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
    mixed = depth(name)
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
    from sim20 import worker,seeds
    from safetensors.torch import load_file
    from merge16 import goal,sha
    while not (root/'logs/prepare.exit').exists():
        time.sleep(3)
    assert (root/'logs/prepare.exit').read_text().strip()=='0'
    names = ['protocol20.txt','sim20.py','run20.py','env.sh','merge16.py','evaluate16.py','evaluate18.py','bench18.py']
    names += [str(p.relative_to(root)) for p in sorted((root/'inputs').glob('T*'))]
    assert len(names)==16
    api,policy,mean,manifest = setup('20')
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
            if not todo:
                continue
            info = prepare_weights(name,policies,states,base,mean)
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
