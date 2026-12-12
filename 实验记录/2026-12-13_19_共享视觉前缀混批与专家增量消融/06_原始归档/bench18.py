"""Four-task forward benchmark. Time synchronous calls from GPU inputs to GPU action chunks."""
import copy
import json
import statistics
import time
import torch
import numpy as np
from evaluate18 import root, setup, private, combine, load_backbone, write
from merge16 import sha


def prepare(api,policies):
    from sim18 import make_env, reset, initial, seeds
    batches = [[] for _ in seeds]
    for i,(_,model,_,_,proc) in enumerate(policies):
        task = f'T{i+1}'
        ce,lang,_ = make_env(i)
        prompt = f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to {lang.lower()}?<|im_end|>\n<|im_start|>assistant\n"
        try:
            for j,state in enumerate(np.load(root/f'inputs/{task}.npy')):
                reset(ce,seeds[j])
                obs,h = initial(ce,state,i)
                r = json.loads((root/f'results/A_{task}_{j//4*4:02}.json').read_text())[j%4]
                assert tuple(r[k] for k in ['state_sha','settled_sha','wrist_sha','front_sha']) == h
                req = dict(task=task,prompt=prompt,proprio=api.native_state(obs),
                           front=api.ev.resize_image_for_policy(api.ev.get_libero_image(obs),224),
                           wrist=api.ev.resize_image_for_policy(api.ev.get_libero_wrist_image(obs),224))
                batches[j].append(api.prepare_mixed_vlm_inputs([req],proc,model))
        finally:
            ce.close()
    return batches


def prefix(tower,x,n):
    x = tower.norm_pre(tower.patch_drop(tower._pos_embed(tower.patch_embed(x))))
    for i in range(n):
        x = tower.blocks[i](x)
    return x


def suffix(tower,x,n):
    # Match timm's intermediate layer selection at len(blocks)-2.
    for i in range(n,len(tower.blocks)):
        x = tower.blocks[i](x)
        if i == len(tower.blocks)-2:
            result = x[:,tower.num_prefix_tokens:]
    return result


def mixed_features(vbs,inputs,level):
    pixels = torch.cat([arg[3] for arg in inputs],dim=0)
    assert pixels.shape == (4,12,224,224)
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


def timed(api,policies,batch,depth):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = forward(api,policies,batch,depth)
    torch.cuda.synchronize()
    ms = (time.perf_counter()-start)*1000
    return ms,out


def benchmark(api,policies,batches,level):
    times = {'serial':[], 'mixed':[]}
    checks = []
    visits = []
    hooks = []
    for i,p in enumerate(policies):
        vb = p[1].vision_backbone
        for k,tower in enumerate((vb.featurizer,vb.fused_featurizer)):
            for idx in (0,20):
                def track(mod,args,i=i,k=k,idx=idx):
                    visits.append((i,k,idx,len(args[0])))
                hooks.append(tower.blocks[idx].register_forward_pre_hook(track))
    for j,batch in enumerate(batches):
        x = forward(api,policies,batch,0)
        if not j:
            assert sorted(visits) == sorted([(i,k,idx,1) for i in range(4) for k in (0,1) for idx in (0,20)]*2)
            visits.clear()
        y = forward(api,policies,batch,level)
        if not j:
            expected = [(i,k,20,1) for i in range(4) for k in (0,1)] + [(0,k,0,4) for k in (0,1)]
            assert sorted(visits) == sorted(expected*2)
            for hook in hooks:
                hook.remove()
            print('ROUTING PASS',level)
        for i,(_,model,_,_,_) in enumerate(policies):
            key = f'T{i+1}'
            a,b = [model._unnormalize_actions(out[i][0].float().cpu().numpy(),unnorm_key=key) for out in (x,y)]
            diff = np.abs(a-b)
            assert diff.shape == (8,7) and np.isfinite(diff).all()
            checks.append(dict(task=key,seed=180120+j,mae=float(diff.mean()),max_abs=float(diff.max()),
                               flips=int(((a[:,-1]>.5)!=(b[:,-1]>.5)).sum())))
    for j in range(32):
        for path in (['mixed','serial'] if (j+j//8)%2 else ['serial','mixed']):
            elapsed,_ = timed(api,policies,batches[j%8],level if path=='mixed' else 0)
            times[path].append(elapsed)
    print(level, {k:statistics.median(v) for k,v in times.items()}, max(r['max_abs'] for r in checks),
          sum(r['flips'] for r in checks))
    return dict(times=times,checks=checks)


def main():
    assert __debug__
    api,policy,c,manifest = setup('bench')
    # Models stay resident for matched serial vs batched execution. No memory-saving claim.
    cfg,model,head,prop,proc = policy
    policies = [policy]
    for _ in range(3):
        policies.append((copy.copy(cfg),copy.deepcopy(model),copy.deepcopy(head),copy.deepcopy(prop),proc))
    # deepcopy keeps the original timm forward closure. Bind every tower explicitly.
    for p in policies:
        vb = p[1].vision_backbone
        for tower in (vb.featurizer,vb.fused_featurizer):
            tower.forward = lambda x, t=tower: t.get_intermediate_layers(x,n={len(t.blocks)-2})[0]
    assert len({p[1].vision_backbone.featurizer.blocks[20].attn.qkv.weight.data_ptr() for p in policies}) == 4
    states = [private(i+1,p,manifest,c)[0] for i,p in enumerate(policies)]
    print('RESIDENT',torch.cuda.memory_allocated())
    for _ in range(100):
        if all((root/f'logs/lane{i}.exit').is_file() and
               (root/f'logs/lane{i}.exit').read_text().strip()=='0' for i in [1,2]):
            break
        time.sleep(3)
    else:
        raise TimeoutError('Rollout lanes have not exited cleanly')
    batches = prepare(api,policies)
    print('INPUTS',len(batches))
    result = dict(code=sha(Path(__file__)),gpu=torch.cuda.get_device_name(),samples={})
    for level in [1,2]:
        name = f'V{level}L0'
        for policy,a in zip(policies,states):
            load_backbone(policy[1],combine(a,c,name))
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            result['samples'][name] = benchmark(api,policies,batches,level)
        write(root/'results/bench.json',result)
    print('COMPLETE',sha(root/'results/bench.json'))


if __name__ == '__main__':
    from pathlib import Path
    main()
