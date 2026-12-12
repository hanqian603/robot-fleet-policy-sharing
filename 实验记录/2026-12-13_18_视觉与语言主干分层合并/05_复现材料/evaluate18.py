"""Run one lane of the fixed layer-depth screen. See protocol18.txt."""
import json
import multiprocessing as mp
import shutil
import sys
from pathlib import Path
from evaluate16 import install, read, rollout, write

root = Path(__file__).resolve().parent
old = root.parent / 'exp16-backbone-20261212'
methods = ['A','B'] + [f'V{v}L{l}' for v in range(4) for l in range(4)]


def shared(key, v, l):
    if key.startswith('vision_backbone.'):
        if '.blocks.' in key:
            depth = 9 if '.fused_featurizer.' in key else 8
            return int(key.split('.')[3]) < v * depth
        return v > 0 if '.patch_embed.' in key else v == 3
    if key.startswith('language_model.'):
        if '.layers.' in key:
            return int(key.split('.')[3]) < l * 8
        return l == 3
    assert key.startswith(('projector.', 'action_queries.'))
    return True


def combine(a, c, name):
    assert name in methods[2:]
    v,l = int(name[1]),int(name[3])
    return {k:c[k] if shared(k,v,l) else a[k] for k in a}


def load_backbone(model,sd):
    alias = 'language_model.lm_head.weight'
    if alias in model.state_dict() and alias not in sd:
        sd = dict(sd)
        sd[alias] = sd['language_model.model.embed_tokens.weight']
    install(model,sd)


def setup(lane):
    if not __debug__:
        raise RuntimeError('Assertions required')
    from merge16 import sha, prev, experts, goal
    import torch
    from safetensors.torch import load_file
    env = old/'results/environment.json'
    lock = old/'results/weights.json'
    assert sha(env) == 'ae6ca5d88113cd322059ab7dee0cdafaedd034dcfded3407a6f2309c0dc693d1'
    assert sha(lock) == '18fc9eaf5c9070a3a51c0b2fd0e7352f02a625ccb9f8e69d61d57998aee58b81'
    environment = json.loads(env.read_text())
    for dep, signature in environment['dependencies'].items():
        assert sha(root.parent.parent/dep) == signature, dep
    for script in ['merge16.py','evaluate16.py','env.sh']:
        assert sha(root/script) == environment['scripts'][script]
    manifest = json.loads(lock.read_text())
    mean = old/'weights/C.safetensors'
    assert sha(mean) == manifest['outputs']['C']
    assert sha(goal/'model.safetensors') == manifest['sources']['staged_base/goal/model.safetensors']
    c = load_file(str(mean))
    assert len(c)==982
    import exp14_c_multiview_serving as api
    api.ev.set_seed_everywhere(7)
    base = root/f'goal_{lane}'
    if not base.exists():
        shutil.copytree(goal,base,symlinks=True,ignore=shutil.ignore_patterns('*.back.*','__pycache__'))
    policy = api.public_policy(base,'libero_goal',horizon=8,center_crop=True)
    return api,policy,c,manifest


def private(t, policy, manifest, c):
    from merge16 import sha, prev, experts
    import torch
    from safetensors.torch import load_file
    cfg,model,head,prop,proc = policy
    expert = experts[t-1]
    tk = f'T{t}'
    sources = {}
    for name in ['model.safetensors','action_head--checkpoint.pt','proprio_projector--checkpoint.pt','dataset_statistics.json']:
        path = expert/name
        sources[name] = sha(path)
        assert sources[name] == manifest['sources'][str(path.relative_to(prev))]
    a = load_file(str(expert/'model.safetensors'))
    assert a.keys() == c.keys()
    for k in a:
        assert a[k].shape == c[k].shape and a[k].dtype == c[k].dtype
        if k.startswith(('vision_backbone.', 'language_model.')) and '.blocks.' not in k and '.layers.' not in k:
            if '.patch_embed.' not in k:
                assert torch.equal(a[k],c[k]), k
    for dest, fname in [(head,'action_head--checkpoint.pt'),(prop,'proprio_projector--checkpoint.pt')]:
        install(dest,torch.load(expert/fname,map_location='cpu',weights_only=True))
    model.norm_stats[tk] = json.loads((expert/'dataset_statistics.json').read_text())[tk]
    cfg.expert_name = cfg.unnorm_key = tk
    return a,sources


def evaluate(t,api,policy,c,manifest):
    import torch
    from merge16 import goal, sha
    from safetensors.torch import load_file
    from sim18 import worker, seeds
    model = policy[1]
    a,sources = private(t,policy,manifest,c)
    names = ['env.sh','merge16.py','evaluate16.py','sim18.py','evaluate18.py','protocol18.txt',
             f'inputs/T{t}.npy',f'inputs/T{t}_official.json']
    counts = {}
    for name in methods[2:]:
        sd = combine(a,c,name)
        keys = [k for k in sd if sd[k] is c[k]]
        counts[name] = [len(keys),sum(c[k].numel() for k in keys)]
    record = dict(sources=sources, C=manifest['outputs']['C'], weights16=sha(old/'results/weights.json'),
                  env16=sha(old/'results/environment.json'), hashes={n:sha(root/n) for n in names},
                  counts=counts, methods=methods, seeds=list(seeds), gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    target = root/f'results/design_T{t}.json'
    if target.exists():
        assert json.loads(target.read_text()) == record
    else:
        assert not list(target.parent.glob(f'*_T{t}_*.json'))
        write(target,record)
    print('LOCKED',t,sha(target))
    ctx = mp.get_context('spawn')
    pipes, procs = [], []
    try:
        for _ in range(4):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker,args=(child,t-1),daemon=True)
            p.start()
            child.close()
            pipes.append(parent)
            procs.append(p)
        langs = [read(p) for p in pipes]
        assert len(set(langs)) == 1
        print('READY',langs[0])
        for name in methods:
            if name == 'A':
                sd = a
            elif name == 'B':
                sd = load_file(str(goal/'model.safetensors'))
            else:
                sd = combine(a,c,name)
            load_backbone(model,sd)
            rollout(t,name,pipes,langs[0],api,policy,torch,seeds)
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except OSError:
                pass
        for p in procs:
            p.join(timeout=8)
    assert all(p.exitcode == 0 for p in procs)
    print('COMPLETE',t,sha(target))


if __name__ == '__main__':
    assert (root/'logs/prepare.exit').read_text().strip() == '0'
    args = setup(sys.argv[1])
    for task in sys.argv[1:]:
        evaluate(int(task), *args)
