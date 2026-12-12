"""Run all 16 module interventions on matched T2/V2 simulator starts."""
import json
import multiprocessing as mp
import shutil
from pathlib import Path

from evaluate16 import install, read, rollout, write

root = Path(__file__).resolve().parent
old = root.parent / 'exp16-backbone-20261212'
modules = ['vision_backbone', 'projector', 'language_model', 'action_queries']
order = ['1111', '0000', '1000', '0100', '0010', '0001', '0111', '1011',
         '1101', '1110', '1100', '1010', '1001', '0110', '0101', '0011']


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    from merge16 import sha, prev, experts, goal
    import torch
    from safetensors.torch import load_file
    assert sorted(order) == [f'{i:04b}' for i in range(16)]
    env = old/'results/environment.json'
    lock = old/'results/weights.json'
    assert sha(env) == 'ae6ca5d88113cd322059ab7dee0cdafaedd034dcfded3407a6f2309c0dc693d1'
    assert sha(lock) == '18fc9eaf5c9070a3a51c0b2fd0e7352f02a625ccb9f8e69d61d57998aee58b81'
    environment = json.loads(env.read_text())
    for dep, signature in environment['dependencies'].items():
        assert sha(root.parent.parent/dep) == signature, dep
    for script in ['merge16.py','evaluate16.py','env.sh']:
        assert sha(root/script) == environment['scripts'][script], script
    manifest = json.loads(lock.read_text())
    expert = experts[1]
    sources = {}
    for name in ['model.safetensors','action_head--checkpoint.pt','proprio_projector--checkpoint.pt','dataset_statistics.json']:
        path = expert/name
        sources[name] = sha(path)
        assert sources[name] == manifest['sources'][str(path.relative_to(prev))]
    mean = old/'weights/C.safetensors'
    assert sha(mean) == manifest['outputs']['C']
    a, c = load_file(str(expert/'model.safetensors')), load_file(str(mean))
    assert a.keys() == c.keys() and len(a) == 982
    group = {k: modules.index(k.split('.')[0]) for k in a}
    counts = {m: dict(keys=0, changed=0, elements=0, different=0) for m in modules}
    for k, idx in group.items():
        assert a[k].shape == c[k].shape and a[k].dtype == c[k].dtype
        row = counts[modules[idx]]
        diff = int((a[k] != c[k]).sum())
        row['keys'] += 1
        row['changed'] += int(diff > 0)
        row['elements'] += a[k].numel()
        row['different'] += diff
    print('MODULES', counts)
    assert all(r['different'] > 0 for r in counts.values())
    from sim17 import worker, seeds, prepare
    import exp14_c_multiview_serving as api
    if not (root/'inputs/T2.npy').exists():
        prepare(1)
    names = ['env.sh','merge16.py','evaluate16.py','sim17.py','evaluate17.py','protocol17.txt','inputs/T2.npy','inputs/T2_official.json']
    record = dict(sources=sources, C=manifest['outputs']['C'], weights16=sha(lock), env16=sha(env),
                  hashes={n:sha(root/n) for n in names}, modules=modules, counts=counts, order=order,
                  seeds=list(seeds), gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    target = root/'results/design.json'
    if target.exists():
        assert json.loads(target.read_text()) == record
    else:
        assert not list(target.parent.glob('*_T2_*.json'))
        write(target,record)
    print('LOCKED',sha(target))
    api.ev.set_seed_everywhere(7)
    base = root/'goal17'
    if not base.exists():
        shutil.copytree(goal,base,symlinks=True,ignore=shutil.ignore_patterns('*.back.*','__pycache__'))
    policy = api.public_policy(base,'libero_goal',horizon=8,center_crop=True)
    cfg, model, head, prop, proc = policy
    for dest, fname in [(head,'action_head--checkpoint.pt'),(prop,'proprio_projector--checkpoint.pt')]:
        install(dest,torch.load(expert/fname,map_location='cpu',weights_only=True))
    model.norm_stats['T2'] = json.loads((expert/'dataset_statistics.json').read_text())['T2']
    cfg.expert_name = cfg.unnorm_key = 'T2'
    ctx = mp.get_context('spawn')
    pipes, procs = [], []
    try:
        for _ in range(4):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker,args=(child,1),daemon=True)
            p.start()
            child.close()
            pipes.append(parent)
            procs.append(p)
        langs = [read(p) for p in pipes]
        assert len(set(langs)) == 1
        print('READY',langs[0])
        for bits in order:
            sd = {k: (a if bits[idx] == '1' else c)[k] for k,idx in group.items()}
            alias = 'language_model.lm_head.weight'
            if alias in model.state_dict() and alias not in sd:
                sd[alias] = sd['language_model.model.embed_tokens.weight']
            install(model,sd)
            method = {'1111':'A','0000':'C'}.get(bits,'M'+bits)
            print('CONFIG',bits,method)
            rollout(2,method,pipes,langs[0],api,policy,torch,seeds)
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except OSError:
                pass
        for p in procs:
            p.join(timeout=8)
    assert all(p.exitcode == 0 for p in procs)
    print('COMPLETE',sha(target))


if __name__ == '__main__':
    main()
