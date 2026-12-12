"""Audit the archived 2^4 design and independently check the statistical review."""
import csv
import hashlib
import json
import re
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

code = Path(__file__).resolve().parent
exp = code.parent
raw = exp/'06_原始归档'
out = exp/'03_实验数据'
prior = exp.parent/'2026-12-12_16_独立专家主干事后合并基准'/'06_原始归档'
previous = exp.parent/'2026-12-12_15_任务与视角交叉验证'/'06_原始归档'
seeds = list(range(170120,170140))
configs = [f'{i:04b}' for i in range(16)]
factors = 'VPLQ'
fields = ['state_sha','settled_sha','wrist_sha','front_sha']


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(name, rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def method(b):
    return {'1111':'A','0000':'C'}.get(b,'M'+b)


def inputs():
    design = raw/'results/design.json'
    d = load(design)
    assert digest(design.read_bytes()) == '41d32928cce620939ad40a4db498d1dea67ae1a1fb421d3ce34d8e414da4c278'
    assert d['seeds'] == seeds and sorted(d['order']) == configs
    assert d['modules'] == ['vision_backbone','projector','language_model','action_queries']
    assert sum(v['keys'] for v in d['counts'].values()) == 982
    for f,h in d['hashes'].items():
        assert digest((raw/f).read_bytes()) == h,f
        if '/' not in f:
            assert (code/f).read_bytes() == (raw/f).read_bytes(), f
    for name, key in [('weights','weights16'),('environment','env16')]:
        assert digest((prior/f'results/{name}.json').read_bytes()) == d[key]
    w = load(prior/'results/weights.json')
    assert d['C'] == w['outputs']['C']
    for file, sig in d['sources'].items():
        assert sig == w['sources']['models/fullft_T2_V2/'+file]
    audit = load(raw/'results/mean_audit.json')
    assert (raw/'logs/audit.exit').read_text().strip() == '0'
    assert digest((code/'audit17.py').read_bytes()) == audit['code'] == digest((raw/'audit17.py').read_bytes())
    assert audit['hashes'] == [w['sources'][f'models/fullft_T{i}_V{i}/model.safetensors'] for i in range(1,5)] + [d['C']]
    for module, dims in d['counts'].items():
        stats = audit['counts'][module]
        assert stats['mismatch'] == 0 and stats['max_abs'] == 0
        assert all(stats[k] == dims[k] for k in ('keys', 'elements'))
    refs = set(load(raw/'inputs/T2_official.json'))
    assert len(refs) == 50 and refs == set(load(prior/'inputs/T2_official.json'))
    for prev in [previous,prior]:
        refs.update(digest(x.tobytes()) for x in np.load(prev/'inputs/T2.npy'))
    mat = np.load(raw/'inputs/T2.npy')
    assert mat.shape == (20,79) and np.isfinite(mat).all()
    hashes = {s:digest(x.tobytes()) for s,x in zip(seeds,mat)}
    assert len(set(hashes.values())) == 20 and refs.isdisjoint(hashes.values())
    return hashes


def validate(rows, hashes):
    seen, physical = set(), {}
    for r in rows:
        b, s = r['bits'], r['seed']
        assert b in configs and s in seeds and (b,s) not in seen
        seen.add((b,s))
        assert (r['method'],r['task'],r['view']) == (method(b),'T2','V2')
        assert type(r['steps']) is int and 1 <= r['steps'] <= 300
        assert type(r['success']) is int and r['success'] in (0,1)
        assert r['state_sha'] == hashes[s]
        sig = tuple(r[k] for k in fields)
        assert all(re.fullmatch('[0-9a-f]{64}',v) for v in sig)
        assert physical.setdefault(s,sig) == sig
    assert len(seen) == 320


def episodes():
    hashes = inputs()
    log = (raw/'logs/eval.log').read_text(encoding='utf8')
    sig = digest((raw/'results/design.json').read_bytes())
    assert (raw/'logs/eval.exit').read_text().strip() == '0'
    assert 'LOCKED '+sig in log and 'COMPLETE '+sig in log
    order = load(raw/'results/design.json')['order']
    assert re.findall(r'^CONFIG (\d+) (\w+)$',log,re.M) == [(b,method(b)) for b in order]
    lines = [x for x in log.splitlines() if x.startswith('BATCH ')]
    files = set((raw/'results').glob('*_T?_??.json'))
    rows = []
    for b in order:
        for start in range(0,20,4):
            path = raw/f'results/{method(b)}_T2_{start:02}.json'
            files.remove(path)
            batch = load(path)
            assert [r['seed'] for r in batch] == seeds[start:start+4]
            wins = [r['success'] for r in batch]
            assert lines.pop(0).startswith(f'BATCH T2 {method(b)} {start} {wins} ')
            rows.extend(dict(bits=b,**r) for r in batch)
    assert not files and not lines
    validate(rows,hashes)
    return rows


def crosscheck(rows, review):
    """Check Kimi output using per-layout differences and sign enumeration."""
    assert (review['n_configs'],review['n_seeds'],review['n_rows']) == (16,20,320)
    lookup = {(r['bits'],r['seed']):r['success'] for r in rows}
    y = {i:np.array([lookup[b,s] for s in seeds]) for i,b in enumerate(configs)}
    assert review['group_success'] == {b:int(y[i].sum()) for i,b in enumerate(configs)}
    main = review['main_comparisons']
    assert len(main) == 8
    pairs, effects = [], []
    for i,m in enumerate(factors):
        bit = 8 >> i
        for j,(one,zero) in enumerate([(bit,0),(15,15-bit)]):
            x = main[2*i+j]
            assert (x['module'], x['A'], x['B']) == (m, configs[one], configs[zero])
            assert (x['A_success'],x['B_success']) == (y[one].sum(),y[zero].sum())
            dif = y[one]-y[zero]
            wins, losses = int(sum(dif>0)), int(sum(dif<0))
            assert (wins,losses) == (x['discordant_A_only'],x['discordant_B_only'])
            sums = np.array([0],dtype=np.int8)
            for delta in dif[dif!=0]:
                sums = np.concatenate([sums+int(delta),sums-int(delta)])
            p = float(np.mean(np.abs(sums) >= abs(dif.sum())))
            assert p == x['p_mcnemar_exact_2sided']
            pairs.append(dict(module=m,one=x['A'],zero=x['B'],wins=wins,losses=losses,
                              delta_pp=5*(wins-losses),p=p,holm=x['p_holm']))
        delta = np.mean([y[k|bit]-y[k] for k in y if not k&bit],axis=0)
        effects.append(dict(term=m,pp=float(sum(delta)*5)))
    for pair in pairs:
        adj = max(q['p']*sum(r['p']>=q['p'] for r in pairs) for q in pairs if q['p']<=pair['p'])
        assert pair['holm'] == min(adj,1)
    for i,j in combinations(range(4),2):
        a,b = 8 >> i,8 >> j
        delta = np.mean([y[k|a|b]-y[k|a]-y[k|b]+y[k] for k in y if not k&(a|b)],axis=0)
        effects.append(dict(term=factors[i]+'×'+factors[j],pp=float(sum(delta)*5)))
    other = {**review['main_effects_pp'],**review['two_way_interactions_pp']}
    assert len(other) == 10 and all(abs(other[r['term']]-r['pp'])<1e-9 for r in effects)
    return pairs, effects


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    rows = episodes()
    write('episodes.csv',rows)
    text = subprocess.check_output([sys.executable,str(code/'review17.py'),str(out/'episodes.csv')]).decode('utf8').replace('\r\n','\n')
    review = json.loads(text)
    pairs,effects = crosscheck(rows,review)
    checks = load(raw/'results/native_T2.json')
    assert len(checks) == 4 and all(0 <= r['mae'] <= r['maximum'] and r['flips'] in range(9) for r in checks)
    print('Native MAE, max, flips',np.mean([r['mae'] for r in checks]),max(r['maximum'] for r in checks),sum(r['flips'] for r in checks))
    write('paired.csv',pairs)
    write('effects.csv',effects)
    write('success.csv',[dict(bits=b,private=''.join(m for m,v in zip(factors,b) if v=='1') or '-',
                             successes=n,trials=20,pct=5*n) for b,n in review['group_success'].items()])
    matched = [dict(seed=s,**{r['bits']:r['success'] for r in rows if r['seed']==s}) for s in seeds]
    write('matched.csv',matched)
    joint = [r['seed'] for r in matched if r['1010'] and not (r['1000'] or r['0010'])]
    counts = load(raw/'results/design.json')['counts']
    n = sum(r['elements'] for r in counts.values())
    averaged = counts['projector']['elements'] + counts['action_queries']['elements']
    print('V+L successes missed by both single restorations',len(joint),joint)
    print('P+Q elements',averaged,n,100*averaged/n)
    (exp/'04_运行日志/review.json').write_text(text,newline='\n',encoding='utf8')
    print(review['group_success'])
    for p in pairs: print(p)
    print(effects)
    print('PASS 320 episodes, 20 matched layouts, 16 conditions, 8 paired tests, 10 descriptive effects')


if __name__ == '__main__':
    main()
