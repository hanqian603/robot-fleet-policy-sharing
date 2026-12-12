"""Audit all four live policies, timed calls, matches and familywise tests on CPU."""
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from run19 import tasks, methods, hash_fields, is_prefix

code = Path(__file__).resolve().parent
exp = code.parent
raw = exp/'06_原始归档'
out = exp/'03_实验数据'
results = raw/'results'
seeds = list(range(190120,190170))


def archive(n):
    return next(exp.parent.glob(f'2026-12-*_{n}_*'))/'06_原始归档'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def inputs():
    assert (raw/'logs/prepare.exit').read_text().strip()=='0'
    refs = set()
    for n in (15,16,17,18):
        for path in (archive(n)/'inputs').glob('T?.npy'):
            refs.update(sha(x.tobytes()) for x in np.load(path))
    hashes = {}
    for task in tasks:
        official = load(raw/f'inputs/{task}_official.json')
        assert len(set(official))==50 and official==load(archive(16)/f'inputs/{task}_official.json')
        refs.update(official)
        mat = np.load(raw/f'inputs/{task}.npy')
        assert mat.shape==(50,79) and np.isfinite(mat).all()
        for seed,state in zip(seeds,mat):
            h = sha(state.tobytes())
            assert hashes.setdefault(seed,h)==h
    assert len(set(hashes.values()))==50 and refs.isdisjoint(hashes.values())
    return hashes


def designs():
    path = results/'design.json'
    d = load(path)
    assert d['methods']==methods and d['seeds']==seeds and len(d['hashes'])==16
    for name,h in d['hashes'].items():
        assert sha((raw/name).read_bytes())==h
        if '/' not in name:
            assert sha((code/name).read_bytes())==h
            if name not in ('sim19.py','run19.py','protocol19.txt'):
                assert sha((archive(18)/name).read_bytes())==h
    for i in range(4):
        prior = load(archive(18)/f'results/design_T{i+1}.json')
        assert prior['sources']==d['sources'][i] and prior['C']==d['C']
    assert d['goal']==load(archive(16)/'results/weights.json')['sources']['staged_base/goal/model.safetensors']
    assert (raw/'logs/run.exit').read_text().strip()=='0'
    log = (raw/'logs/run.log').read_text(encoding='utf8')
    for key in ('LOCKED','COMPLETE'):
        assert key+' '+sha(path.read_bytes()) in log
    weights = {m:load(results/f'weights_{m}.json') for m in methods}
    for m,w in weights.items():
        assert w['shared']==(m not in ('A','S')) and w['resident']>0
        if m=='A':
            continue
        assert w['elements']==477165088 and re.fullmatch('[0-9a-f]{64}',w['hash'])
        assert (w['changed_keys']==0)==(m in ('S','M'))
    assert weights['S']['hash']==weights['M']['hash']
    assert len({w['hash'] for m,w in weights.items() if m!='A'})==6
    return weights,log


def check_record(x,m,j,hashes,physical):
    rows = x['rows']
    assert len(rows)==4 and 1<=len(x['times'])<=38
    actions = np.array(x['first'])
    assert actions.shape==(4,8,7) and np.isfinite(actions).all()
    assert x['elapsed_s']>0 and x['peak']>0
    for i,r in enumerate(rows):
        t,s = tasks[i],seeds[j]
        assert (r['method'],r['task'],r['view'],r['seed'])==(m,t,'V'+t[1],s)
        assert type(r['success']) is int and r['success'] in [0,1]
        assert type(r['steps']) is int and 1<=r['steps']<=300
        assert r['state_sha']==hashes[s]
        for field in hash_fields:
            key = (s,field,t if field=='front_sha' else None)
            assert re.fullmatch('[a-f0-9]{64}',r[field])
            assert physical.setdefault(key,r[field])==r[field],key
    assert len({r['front_sha'] for r in rows})==4
    assert len(x['times'])==math.ceil(max(r['steps'] for r in rows)/8)
    for n,q in enumerate(x['times']):
        mask = sum(1<<i for i,r in enumerate(rows) if r['steps']>n*8)
        assert 0<mask==q['mask']<=15
        assert 0<q['model_ms']<=q['service_ms']<60000
    assert sum(q['service_ms'] for q in x['times'])<=1000*x['elapsed_s']


def collect():
    hashes = inputs()
    weights,log = designs()
    rows,metrics,first,calls,physical = [],[],{},[],{}
    files = set(results.glob('*_[0-9][0-9].json'))
    lines = [x for x in log.splitlines() if x.startswith('BATCH ')]
    for m in methods:
        group = []
        for j,s in enumerate(seeds):
            p = results/f'{m}_{j:02}.json'
            files.remove(p)
            x = load(p)
            check_record(x,m,j,hashes,physical)
            group.append(x)
            rows.extend(x['rows'])
            wins = [r['success'] for r in x['rows']]
            assert lines.pop(0).startswith(f'BATCH {m} {j} {wins} {len(x["times"])} ')
            for k,q in enumerate(x['times']):
                calls.append(dict(method=m,seed=s,call=k+1,size=q['mask'].bit_count(),**q))
            assert x['peak']>=weights[m]['resident']
        first[m] = np.array([x['first'] for x in group])
        metrics.append(profile(m,group,weights[m]))
    assert not files and not lines and len(rows)==1600
    assert len({(r['task'],r['method'],r['seed']) for r in rows})==1600
    return rows,metrics,calls,first


def profile(m,group,info):
    ts = [q for x in group for q in x['times']]
    four = [q for q in ts if q['mask']==15]
    chunks = sum(q['mask'].bit_count() for q in ts)
    def rate(xs,key,n):
        return 1000*n/sum(q[key] for q in xs)
    return dict(method=m,chunks=chunks,calls=len(ts),four_calls=len(four),
                four_model_chunks_s=rate(four,'model_ms',4*len(four)),
                four_service_chunks_s=rate(four,'service_ms',4*len(four)),
                four_service_p50_ms=float(np.median([q['service_ms'] for q in four])),
                four_service_p95_ms=float(np.percentile([q['service_ms'] for q in four],95)),
                first_service_p50_ms=float(np.median([x['times'][0]['service_ms'] for x in group])),
                service_chunks_s=rate(ts,'service_ms',chunks),
                sim_chunks_s=chunks/sum(x['elapsed_s'] for x in group),
                resident_gib=info['resident']/2**30,
                peak_gib=max(x['peak'] for x in group)/2**30)


def paired(rows,review):
    y = {(r['task'],r['seed'],r['method']):r['success'] for r in rows}
    assert len(y)==len(rows)==1600
    pairs = [dict(task=t,seed=s,**{m:y[t,s,m] for m in methods}) for t in tasks for s in seeds]
    a = {m:np.array([r[m] for r in pairs]).reshape(4,50) for m in methods}
    totals = []
    for m in methods:
        counts = a[m].sum(axis=1)
        assert counts.tolist()==review['counts'][m]
        loss = int((a['A']-a[m]).sum(axis=1).max())
        totals.append(dict(method=m,**dict(zip(tasks,counts.tolist())),total=int(counts.sum()),
                           pct=counts.sum()/2,worst_loss_pp=2*loss))
    tests = review['tests']
    assert len(tests)==28
    assert [(r['ref'],r['task']) for r in tests]==[(m,t) for m in methods if m!='M' for t in tasks]
    for r in tests:
        dif = (a['M']-a[r['ref']])[tasks.index(r['task'])]
        assert (int(sum(dif>0)),int(sum(dif<0)))==(r['wins'],r['losses'])
        # Distribution of the signed net wins, computed without large enumerations.
        dist = np.array([1.])
        for _ in dif[dif!=0]:
            dist = np.convolve(dist,[.5,0,.5])
        domain = np.arange(len(dist))-len(dist)//2
        assert r['p']==float(dist[np.abs(domain)>=abs(dif.sum())].sum())
        r['delta_pp'] = int(dif.sum())*2
    for r in tests:
        adj = max(q['p']*sum(z['p']>=q['p'] for z in tests) for q in tests if q['p']<=r['p'])
        assert min(1,adj)==r['holm']
    return pairs,totals,tests


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    rows,metrics,calls,first = collect()
    write('episodes.csv',rows)
    result = subprocess.check_output([sys.executable,str(code/'review19.py'),str(out/'episodes.csv')])
    pairs,totals,tests = paired(rows,json.loads(result))
    (exp/'04_运行日志/review.json').write_bytes(result.replace(b'\r\n',b'\n'))
    write('matched.csv',pairs)
    write('success.csv',totals)
    write('paired.csv',tests)
    write('timing.csv',metrics)
    write('calls.csv',calls)
    diff = np.abs(first['S']-first['M'])
    print('First chunk postprocessing MAE, maximum, gripper disagreements:',
          diff.mean(),diff.max(),int((diff[:,:,:,-1]>0).sum()))
    print('PASS 400 cohorts, 1600 episodes, 28 tests,',len(calls),'timed calls')
    for r in totals:
        print(r['method'],*[r[t] for t in tasks],r['total'])
    print('Holm < .05',[(r['ref'],r['task'],r['delta_pp']) for r in tests if r['holm']<.05])
    return pairs,totals,tests,metrics


if __name__=='__main__':
    main()
