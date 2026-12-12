"""Verify raw provenance and paired outcomes, then rebuild all tables on CPU."""
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

code = Path(__file__).resolve().parent
exp = code.parent
raw = exp/'06_原始归档'
out = exp/'03_实验数据'
results = raw/'results'
tasks = ['T1','T2','T3','T4']
methods = ['A','B']+[f'V{i}L{j}' for i in range(4) for j in range(4)]
seeds = list(range(180120,180128))
fields = ['state_sha','settled_sha','wrist_sha','front_sha']


def old(n):
    return next(exp.parent.glob(f'2026-12-12_{n}_*' if n<17 else '2026-12-13_17_*'))/'06_原始归档'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def write(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def inputs():
    assert (raw/'logs/prepare.exit').read_text().strip()=='0'
    reference = old(16)
    w = load(reference/'results/weights.json')
    prev = set()
    for n in [15,16,17]:
        for path in (old(n)/'inputs').glob('T?.npy'):
            prev.update(digest(x.tobytes()) for x in np.load(path))
    hashes = {}
    for task in tasks:
        official = load(raw/f'inputs/{task}_official.json')
        assert len(set(official))==50 and official==load(reference/f'inputs/{task}_official.json')
        prev.update(official)
        mat = np.load(raw/f'inputs/{task}.npy')
        assert mat.shape==(8,79) and np.isfinite(mat).all()
        for seed,state in zip(seeds,mat):
            h=digest(state.tobytes())
            assert hashes.setdefault(seed,h)==h
    assert len(set(hashes.values()))==8 and set(hashes.values()).isdisjoint(prev)
    return hashes


def designs():
    reference = old(16)
    w = load(reference/'results/weights.json')
    for t in range(1,5):
        p = results/f'design_T{t}.json'
        d = load(p)
        assert d['seeds']==seeds and d['methods']==methods
        assert d['weights16']==sha(reference/'results/weights.json')
        assert d['env16']==sha(reference/'results/environment.json')
        assert d['C']==w['outputs']['C']==load(old(17)/'results/design.json')['C']
        assert len(d['sources'])==4
        for k,h in d['sources'].items():
            assert h==w['sources'][f'models/fullft_T{t}_V{t}/'+k]
        for k,h in d['hashes'].items():
            assert h==sha(raw/k),k
            if '/' not in k:
                assert h==sha(code/k)
        assert len(d['hashes'])==8
        lane = 1 if t in (2,3) else 2
        assert (raw/f'logs/lane{lane}.exit').read_text().strip()=='0'
        log = (raw/f'logs/lane{lane}.log').read_text(encoding='utf8')
        for tag in ['LOCKED','COMPLETE']:
            assert f'{tag} {t} {sha(p)}' in log
        assert log.count(f'BATCH T{t} ')==36
        if t==1:
            counts = d['counts']
        assert d['counts']==counts
    # Independently count inclusion of patch embeddings, blocks and full-tower extras.
    for m in methods[2:]:
        v,l = int(m[1]),int(m[3])
        keys = 7 + 220*v + 4*(v>0) + 21*(v==3) + 96*l + 2*(l==3)
        assert counts[m][0]==keys,(m,counts[m])
    assert counts['V3L3']==[982,1252553792]
    return counts


def validate(rows,hashes):
    seen,physical,views = set(),{},{}
    for r in rows:
        m,t,s = r['method'],r['task'],r['seed']
        assert m in methods and t in tasks and s in seeds and r['view']=='V'+t[1]
        assert (m,t,s) not in seen
        seen.add((m,t,s))
        assert type(r['success']) is int and r['success'] in (0,1)
        assert type(r['steps']) is int and 1<=r['steps']<=300
        assert r['state_sha']==hashes[s]
        for k in fields:
            assert re.fullmatch('[a-f0-9]{64}',r[k])
            key = (s,k,t if k=='front_sha' else None)
            assert physical.setdefault(key,r[k])==r[k],key
        views.setdefault(s,set()).add(r['front_sha'])
    assert len(seen)==576 and all(len(v)==4 for v in views.values())


def episodes():
    files = set(results.glob('*_T?_??.json'))
    rows = []
    for t in tasks:
        lane = 1 if t in ('T2','T3') else 2
        log = (raw/f'logs/lane{lane}.log').read_text(encoding='utf8')
        for m in methods:
            for i in [0,4]:
                p = results/f'{m}_{t}_{i:02}.json'
                files.remove(p)
                batch = load(p)
                assert [r['seed'] for r in batch]==seeds[i:i+4]
                assert all((r['method'],r['task'])==(m,t) for r in batch)
                wins = [r['success'] for r in batch]
                assert f'BATCH {t} {m} {i} {wins} ' in log
                rows.extend(batch)
    assert not files
    validate(rows,inputs())
    return rows


def summary(rows,counts,stats):
    y = {(r['task'],r['seed'],r['method']):r['success'] for r in rows}
    matched = [dict(task=t,seed=s,**{m:y[t,s,m] for m in methods}) for t in tasks for s in seeds]
    arr = np.array([[r[m] for r in matched] for m in methods]).reshape(18,4,8)
    report = []
    for m,z in zip(methods,arr):
        delta = z-arr[0]
        sums = np.array([0])
        for d in delta.sum(axis=0):
            sums = np.concatenate([sums+d,sums-d])
        check = dict(counts=z.sum(axis=1).tolist(),total=int(z.sum()),
                     worst_loss_pp=float(-delta.sum(axis=1).min()*12.5),
                     wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                     p=float(np.mean(np.abs(sums)>=abs(delta.sum()))))
        assert stats[m]==check,m
        fraction = 100*counts[m][1]/counts['V3L3'][1] if m in counts else None
        report.append(dict(method=m,**dict(zip(tasks,check.pop('counts'))),**check,
                           mean_elements_pct=fraction))
    return matched,report


def benchmark():
    assert (raw/'logs/bench.exit').read_text().strip()=='0'
    data = load(results/'bench.json')
    assert 'COMPLETE '+sha(results/'bench.json') in (raw/'logs/bench.log').read_text(encoding='utf8')
    assert data['code']==sha(code/'bench18.py')==sha(raw/'bench18.py')
    assert set(data['samples'])=={'V1L0','V2L0'}
    records = []
    for m,b in data['samples'].items():
        times = b['times']
        assert set(times)=={'serial','mixed'}
        assert all(len(x)==32 and np.isfinite(x).all() and min(x)>0 for x in times.values())
        checks = b['checks']
        assert len(checks)==32
        assert {(x['task'],x['seed']) for x in checks}=={(t,s) for t in tasks for s in seeds}
        assert all(0<=x['mae']<=x['max_abs'] and x['flips'] in range(9) for x in checks)
        serial,mixed = [float(np.median(times[k])) for k in ['serial','mixed']]
        records.append(dict(method=m,serial_ms=serial,mixed_ms=mixed,speedup=serial/mixed,
                            serial_chunks_s=4000/serial,mixed_chunks_s=4000/mixed,
                            serial_p95_ms=float(np.percentile(times['serial'],95)),
                            mixed_p95_ms=float(np.percentile(times['mixed'],95)),
                            mae=float(np.mean([x['mae'] for x in checks])),
                            max_abs=max(x['max_abs'] for x in checks),flips=sum(x['flips'] for x in checks)))
    return records


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    counts = designs()
    rows = episodes()
    write('episodes.csv',rows)
    result = subprocess.check_output([sys.executable,str(code/'review18.py'),str(out/'episodes.csv')])
    stats = json.loads(result)
    matched,report = summary(rows,counts,stats)
    (exp/'04_运行日志/review.json').write_bytes(result.replace(b'\r\n',b'\n'))
    write('matched.csv',matched)
    write('summary.csv',report)
    checks = [x for t in tasks for x in load(results/f'native_{t}.json')]
    assert len(checks)==16
    print('Native mean absolute, max, flips:',np.mean([x['mae'] for x in checks]),
          max(x['maximum'] for x in checks),sum(x['flips'] for x in checks))
    for r in report:
        print(r['method'],*[r[t] for t in tasks],r['total'],r['worst_loss_pp'])
    timings = benchmark()
    write('benchmark.csv',timings)
    print(timings)
    print('PASS 576 episodes, 8 physical layouts, 18 methods, 2 latency probes')
    return report,matched,timings


if __name__=='__main__':
    main()
