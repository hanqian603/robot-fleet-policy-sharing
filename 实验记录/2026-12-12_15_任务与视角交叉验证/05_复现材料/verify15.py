"""Validate the raw Exp 15 factorial design and rebuild summaries.

Use python verify15.py in the archive. Run without -O. No fitting or checkpoint
selection occurs here. A cluster is one physical scene across all tasks/views.
"""
import csv
import hashlib
import itertools as it
import json
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required. Do not use -O.")
base = Path(__file__).resolve().parents[1]
raw = base / "06_原始归档"
out = base / "03_实验数据"
out.mkdir(exist_ok=True)
methods = ["goal", "task", "anchor", "compose"]
tasks = ["T1","T2","T3","T4"]
views = ["V1","V2","V3","V4"]
seeds = list(range(150120,150128))
axes = list(it.product(tasks,views))
subsets = {
    "all": axes,
    "diagonal": [(t,v) for t,v in axes if t[1]==v[1]],
    "donor_T1": [(t,v) for t,v in axes if t=="T1"],
    "target_diag": [(t,v) for t,v in axes if t!="T1" and t[1]==v[1]],
    "target_cross": [(t,v) for t,v in axes if t!="T1" and t[1]!=v[1]],
}


def write(name,rows):
    with (out/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def validate_states():
    known=set()
    fresh={}
    for t in tasks:
        official=json.loads((raw/f"inputs/{t}_official.json").read_text())
        assert len(official)==50
        known.update(official)
        x=np.load(raw/f"inputs/{t}.npy",allow_pickle=False)
        assert x.shape==(8,79) and np.isfinite(x).all()
        for s,state in zip(seeds,x):
            h=digest(state)
            assert fresh.setdefault(s,h)==h
    assert len(set(fresh.values()))==8 and not set(fresh.values()) & known
    return fresh


def verify(rows, fresh, expected_seeds=seeds):
    data, settled, wrist, front = {}, {}, {}, {}
    for row in rows:
        m,t,v,s=row["method"],row["task"],row["view"],int(row["seed"])
        key=m,t,v,s
        assert key not in data, ("duplicate",key)
        assert int(row["success"]) in [0,1] and 1<=int(row["steps"])<=300
        assert row["state_sha"]==fresh[s], key
        for field, group, d in [("settled_sha",s,settled),("wrist_sha",s,wrist),
                                ("front_sha",(s,v),front)]:
            h=row[field]
            assert len(h)==64 and d.setdefault(group,h)==h, (field,key)
        motor="goal" if m=="goal" else f"{t}V{t[1]}"
        visual={"goal":"goal","task":motor,"compose":f"T1{v}","anchor":f"T1V{t[1]}"}[m]
        assert row["motor_source"]==motor and row["visual_source"]==visual, key
        data[key]=int(row["success"])
    assert set(data)==set(it.product(methods,tasks,views,expected_seeds)), "missing or extra cell"
    assert all(len({front[s,v] for v in views})==4 for s in expected_seeds)
    return data


def read():
    rows=[]
    for stage in ("prepare","eval","anchor"):
        assert (raw/f"logs/{stage}.exit").read_text().strip()=="0"
    for sub,arms in [("results",{"task","compose","goal"}),("control",{"anchor"})]:
        with (raw/sub/"episodes.csv").open(newline="") as f:
            tab=list(csv.DictReader(f))
        snapshots=[]
        for path in sorted((raw/sub).glob("15*_V*.json")):
            batch=json.loads(path.read_text())
            assert len(batch)==4 and all(r["method"] in arms for r in batch)
            assert all(path.stem==f"{r['seed']}_{r['view']}_{r['method']}" for r in batch)
            snapshots.extend([{k:str(v) for k,v in r.items()} for r in batch])
        assert tab==snapshots and len(tab)==128*len(arms)
        rows.extend(tab)
    assert (raw/"results/sha256.json").read_bytes()==(raw/"control/sha256.json").read_bytes()
    return rows


def cluster_p(deltas):
    # Paired two-sided enumeration under a symmetric, independent scene effect null.
    observed=abs(sum(deltas))
    n_extreme=sum(abs(sum(a*b for a,b in zip(signs,deltas)))>=observed
                  for signs in it.product([-1,1],repeat=len(deltas)))
    return n_extreme/2**len(deltas)


def summarize(y):
    def total(m,cells):
        return sum(y[m,t,v,s] for t,v in cells for s in seeds)
    write("cells.csv",[dict(method=m,task=t,view=v,successes=total(m,[(t,v)]),n=len(seeds))
                       for m in methods for t,v in axes])
    aggregate=[]
    for label,cells in subsets.items():
        aggregate.append(dict(subset=label,n=len(cells)*len(seeds),
                              **{m:total(m,cells) for m in methods}))
    write("subsets.csv",aggregate)
    for r in aggregate: print(r)
    comparisons=[]
    for label,a,b in [("target_cross","compose","task"),("target_cross","compose","anchor"),
                      ("target_cross","anchor","task"),("target_cross","compose","goal"),
                      ("target_cross","task","goal"),("target_diag","compose","task"),
                      ("donor_T1","compose","task"),("donor_T1","anchor","task"),
                      ("diagonal","anchor","compose")]:
        cells=subsets[label]
        d=[[y[a,t,v,s]-y[b,t,v,s] for t,v in cells] for s in seeds]
        sums=list(map(sum,d))
        w=sum(row.count(1) for row in d)
        l=sum(row.count(-1) for row in d)
        n=len(cells)*len(seeds)
        comparisons.append(dict(subset=label,method=a,reference=b,n=n,wins=w,losses=l,
            ties=n-w-l,delta_pp=round(100*(w-l)/n,3),scene_signflip_p=cluster_p(sums),
            **{f"s{s}":value for s,value in zip(seeds,sums)}))
    write("paired.csv",comparisons)
    for r in comparisons[:3]: print(r)
    split=[dict(seed=s,task_id=t,view=v,subset="donor_T1" if t=="T1" else
            ("target_diag" if t[1]==v[1] else "target_cross"),
            **{m:y[m,t,v,s] for m in methods}) for s in seeds for t,v in axes]
    write("matched.csv",split)



def validate_calibration():
    assert (raw/"logs/calibration.exit").read_text().strip()=="0"
    assert (raw/"results/sha256.json").read_bytes()==(raw/"calibration/sha256.json").read_bytes()
    with (raw/"calibration/actions.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    expected=set(it.product(methods,range(1,5),range(1,5),range(2)))
    assert len(rows)==128 and {(r["method"],int(r["task"]),int(r["view"]),int(r["frame"])) for r in rows}==expected
    table=[]
    for metric in ["direct","prompt"]:
        vals=np.array([float(r[metric+"_mae"]) for r in rows])
        assert np.isfinite(vals).all()
        table.append(dict(comparison=metric,n=len(rows),mean_motion_mae=round(float(vals.mean()),8),
                          max_frame_mae=round(float(vals.max()),8),
                          max_motion_delta=max(float(r[metric+"_max"]) for r in rows),
                          gripper_flips=sum(int(r[metric+"_flips"]) for r in rows)))
    write("calibration.csv",table)
    print("Calibration:",table)

if __name__=="__main__":
    validate_calibration()
    rows=read()
    fresh=validate_states()
    y=verify(rows,fresh)
    write("episodes.csv",rows)
    summarize(y)
    print("PASS: 384 primary and 128 supplementary episodes. 8 scene blocks.")
