"""Rebuild local tables from raw files. Run without python -O."""
from pathlib import Path
import csv,hashlib,json,re,subprocess,sys
import numpy as np
from exp16_review import compare_pair

code=Path(__file__).resolve().parent
exp=code.parent
raw=exp/"06_原始归档"
out=exp/"03_实验数据"
results=raw/"results"
seeds=range(160120,160140)
tasks=["T1","T2","T3","T4"]
methods="ABCDEFGH"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(name,rows):
    with (out/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs():
    manifest=read(results/"weights.json")
    assert manifest["protocol"]==digest((raw/"protocol.txt").read_bytes())
    assert manifest["code"]==digest((raw/"merge16.py").read_bytes())
    assert digest((results/"weights.json").read_bytes()) in (raw/"logs/merge.log").read_text()
    assert len(manifest["sources"])==29 and len(set(manifest["outputs"].values()))==8
    assert len(read(results/"audit.json")["checks"])==4
    private=read(results/"private_check.json")
    assert [r["task"] for r in private]==[1,2,3,4]
    for r in private:
        assert r["active_adapters_per_layer"]==1 and r["restored"]
        assert r["layers"]==383 and r["matched_tensors"]==767
    assert (raw/"check_private16.py").read_bytes()==(code/"check_private16.py").read_bytes()
    for name in ("merge","prepare","audit2","eval1","eval3","private2","provenance"):
        assert (raw/f"logs/{name}.exit").read_text().strip()=="0"
    for name,expected in read(results/"environment.json")["scripts"].items():
        assert digest((raw/name).read_bytes())==expected
        assert (raw/name).read_bytes()==(code/name).read_bytes()
    for worker,ids in (("eval1",[1,2]),("eval3",[3,4])):
        log=(raw/f"logs/{worker}.log").read_text(encoding="utf8")
        assert f"COMPLETE {ids}" in log and log.count("BATCH T")==80
        for t in ids:
            assert f"PRIVATE LORA T{t} 383" in log
    hashes={}
    for t in tasks:
        old=exp.parent/"2026-12-12_15_任务与视角交叉验证"/f"06_原始归档/inputs/{t}.npy"
        other=set(read(raw/f"inputs/{t}_official.json"))
        assert len(other)==50
        if old.exists():other.update(digest(s.tobytes()) for s in np.load(old))
        mat=np.load(raw/f"inputs/{t}.npy")
        assert mat.shape==(20,79) and np.isfinite(mat).all()
        for seed,state in zip(seeds,mat):
            h=digest(state.tobytes())
            assert h not in other and hashes.setdefault(seed,h)==h
    assert len(set(hashes.values()))==20
    return hashes

def episodes(hashes):
    rows=[]
    matched={}
    physical={}
    files=set(results.glob("*_T?_??.json"))
    assert len(files)==160
    for t in tasks:
        for start in range(0,20,4):
            for m in methods:
                path=results/f"{m}_{t}_{start:02}.json"
                files.remove(path)
                batch=read(path)
                assert len(batch)==4
                for seed,r in zip(seeds[start:start+4],batch):
                    assert (r["method"],r["seed"],r["task"],r["view"])==(m,seed,t,"V"+t[1])
                    assert r["success"] in (0,1) and 1<=r["steps"]<=300
                    assert r["success"] or r["steps"]==300
                    assert r["state_sha"]==hashes[seed]
                    for k in ("state_sha","settled_sha","wrist_sha","front_sha"):
                        assert re.fullmatch("[a-f0-9]{64}",r[k])
                        key=(seed,k,t if k=="front_sha" else None)
                        assert physical.setdefault(key,r[k])==r[k]
                    pair=matched.setdefault((t,seed),dict(task=t,view=r["view"],seed=seed))
                    assert m not in pair
                    pair[m]=r["success"]
                    rows.append(r)
    assert not files and len(rows)==640 and len(matched)==80
    for s in seeds:assert len({physical[s,"front_sha",t] for t in tasks})==4
    return rows,list(matched.values())


def main():
    if not __debug__: raise RuntimeError("Keep assertions enabled")
    rows,pairs=episodes(inputs())
    counts={m:[sum(x[m] for x in pairs if x["task"]==t) for t in tasks] for m in methods}
    summary=[]
    for m,c in counts.items():
        d=[a-y for a,y in zip(counts["A"],c)]
        summary.append(dict(method=m,**dict(zip(tasks,c)),total=sum(c),n=80,pct=sum(c)*1.25,
               worst_loss_pp=max(d)*5,worst_tasks=" ".join(t for t,l in zip(tasks,d) if l==max(d))))
        print(summary[-1])
    compared=[]
    for a,b in ["CB","AB","DB","EB","FB","GB","HB","GC","HA","CA","DA","EA","FA","GA"]:
        s=compare_pair(rows,a,b)
        diffs=np.array([sum(r[a]-r[b] for r in pairs if r["seed"]==i) for i in seeds])
        # Explicit enumeration for an independent check of the dynamic program.
        sums=np.array([0])
        for delta in diffs:sums=np.concatenate((sums+delta,sums-delta))
        p=float((np.abs(sums)>=abs(diffs.sum())).mean())
        assert s["diff"]==diffs.sum() and s["p_flip"]==p and s["n"]==80
        wins=sum(r[a]>r[b] for r in pairs)
        losses=sum(r[a]<r[b] for r in pairs)
        assert (wins,losses)==(s["b10"],s["b01"])
        compared.append(dict(method=a,reference=b,wins=wins,losses=losses,both_success=s["b11"],
              both_fail=s["b00"],delta_pp=1.25*(wins-losses),block_p=p,mcnemar_p=s["p_mc"],
              **{str(i):v for i,v in zip(seeds,diffs)}))
    native=[]
    for t in tasks:
        checks=read(results/f"native_{t}.json")
        assert len(checks)==4
        native.extend(dict(task=t,seed=s,**r) for s,r in zip(seeds,checks))
    print("Native check",len(native),np.mean([r["mae"] for r in native]),max(r["maximum"] for r in native),sum(r["flips"] for r in native))
    write("native.csv",native)
    write("episodes.csv",rows)
    write("matched.csv",pairs)
    write("success.csv",summary)
    write("paired.csv",compared)
    review=subprocess.run([sys.executable,"../05_复现材料/exp16_review.py","episodes.csv","--strict"],
                          cwd=out,stdout=subprocess.PIPE,check=True)
    (exp/"04_运行日志"/"review.txt").write_bytes(review.stdout.replace(b"\r\n",b"\n"))
    print("PASS 640 episodes / 80 matched cases / 20 physical layouts")

if __name__=="__main__":main()
