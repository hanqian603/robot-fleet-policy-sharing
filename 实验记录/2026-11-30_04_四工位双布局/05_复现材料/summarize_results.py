"""Validate complete paired rollout files before computing empirical proportions."""
import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path

LAYOUTS=("moving_table","fixed_table")


def summarize(root,start,trials,methods,destination):
    expected={(layout,station,index) for layout,station,index in
              itertools.product(LAYOUTS, range(1,5), range(start,start+trials))}
    cells=defaultdict(list)
    rows=[]
    state_hashes={}
    for camera,method in methods:
        for task in range(1,5):
            file=root/camera/method/f"T{task}-{start}-{trials}.csv"
            with file.open(newline="") as raw:
                rollouts=list(csv.DictReader(raw))
            identifiers=set()
            for row in rollouts:
                layout=row["layout"]
                station,index=int(row["station"]),int(row["state_index"])
                identity=(layout,station,index)
                assert identity not in identifiers and int(row["task"])==task
                identifiers.add(identity)
                digest=row["state_sha256"]
                assert state_hashes.setdefault((task,index),digest)==digest
                success=int(row["success"])
                assert success in (0,1)
                cells[camera,method,layout,station,task].append(success)
                rows.append(dict(camera=camera,method=method,**row))
            assert identifiers==expected, file

    destination.mkdir(parents=True,exist_ok=True)
    with (destination/"new-experts-rollouts.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    with (destination/"new-experts-cells.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["camera","method","layout","station","task","success","trials","rate"])
        for key,results in sorted(cells.items()):
            out.writerow([*key,sum(results),len(results),sum(results)/len(results)])
    totals=Counter()
    counts=Counter()
    for (camera,method,layout,station,task),values in cells.items():
        key=(camera,method,layout,"seen" if station==task else "cross-station")
        totals[key]+=sum(values)
        counts[key]+=len(values)
    with (destination/"new-experts-totals.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["camera","method","layout","scope","success","trials"])
        for key in sorted(counts):
            out.writerow([*key,totals[key],counts[key]])
    print(f"Verified {len(rows)} rollouts, {len(cells)} cells, and {len(state_hashes)} paired task states.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("station-eval"))
    p.add_argument("--destination",type=Path,default=Path("summaries"))
    p.add_argument("--start",type=int,default=10)
    p.add_argument("--trials",type=int,default=2)
    p.add_argument("--methods",nargs="+",default=["dual/independent","dual/merged","dual/mean",
                                                 "wrist/merged","dual/router"])
    a=p.parse_args()
    summarize(a.root,a.start,a.trials,[tuple(m.split("/")) for m in a.methods],a.destination)
