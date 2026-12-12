"""Verify old and new rollout identities and count observed paired changes."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def read_rollouts(path):
    with path.open(newline="") as source:
        rows=list(csv.DictReader(source))
    lookup={}
    for row in rows:
        key=(row["camera"],row["method"],row["layout"],
             int(row["station"]),int(row["task"]),int(row["state_index"]))
        assert key not in lookup and row["success"] in ("0","1")
        lookup[key]=row
    return lookup


def main():
    p=argparse.ArgumentParser()
    p.add_argument("old",type=Path)
    p.add_argument("new",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    old=read_rollouts(a.old)
    new=read_rollouts(a.new)
    assert set(new)==set(old) and len(old)==320

    summary=defaultdict(Counter)
    metrics=defaultdict(Counter)
    paired=[]
    for key,current in sorted(new.items()):
        before=old[key]
        assert before["state_sha256"]==current["state_sha256"]
        assert before["base_y_cm"]==current["base_y_cm"]
        camera,method,layout,station,task,state=key
        scope="home" if station==task else "cross-station"
        old_success,new_success=int(before["success"]),int(current["success"])
        for group in (scope,"all"):
            summary[camera,method,layout,group][old_success,new_success]+=1
        for group in (scope,"all"):
            metrics[camera,method,layout,task,group][old_success,new_success]+=1
        paired.append((*key,scope,before["state_sha256"],old_success,new_success,
                       before["selected_task"],current["selected_task"]))
    a.output.mkdir(parents=True,exist_ok=True)

    with (a.output/"paired-rollout-changes.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("camera","method","layout","station","task","state_index","scope",
                         "state_sha256","old_success","new_success","old_selected_task","new_selected_task"))
        writer.writerows(paired)
    for name,data,head in (("change-summary",summary,()),("change-by-task",metrics,("task",))):
        with (a.output/(name+".csv")).open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("camera","method","layout",*head,"scope","trials","old_success","new_success",
                             "newly_successful","newly_failed"))
            for key,counts in sorted(data.items()):
                success_old=counts[1,1]+counts[1,0]
                success_new=counts[1,1]+counts[0,1]
                writer.writerow((*key,sum(counts.values()),success_old,success_new,counts[0,1],counts[1,0]))
    print("Verified 320 matched initial-state and station identities.")


if __name__=="__main__":
    main()
