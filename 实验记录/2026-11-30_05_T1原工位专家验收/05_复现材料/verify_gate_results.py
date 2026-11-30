"""Check the predetermined T1 gate, paired states, and handle-closure diagnostics."""
import csv
from pathlib import Path
from statistics import median
import sys

LAYOUTS=("moving_table","fixed_table")
STATES=range(30,50)
FOLLOWUP=(*range(2,10),*range(12,24))


def read(path):
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    by_key={(r["layout"],int(r["state_index"])):r for r in rows}
    assert len(by_key)==len(rows),path
    assert all(int(r["success"]) in (0,1) for r in rows),path
    return by_key


def main(root,followup=False):
    states=FOLLOWUP if followup else STATES
    expected={(layout,state) for layout in LAYOUTS for state in states}
    prior_name="gate-followup-recovery" if followup else "gate-prior"
    candidate_name="gate-student" if followup else "gate-recovery"
    prior=read(root/prior_name/"gate.csv")
    recovery=read(root/candidate_name/"gate.csv")
    scripted={}
    prefix="reference-followup" if followup else "reference"
    for layout in LAYOUTS:
        scripted.update(read(root/f"{prefix}-{layout}.csv"))
    for cases in (prior,recovery,scripted):
        assert set(cases)==expected
    for key in expected:
        assert prior[key]["state_sha256"]==recovery[key]["state_sha256"]==scripted[key]["state_sha256"]
    for state in states:
        assert prior[LAYOUTS[0],state]["state_sha256"]==prior[LAYOUTS[1],state]["state_sha256"]

    passed=True
    for layout in LAYOUTS:
        outcomes=[]
        for name,cases in ((prior_name,prior),(candidate_name,recovery),("scripted",scripted)):
            rows=[cases[layout,state] for state in states]
            success=sum(int(r["success"]) for r in rows)
            outcomes.append(success)
            if name!="scripted":
                near=sum(bool(r["first_close_within_25mm_step"]) for r in rows)
                distance=median(float(r["nearest_handle_m"]) for r in rows)*1000
                print(f"{layout} {name}: {success}/20; close-near {near}/20; median nearest {distance:.2f} mm")
        print(f"{layout} scripted control: {outcomes[2]}/20")
        passed &= outcomes[1]>=16
    print(f"Paired state hashes verified. Gate passed: {passed}")


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd(),"--followup" in sys.argv)
