"""Audit scripted corrective data and independently replay representative trajectories."""
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

from collect_drawer import NOOP
from stations import LAYOUTS, Station, Y_CM, get_task


def main():
    task,_=get_task(0)
    combined=Path("recovery-manifest.csv")
    with combined.open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("layout","seed","steps","changed_actions","phase_0","phase_1","phase_2",
                         "phase_3","sha256","replay"))
        for layout in LAYOUTS:
            paths=sorted((Path("recovery-data")/layout).glob("seed-*.h5"))
            assert len(paths)==36
            replays=set()
            for path in paths:
                with h5py.File(path,"r") as h:
                    seed=int(h.attrs["seed"])
                    teacher=h["action"][:]
                    applied=h["applied_action"][:]
                    phase=h["phase"][:]
                    n=len(phase)
                    assert seed>=3000 and seed<4100
                    assert teacher.shape==applied.shape==(n,7)
                    assert h["proprio"].shape==(n,8)
                    assert h["front"].shape==h["wrist"].shape==(n,224,224,3)
                    assert np.isfinite(teacher).all() and np.isfinite(applied).all()
                    assert np.all(np.abs(applied)<=1.) and np.array_equal(teacher[:,6],applied[:,6])
                    count=np.bincount(phase,minlength=4)
                    assert (count>0).all()
                    changed=int(np.any(teacher!=applied,axis=1).sum())
                    perturbed=bool(changed)
                    replay=""
                    if perturbed not in replays:
                        env=Station(task,layout,Y_CM[0],224)
                        try:
                            obs=env.reset(seed)
                            for _ in range(12):
                                obs,_,_,_=env.step(NOOP)
                            for index,action in enumerate(applied):
                                if index in (0,int(np.flatnonzero(phase==2)[0])):
                                    np.testing.assert_array_equal(h["front"][index],obs["agentview_image"][::-1,::-1])
                                    np.testing.assert_array_equal(h["wrist"][index],obs["robot0_eye_in_hand_image"][::-1,::-1])
                                obs,_,done,_=env.step(action)
                                assert bool(done)==(index==n-1)
                            assert env.env.check_success()
                            replays.add(perturbed)
                            replay="passed"
                        finally:
                            env.close()
                    with path.open("rb") as data:
                        sha=hashlib.sha256()
                        for chunk in iter(lambda:data.read(1<<20),b""):
                            sha.update(chunk)
                    writer.writerow((layout,seed,n,changed,*count,sha.hexdigest(),replay))
                    f.flush()
            assert replays=={False,True},layout
    print("Verified 72 HDF5 recordings and four independent simulator replays.")


if __name__=="__main__":
    main()
