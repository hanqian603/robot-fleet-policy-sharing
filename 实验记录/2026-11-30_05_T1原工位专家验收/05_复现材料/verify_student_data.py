"""Verify policy-prefix recovery recordings against replay and the task predicate."""
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

from collect_drawer import NOOP
from stations import LAYOUTS, Station, Y_CM, get_task


def main():
    task,_=get_task(0)
    with open("student-manifest.csv","x",newline="") as log:
        writer=csv.writer(log)
        writer.writerow(("layout","seed","prefix_steps","teacher_steps","sha256","replay"))
        for layout in LAYOUTS:
            files=sorted((Path("student-recovery")/layout).glob("seed-*.h5"))
            assert len(files)==16
            for i,path in enumerate(files):
                with h5py.File(path,"r") as h:
                    seed=int(h.attrs["seed"])
                    assert 5100<=seed<5200 and h.attrs["layout"]==layout
                    prefix=h["prefix_actions"][:]
                    actions=h["action"][:]
                    n=len(actions)
                    assert prefix.shape[1:]==actions.shape[1:]==(7,)
                    assert np.isfinite(prefix).all() and np.isfinite(actions).all()
                    assert h["front"].shape==h["wrist"].shape==(n,224,224,3)
                    assert h["proprio"].shape==(n,8) and h["phase"].shape==(n,)
                    replay=""
                    if i==0:
                        env=Station(task,layout,Y_CM[0],224)
                        try:
                            obs=env.reset(seed)
                            for action in [NOOP]*12+list(prefix):
                                obs,_,done,_=env.step(action)
                                assert not done
                            np.testing.assert_array_equal(h["front"][0],obs["agentview_image"][::-1,::-1])
                            np.testing.assert_array_equal(h["wrist"][0],obs["robot0_eye_in_hand_image"][::-1,::-1])
                            for t,action in enumerate(actions):
                                obs,_,done,_=env.step(action)
                                assert bool(done)==(t==n-1)
                            assert env.env.check_success()
                            replay="passed"
                        finally:
                            env.close()
                    digest=hashlib.sha256()
                    with path.open("rb") as file:
                        for data in iter(lambda:file.read(1<<20),b""):
                            digest.update(data)
                    writer.writerow((layout,seed,len(prefix),n,digest.hexdigest(),replay))
                    log.flush()
    print("Verified 32 policy-prefix recordings and one exact replay per layout.")


if __name__=="__main__":
    main()
