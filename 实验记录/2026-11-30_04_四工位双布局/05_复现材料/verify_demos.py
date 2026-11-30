"""Inventory fresh demos; independently replay one saved action stream per training cell."""
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task


def verify():
    records=[]
    for t, name in enumerate(TASKS):
        for layout in LAYOUTS:
            directory=Path("demonstrations") / layout / f"T{t+1}"
            paths=sorted(directory.glob("seed-*.h5"))
            assert len(paths)==12, (directory,len(paths))
            fingerprints=set()
            for idx,path in enumerate(paths):
                with h5py.File(path) as f:
                    action=f["action"][:]
                    proprio=f["proprio"][:]
                    assert f.attrs["task"]==name and f.attrs["station"]==t+1 and f.attrs["layout"]==layout
                    n=len(action)
                    assert n>0 and action.shape==(n,7) and proprio.shape==(n,8)
                    assert np.isfinite(action).all() and np.isfinite(proprio).all()
                    assert (np.abs(action)<=1).all()
                    for camera in ("front","wrist"):
                        assert f[camera].shape==(n,224,224,3) and f[camera].dtype==np.uint8
                        assert np.ptp(f[camera][0])>0
                    digest=hashlib.sha256(action.tobytes()).hexdigest()
                    assert digest not in fingerprints
                    fingerprints.add(digest)
                    with path.open("rb") as file:
                        h=hashlib.sha256()
                        for buf in iter(lambda:file.read(1024*1024),b""):
                            h.update(buf)
                    replay=""
                    if idx==0:
                        env=Station(get_task(t)[0],layout,Y_CM[t],224,camera=True)
                        try:
                            obs=env.reset(int(f.attrs["seed"]))
                            for _ in range(12):
                                obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                            np.testing.assert_array_equal(f["front"][0],obs["agentview_image"][::-1,::-1])
                            np.testing.assert_array_equal(f["wrist"][0],obs["robot0_eye_in_hand_image"][::-1,::-1])
                            for j,a in enumerate(action):
                                expected=np.r_[obs["robot0_eef_pos"],Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),obs["robot0_gripper_qpos"]]
                                np.testing.assert_allclose(proprio[j],expected,atol=1.e-6)
                                obs,_,done,_=env.step(a)
                                assert bool(done)==(j==n-1)
                            assert env.env.check_success()
                            replay="passed"
                        finally:
                            env.close()
                    records.append([layout,t+1,name,int(f.attrs["seed"]),n,str(path),h.hexdigest(),digest,replay])
                print("checked",path,flush=True)
    with open("demonstration-manifest.csv","x",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["layout","station_task","name","seed","steps","path","file_sha256","action_sha256","replay"])
        writer.writerows(records)


if __name__=="__main__":
    verify()
