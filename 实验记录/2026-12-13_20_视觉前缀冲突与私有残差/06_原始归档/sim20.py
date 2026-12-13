"""One LIBERO task per process. Only state resets and simulation run here."""
import ast, hashlib, json, os, random, sys, traceback
from pathlib import Path
import numpy as np
import mujoco
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from stations import get_task

root = Path(__file__).resolve().parent
exp14 = root.parent / "exp14-viewpoint-20261209"
views = json.loads((exp14/"results/exp14_a_selected_views.json").read_text())
# Use the exact archived camera logic without initializing a VLA per simulator.
source = (exp14/"scripts/exp14_a_viewpoint_boundary.py").read_text()
camera = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name=="MultiViewCameraWrapper")
exec(compile(ast.Module(body=[camera],type_ignores=[]), "camera14", "exec"))
seeds = range(200120,200170)


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def make_env(i):
    task, official = get_task(i)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
    return MultiViewCameraWrapper(env), task.language, np.array(official)


def reset(ce, seed):
    random.seed(seed)
    np.random.seed(seed)
    ce.reset(seed=seed)


def initial(ce, state, j):
    v=views[j]
    ce.set_pose(v["yaw_deg"], v["pitch_deg"], v["dist_scale"])
    ce.set_init_state(state)
    assert np.array_equal(ce.env.get_sim_state(), state)
    for _ in range(10):
        obs, _, done, _ = ce.step([0,0,0,0,0,0,-1])
        assert not done
    assert np.linalg.norm(ce.env.sim.model.cam_pos[ce.agent_id]-ce.nom_pos) > .05
    return obs, (digest(state), digest(ce.env.get_sim_state()), digest(obs["robot0_eye_in_hand_image"]), digest(obs["agentview_image"]))


def prepare(i):
    ce, lang, official=make_env(i)
    refs=set(map(digest, official))
    assert len(official)==50
    old=set(map(digest,np.load(root.parent/f"exp15-crossed-20261212/inputs/T{i+1}.npy")))
    old.update(map(digest,np.load(root.parent/"exp16-backbone-20261212/inputs/T2.npy")))
    old.update(map(digest,np.load(root.parent/"exp17-isolation-20261213/inputs/T2.npy")))
    old.update(map(digest,np.load(root.parent/"exp18-depth-20261213/inputs/T2.npy")))
    old.update(map(digest,np.load(root.parent/"exp19-prefix-20261213/inputs/T2.npy")))
    states=[]
    try:
        for seed in seeds:
            reset(ce,seed)
            state=np.array(ce.env.get_sim_state(),copy=True)
            assert digest(state) not in refs|old and np.isfinite(state).all()
            assert not any(np.array_equal(state,x) for x in states)
            states.append(state)
        print("POOL",i+1,len(states),len(official),np.array(states).shape,lang,flush=True)
        np.save(root/f"inputs/T{i+1}.npy",states)
        (root/f"inputs/T{i+1}_official.json").write_text(json.dumps(sorted(refs)))
        for j in [i]:
            reset(ce,seeds[0])
            obs,h=initial(ce,states[0],j)
            print("CHECK",i+1,j+1,[x[:10] for x in h],flush=True)
    finally:
        ce.close()


def worker(pipe,i):
    ce=None
    try:
        ce,lang,_=make_env(i)
        states=np.load(root/f"inputs/T{i+1}.npy")
        pipe.send(lang)
        while True:
            cmd=pipe.recv()
            if cmd is None: break
            if isinstance(cmd,tuple):
                s,j=cmd
                reset(ce,seeds[s])
                obs,h=initial(ce,states[s],j)
                steps=0
                done=False
            else:
                h=None
                for action in cmd:
                    obs,_,done,_=ce.step(action)
                    steps+=1
                    if done or steps>=300: break
            selected={key:obs[key] for key in ("agentview_image","robot0_eye_in_hand_image","robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos")}
            pipe.send((selected, h, steps, bool(done or steps>=300), int(done and ce.env.check_success())))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if ce: ce.close()
        pipe.close()


if __name__=="__main__":
    for i in range(4): prepare(i)
