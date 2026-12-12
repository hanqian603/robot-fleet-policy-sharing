"""Replay native hooks from the current T1 policy's fixed-table failure states."""

import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from collect_drawer_native import FIXED, HORIZON, SOURCE, WORK
from drawer_rollin import (
    DRAWER_BODY, TIP, Station, TASKS, Y_CM, get_task, initialize, native_state, predict,
    public_policy, stage_checkpoint, state_sha256, write_demo,
)
from experiments.robot import openvla_utils
from experiments.robot.libero import run_libero_eval as ev
from replay_drawer_native import TEMPLATES


CUTS = (64, 72, 80, 88)


def snapshot(env, drawer):
    data = env.env.sim.data
    tip = data.get_site_xpos(TIP).copy() - drawer
    rotation = data.get_site_xmat(TIP).copy()
    return state_sha256(env), tip, rotation


def prefix_rollout(env, policy, task, seed):
    obs, initial = initialize(env, seed)
    drawer = env.env.sim.data.get_body_xpos(DRAWER_BODY).copy()
    prefix, states = [], {}
    with torch.inference_mode():
        for cut in range(0, max(CUTS) + HORIZON, HORIZON):
            if cut in CUTS:
                states[cut] = snapshot(env, drawer)
            if cut == max(CUTS):
                break
            for action in predict(policy, obs, task.language):
                obs, _, done, _ = env.step(action.tolist())
                assert not done
                prefix.append(np.asarray(action).copy())
    assert len(prefix) == max(CUTS)
    return initial, prefix, states


def verify_branch(env, seed, prefix, initial, entry, model, frame, record):
    obs, digest = initialize(env, seed)
    assert digest == initial
    sim = env.env.sim
    drawer = sim.data.get_body_xpos(DRAWER_BODY).copy()
    for action in prefix:
        obs, _, done, _ = env.step(action.tolist())
        assert not done
    assert state_sha256(env) == entry
    rows = []
    pose, matrices, commands = (model[name] for name in ("pose", "matrix", "commands"))
    for step in range(frame, min(len(pose) + 24, frame + 136)):
        index = min(step, len(pose) - 1)
        action = commands[index].copy()
        dp = drawer + pose[index] - sim.data.get_site_xpos(TIP)
        rotation = matrices[index] @ sim.data.get_site_xmat(TIP).T
        dr = Rotation.from_matrix(rotation).as_rotvec()
        action[:6] = np.clip(action[:6] + np.r_[15 * dp, 2.2 * dr], -.8, .8)
        action[6] = -1.
        if record:
            rows.append((ev.get_libero_image(obs).copy(), ev.get_libero_wrist_image(obs).copy(),
                         native_state(obs), action))
        obs, _, done, _ = env.step(action.tolist())
        if done:
            break
    assert bool(done) == bool(env.env.check_success())
    return bool(done), step - frame + 1, rows


def main():
    prior = WORK / "paired-native/attempts.jsonl"
    rows = [json.loads(line) for line in prior.read_text().splitlines()]
    seeds = [row["seed"] for row in rows if row["layout"] == "fixed_table"
             and row["teacher"] == "hook" and not row["success"]]
    assert len(seeds) == len(set(seeds)) and set(seeds) <= set(FIXED)
    models = []
    for path in sorted(TEMPLATES.glob("template-*.npz")):
        template_seed = int(path.stem.split("-")[1])
        assert template_seed in range(66600, 66680)
        with np.load(path) as arrays:
            model = dict(arrays)
        models.append((template_seed, model, int(model["engage"]) - 28))
    assert len(models) >= 8
    dest = WORK / "rescue-native"
    dest.mkdir()
    output = dest / "fixed_table"
    output.mkdir()
    openvla_utils.update_auto_map = lambda _: None
    openvla_utils.check_model_logic_mismatch = lambda _: None
    checkpoint = dest / "source-view/T1"
    stage_checkpoint(SOURCE, checkpoint)
    policy = public_policy(checkpoint, "T1", HORIZON)
    task, _ = get_task(0)
    fast = Station(task, "fixed_table", Y_CM[0], 224, camera=False)
    render = Station(task, "fixed_table", Y_CM[0], 224)
    saved = 0
    try:
        with (dest / "attempts.jsonl").open("x", encoding="utf-8") as audit:
            for seed in seeds:
                initial, prefix, states = prefix_rollout(render, policy, task, seed)
                for cut, (entry, tip, rotation) in states.items():
                    def distance(item):
                        _, model, frame = item
                        rotation_error = Rotation.from_matrix(model["matrix"][frame] @ rotation.T).magnitude()
                        return np.linalg.norm(model["pose"][frame] - tip) + .05 * rotation_error

                    for template_seed, model, frame in sorted(models, key=distance)[:5]:
                        done, steps, _ = verify_branch(fast, seed, prefix[:cut], initial, entry, model, frame, False)
                        row = dict(seed=seed, template_seed=template_seed, handoff_step=cut, template_frame=frame,
                                   steps=steps, success=done, state_sha256=initial, entry_state_sha256=entry)
                        audit.write(json.dumps(row) + "\n")
                        audit.flush()
                        print(json.dumps(row), flush=True)
                        if not done:
                            continue
                        verified, steps_rendered, result = verify_branch(
                            render, seed, prefix[:cut], initial, entry, model, frame, True,
                        )
                        assert verified and steps_rendered == steps
                        write_demo(output / f"rescue-{seed}-{cut}.h5", result, dict(
                            task=TASKS[0], station=1, layout="fixed_table", teacher="rescue",
                            state_format="libero_goal", horizon=HORIZON, teacher_success=1, **row,
                        ))
                        saved += 1
                        break
    finally:
        fast.close()
        render.close()
    print("VERIFIED_RESCUES", saved, flush=True)
    return 0 if saved >= 12 else 3


if __name__ == "__main__":
    raise SystemExit(main())
