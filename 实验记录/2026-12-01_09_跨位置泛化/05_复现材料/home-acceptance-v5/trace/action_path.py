import csv
from collections import deque
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "home-acceptance")]

import h5py
import numpy as np
import torch

from adapt_specialist import match_policy_image
from collect_corrections import GraspGeometry, TeacherRollout, state_sha256
from collect_home_demos import native_state
from experiments.robot import openvla_utils
from experiments.robot.libero import run_libero_eval as ev
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, NUM_TOKENS
from prismatic.vla.datasets import RLDSBatchTransform
from qualify_experts import public_policy
from reference import episode, waypoints
from stations import Station, Y_CM, get_task

def emit(**row):
    print(json.dumps(row), flush=True)

root = Path("home-acceptance-v5/trace")
saved = Path("home-acceptance-v4/T4/round-1/data/fixed_table/T4/correction-65206.h5")
base = Path("repaired-experts/T4")
openvla_utils.model_is_on_hf_hub = lambda path: False
openvla_utils.update_auto_map = lambda path: None
openvla_utils.check_model_logic_mismatch = lambda path: None
torch.set_grad_enabled(False)
torch.cuda.reset_peak_memory_stats()
cfg, model, head, projector, processor = public_policy(base, "T4", horizon=8)
task, _ = get_task(3)
native_head = head.predict_action
captured = {}

def capture(hidden, **kwargs):
    captured["hidden"] = hidden
    captured["proj_input"] = kwargs["proprio"]
    captured["prediction"] = native_head(hidden, **kwargs)
    return captured["prediction"]

head.predict_action = capture
transform = RLDSBatchTransform(
    ActionTokenizer(processor.tokenizer), processor.tokenizer,
    processor.image_processor.apply_transform, PurePromptBuilder,
    use_wrist_image=True, use_minivlm=True,
)
stats = model.norm_stats[cfg.unnorm_key]

for frame in [0, 58, 62, 77]:
    with h5py.File(saved, "r") as sample:
        front, wrist, prop = (sample[key][frame] for key in ("front", "wrist", "proprio"))
        labels = sample["action"][frame:frame + NUM_ACTIONS_CHUNK].astype(np.float32)
    labels[:, 6] = (1 - labels[:, 6]) / 2
    scaled = openvla_utils.normalize_proprio(prop, stats["proprio"]).astype(np.float32)
    transformed = transform(dict(
        dataset_name="T4", action=labels,
        observation=dict(image_primary=[match_policy_image(front, cfg)],
                         image_wrist=[match_policy_image(wrist, cfg)], proprio=scaled),
        task={"language_instruction": task.language.encode()},
    ))
    train_tokens = transformed["input_ids"][None].cuda()
    train_labels = transformed["labels"][None].cuda()
    train_pixels = torch.cat([transformed["pixel_values"], transformed["pixel_values_wrist"]], dim=0)[None].to("cuda", dtype=torch.bfloat16)
    train_prop = torch.as_tensor(scaled, device="cuda", dtype=torch.bfloat16)[None]
    raw_infer = np.asarray(ev.get_action(
        cfg, model, {"full_image": openvla_utils.resize_image_for_policy(front, 224),
                     "wrist_image": openvla_utils.resize_image_for_policy(wrist, 224), "state": prop},
        task.language, processor, head, projector, True,
    ))
    infer_hidden = captured.pop("hidden")
    infer_pred = captured.pop("prediction").float().cpu().numpy().reshape(NUM_ACTIONS_CHUNK, 7)
    hidden = model(
        input_ids=train_tokens, attention_mask=torch.ones_like(train_tokens), pixel_values=train_pixels,
        labels=train_labels, output_hidden_states=True, proprio=train_prop,
        proprio_projector=projector, use_film=False,
    ).hidden_states
    patches = head.num_task_tokens
    shifted = train_labels[:, 1:]
    mask = get_current_action_mask(shifted) | get_next_actions_mask(shifted)
    native_hidden = torch.stack([
        torch.cat([layer[:, :patches], layer[:, patches:-1][mask].reshape(1, NUM_TOKENS, -1)], dim=1)
        for layer in hidden
    ], dim=1)
    train_pred = native_head(native_hidden, proprio=train_prop, proprio_projector=projector, phase="Inference").float().cpu().numpy().reshape(NUM_ACTIONS_CHUNK, 7)
    cfg.center_crop = False
    uncropped = np.asarray(ev.get_action(
        cfg, model, {"full_image": openvla_utils.resize_image_for_policy(front, 224),
                     "wrist_image": openvla_utils.resize_image_for_policy(wrist, 224), "state": prop},
        task.language, processor, head, projector, True,
    ))
    cfg.center_crop = True
    uncropped_pixels = torch.cat([
        processor.image_processor.apply_transform(__import__("PIL.Image", fromlist=["fromarray"]).fromarray(image))
        for image in (front, wrist)
    ], dim=0)[None].to("cuda", dtype=torch.bfloat16)
    emit(kind="parity", frame=frame,
         crop_pixel_mae=float((train_pixels.float() - uncropped_pixels.float()).abs().mean()),
         crop_motion_mae=float(abs(uncropped[:,:6] - raw_infer[:,:6]).mean()),
         crop_grip_changed=int(np.count_nonzero((uncropped[:,6] < .5) != (raw_infer[:,6] < .5))),
         uncrop_grip=np.round(uncropped[:,6], 4).tolist(), hidden_diff=float((native_hidden.float() - infer_hidden.float()).abs().max()),
         prediction_max_diff=float(abs(infer_pred - train_pred).max()),
         infer_grip=np.round(raw_infer[:,6], 4).tolist(), train_grip=np.round(train_pred[:,6], 4).tolist(),
         label_grip=labels[:,6].tolist(),
         teacher_sim_first=np.round(np.r_[labels[0,:6], 1-2*labels[0,6]],4).tolist(),
         policy_sim_first=np.round(ev.process_action(raw_infer[0].copy(), cfg.model_family),4).tolist())

head.predict_action = native_head

for layout, seed, cutoff in [("fixed_table", 65206, 113), ("moving_table", 65441, 300), ("fixed_table", 65441, 300)]:
    env = Station(task, layout, Y_CM[3], 224)
    try:
        ev.set_seed_everywhere(seed)
        obs = env.reset(seed=seed)
        start = state_sha256(env)
        for _ in range(12):
            obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))
        initial = waypoints(env, 3)
        geom = GraspGeometry(env, 4, initial)
        queue = deque()
        closure = []
        prior_close = False
        done = False
        min_gap = 10.0
        peak_lift = 0.0
        trace = root / f"{layout}-{seed}.csv"
        with trace.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("step", "chunk_index", "gap", "height", "angle", "lift",
                             "upright", "rack_distance", "finger_span", "x", "y", "z", "rx", "ry", "rz",
                             "raw_grip", "sim_grip"))
            for step in range(cutoff):
                if not queue:
                    inputs, _ = ev.prepare_observation(obs, ev.get_image_resize_size(cfg))
                    raw = ev.get_action(cfg, model, inputs, task.language, processor, head, projector, True)
                    queue.extend(enumerate(raw))
                idx, action = queue.popleft()
                processed = ev.process_action(action.copy(), cfg.model_family)
                state = geom.sample()
                min_gap = min(min_gap, state.gap)
                peak_lift = max(peak_lift, state.progress)
                close = bool(processed[6] > 0)
                writer.writerow((step, idx, state.gap, state.height, state.angle, state.progress,
                                 state.upright, geom.bottle_to_rack(),
                                 float(np.ptp(obs["robot0_gripper_qpos"])), *processed[:6], action[6], processed[6]))
                if close and not prior_close:
                    closure.append(dict(step=step, idx=idx, gap=state.gap, angle=state.angle, lift=state.progress,
                                        raw_grip=float(action[6])))
                prior_close = close
                obs, _, done, _ = env.step(processed.tolist())
                if done:
                    break
        if cutoff == 113:
            handoff = state_sha256(env)
            with h5py.File(saved, "r") as sample:
                raw_front_ok = np.array_equal(sample["front"][0], ev.get_libero_image(obs))
                raw_wrist_ok = np.array_equal(sample["wrist"][0], ev.get_libero_wrist_image(obs))
                prop_error = float(abs(sample["proprio"][0] - native_state(obs)).max())
                teacher = TeacherRollout(env, geom, geom.sample(), obs)
                success, rows, _ = episode(teacher, 3, seed, record=True, compact=True,
                                           encode_state=native_state, observation=obs, bottle_alignment=True)
                replay_actions_error = (
                    float(abs(sample["action"][:] - np.stack([row[3] for row in rows])).max())
                    if len(rows) == len(sample["action"]) else None
                )
                emit(kind="h5_replay", seed=seed, initial_matches=bool(start == sample.attrs["state_sha256"]),
                     handoff_matches=bool(handoff == sample.attrs["handoff_state_sha256"]),
                     front_matches=bool(raw_front_ok), wrist_matches=bool(raw_wrist_ok), proprio_error=prop_error,
                     replay_actions_error=replay_actions_error, stored_frames=len(sample["action"]), teacher_frames=len(rows),
                     teacher_success=bool(success), teacher_close_step=teacher.first_close_step,
                     teacher_close_gap=teacher.first_close_gap, teacher_close_angle=teacher.first_close_angle,
                     teacher_lift=teacher.peak_progress)
        emit(kind="trajectory", layout=layout, seed=seed, success=bool(done), steps=step+1,
             first_closes=closure[:10], min_gap=min_gap, peak_lift=peak_lift, rack=geom.bottle_to_rack(),
             peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
             peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 1))
    finally:
        env.close()
