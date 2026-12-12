"""Evaluate frozen dual-camera policies on the paired nine-station LIBERO grid."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import gc
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys


OFFSETS_CM = (-12, -9, -6, -3, 0, 3, 6, 9, 12)
HOME_CM = (-9, -3, 3, 9)
LAYOUTS = ("moving_table", "fixed_table")
TEST_SEEDS = tuple(range(64000, 64008))
METHODS = ("independent", "merged_goal_base", "mean", "original_base", "multistation")
MERGED_METHODS = ("merged_goal_base", "original_base")
TASK_CHECKPOINT_METHODS = ("independent", "multistation")
WARMUP_STEPS = 12
TARGET_BODIES = ("wooden_cabinet_1_cabinet_middle", "plate_1_main",
                 "akita_black_bowl_1_main", "wine_bottle_1_main")
ARCHIVE_08 = "2026-12-01_08_四位重训专家合并复跑"
FIELDS = (
    "task", "name", "method", "layout", "station", "base_y_cm", "home_y_cm",
    "is_home", "is_unseen", "reset_seed", "sim_state_sha256", "initial_pose_sha256",
    "success", "steps", "selected_task", "failure_label", "failure_evidence",
    "video", "checkpoint", "reconstruction_base",
)


def test_seeds(manifest, supplied):
    seeds = json.loads(manifest.read_text(encoding="utf-8-sig"))["test_seeds"] if manifest else supplied
    if tuple(seeds) != TEST_SEEDS:
        raise ValueError("The test seed list must be exactly 64000 through 64007, in order")
    return TEST_SEEDS


def expected_keys(task, seeds):
    return {(task, layout, station, seed) for layout in LAYOUTS
            for station in range(1, len(OFFSETS_CM) + 1) for seed in seeds}


def connect_pairing(path):
    db = sqlite3.connect(path, timeout=60)
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS initial_states (
            task INTEGER NOT NULL, layout TEXT NOT NULL, station INTEGER NOT NULL,
            seed INTEGER NOT NULL, sim_state TEXT NOT NULL, poses TEXT NOT NULL,
            PRIMARY KEY (task, layout, station, seed))""")
    return db


def check_pairing(db, key, state_hash, pose_hash):
    actual = (state_hash, pose_hash)
    with db:
        db.execute("INSERT OR IGNORE INTO initial_states VALUES (?, ?, ?, ?, ?, ?)", (*key, *actual))
        expected = db.execute(
            "SELECT sim_state, poses FROM initial_states WHERE task=? AND layout=? AND station=? AND seed=?",
            key,
        ).fetchone()
        if expected != actual:
            raise ValueError(f"Initial state mismatch for {key}: expected {expected}, got {actual}")


def verify_completed(path, task, seeds, method, checkpoint, base, pairing):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected schema in completed task {path}")
        rows = list(reader)
    keys = [(int(row["task"]), row["layout"], int(row["station"]), int(row["reset_seed"])) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected_keys(task, seeds):
        raise ValueError(f"Unexpected or missing rollout keys in completed task {path}")
    for key, row in zip(keys, rows):
        if (row["method"], row["checkpoint"], row["reconstruction_base"]) != (method, str(checkpoint), str(base)):
            raise ValueError(f"Completed task {path} uses different checkpoint settings")
        state, poses = row["sim_state_sha256"], row["initial_pose_sha256"]
        if (row["success"] not in ("0", "1") or int(row["steps"]) < 1
                or int(row["base_y_cm"]) != OFFSETS_CM[key[2] - 1]
                or int(row["home_y_cm"]) != HOME_CM[task - 1]
                or any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in (state, poses))):
            raise ValueError(f"Invalid rollout in completed task {path}: {key}")
        if row["video"] and not (path.parent.parent / row["video"]).is_file():
            raise ValueError(f"Completed task {path} is missing replay {row['video']}")
        check_pairing(pairing, key, state, poses)


def body_descends_from(model, body_id, root_id):
    while body_id and body_id != root_id:
        body_id = int(model.body_parentid[body_id])
    return body_id == root_id


class RecordedStation:
    """Collect initial hashes and physics evidence through the prior evaluator's entry points."""

    def __init__(self, station, np, key, pairing):
        self.station = station
        self.env = station.env
        self.np = np
        self.key = key
        self.pairing = pairing

    def reset(self, seed):
        np = self.np
        obs = self.station.reset(seed=seed)
        sim = self.env.sim
        self.state_hash = hashlib.sha256(np.asarray(self.env.get_sim_state()).tobytes()).hexdigest()
        poses = hashlib.sha256()
        for array in (sim.data.body_xpos, sim.data.body_xquat, sim.data.cam_xpos, sim.data.cam_xmat):
            poses.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
        self.pose_hash = poses.hexdigest()
        check_pairing(self.pairing, self.key, self.state_hash, self.pose_hash)

        model = sim.model
        robot_root = model.body_name2id(self.env.env.robots[0].robot_model.root_body)
        self.target = model.body_name2id(TARGET_BODIES[self.key[0] - 1])
        self.names = [model.geom_id2name(i) or f"geom_{i}" for i in range(model.ngeom)]
        self.robot_geoms = {i for i, body in enumerate(model.geom_bodyid)
                            if body_descends_from(model, int(body), robot_root)}
        self.tool_geoms = {i for i in self.robot_geoms if self.names[i].startswith("gripper0_")}
        if not self.tool_geoms:
            raise ValueError("No gripper0 collision geometry found in the Panda simulator")
        self.target_geoms = {i for i, body in enumerate(model.geom_bodyid)
                             if body_descends_from(model, int(body), self.target)}
        movable = [
            model.body_name2id(obj.root_body) for obj in self.env.env.objects_dict.values()
        ]
        self.wrong_body_by_geom = {}
        for i, body in enumerate(model.geom_bodyid):
            if i in self.target_geoms:
                continue
            for root_id in movable:
                if body_descends_from(model, int(body), root_id):
                    self.wrong_body_by_geom[i] = model.body_id2name(root_id)
                    break
        self.steps = 0
        self.close_steps = 0
        self.tool_target_steps = 0
        self.new_arm_contact_steps = 0
        self.contact_steps = Counter()
        self.wrong_closed_contact_steps = Counter()
        self.target_motion_max = 0.0
        self.eef_target_dist_min = float("inf")
        return obs

    def robot_contacts(self):
        data = self.env.sim.data
        pairs = set()
        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.efc_address < 0 or contact.dist > 0:
                continue
            left, right = int(contact.geom1), int(contact.geom2)
            if left in self.robot_geoms and right not in self.robot_geoms:
                pairs.add((left, right))
            elif right in self.robot_geoms and left not in self.robot_geoms:
                pairs.add((right, left))
        return pairs

    def step(self, action):
        result = self.station.step(action)
        self.steps += 1
        if self.steps < WARMUP_STEPS:
            return result
        obs = result[0]
        target_pos = self.env.sim.data.body_xpos[self.target]
        pairs = self.robot_contacts()
        if self.steps == WARMUP_STEPS:
            self.warmup_contacts = pairs
            self.target_start = target_pos.copy()
            return result

        self.contact_steps.update(pairs)
        arm_contacts = {pair for pair in pairs if pair[0] not in self.tool_geoms}
        self.new_arm_contact_steps += bool(arm_contacts - self.warmup_contacts)
        self.tool_target_steps += any(left in self.tool_geoms and right in self.target_geoms
                                      for left, right in pairs)
        closing = float(action[-1]) > 0
        self.close_steps += closing
        if closing:
            wrong_bodies = {self.wrong_body_by_geom[right] for left, right in pairs
                            if left in self.tool_geoms and right in self.wrong_body_by_geom}
            self.wrong_closed_contact_steps.update(wrong_bodies)
        distance = self.np.linalg.norm
        self.target_motion_max = max(self.target_motion_max, float(distance(target_pos - self.target_start)))
        self.eef_target_dist_min = min(self.eef_target_dist_min, float(distance(obs["robot0_eef_pos"] - target_pos)))
        return result

    def diagnostics(self, success):
        if success:
            return "", ""
        evidence = {
            "new_arm_external_contact_steps": self.new_arm_contact_steps,
            "tool_target_contact_steps": self.tool_target_steps,
            "gripper_close_command_steps": self.close_steps,
            "wrong_object_contact_while_closing_steps": dict(self.wrong_closed_contact_steps),
            "max_target_translation_from_warmup_m": self.target_motion_max,
            "min_eef_to_target_body_origin_m": self.eef_target_dist_min,
            "target_body": TARGET_BODIES[self.key[0] - 1],
            "arm_external_pairs_at_warmup": [[self.names[a], self.names[b]]
                                              for a, b in sorted(self.warmup_contacts) if a not in self.tool_geoms],
            "robot_external_contact_pairs": [
                {"robot_geom": self.names[a], "other_geom": self.names[b], "steps": count}
                for (a, b), count in sorted(self.contact_steps.items())
            ],
        }
        if self.new_arm_contact_steps >= 3:
            label = "collision_candidate"
        elif self.key[0] != 2 and self.tool_target_steps == 0 and max(
            self.wrong_closed_contact_steps.values(), default=0
        ) >= 3:
            label = "wrong_target_candidate"
        elif self.key[0] != 2 and self.tool_target_steps == 0 and self.close_steps >= 4:
            label = "missed_grasp_candidate"
        else:
            label = "unresolved_timeout"
        return label, json.dumps(evidence, sort_keys=True, allow_nan=False)


def load_dual_policy(ev, torch, checkpoint, base, key, merged):
    cfg = ev.GenerateConfig(task_suite_name="libero_goal", pretrained_checkpoint=str(checkpoint),
                            pretrained_vlm_checkpoint=str(base), load_moe=merged, num_images_in_input=2,
                            center_crop=True, env_img_res=224, num_steps_wait=WARMUP_STEPS, seed=7)
    cfg.expert_name = key
    cfg.use_router = False
    if merged:
        mapping = torch.load(checkpoint / "task2idx.pt", weights_only=True)
        cfg.num_experts = len(mapping)
        cfg.expert_idx = mapping[key]
    initialize = ev.initialize_moe_model if merged else ev.initialize_model
    model, head, projector, processor = initialize(cfg)
    head.num_task_tokens = model.vision_backbone.get_num_patches() * cfg.num_images_in_input
    return cfg, model, head, projector, processor


def evaluate_task(args, path, task_no, seeds, checkpoint, base, pairing, evaluator, stations, np, torch, imageio):
    ev = evaluator.ev
    task_key = f"T{task_no}"
    task, _ = stations.get_task(task_no - 1)
    policies = {task_key: load_dual_policy(ev, torch, checkpoint, base, task_key, args.method in MERGED_METHODS)}
    partial = path.with_suffix(".partial.csv")
    with partial.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for layout in LAYOUTS:
            for station, y_cm in enumerate(OFFSETS_CM, 1):
                env = stations.Station(task, layout, y_cm, 224)
                saved_video = False
                try:
                    for seed in seeds:
                        ev.set_seed_everywhere(seed)
                        recorded = RecordedStation(env, np, (task_no, layout, station, seed), pairing)
                        capture = args.video != "none" and not saved_video
                        success, steps, selected, frames, _ = evaluator.run_episode(
                            recorded, None, task.language, y_cm, args.method, task_key, policies, capture, seed,
                        )
                        label, evidence = recorded.diagnostics(success)
                        video = ""
                        if capture and (args.video == "first" or not success):
                            clip = args.out / args.method / "clips" / f"{task_key}-{layout}-S{station}-seed{seed}.mp4"
                            clip.parent.mkdir(parents=True, exist_ok=True)
                            imageio.mimsave(clip, frames, fps=20)
                            video = clip.relative_to(args.out).as_posix()
                            saved_video = True
                        home = HOME_CM[task_no - 1]
                        writer.writerow(dict(task=task_no, name=stations.TASKS[task_no - 1], method=args.method,
                                             layout=layout, station=station, base_y_cm=y_cm, home_y_cm=home,
                                             is_home=int(y_cm == home), is_unseen=int(y_cm not in HOME_CM),
                                             reset_seed=seed, sim_state_sha256=recorded.state_hash,
                                             initial_pose_sha256=recorded.pose_hash, success=success, steps=steps,
                                             selected_task=selected, failure_label=label, failure_evidence=evidence,
                                             video=video, checkpoint=str(checkpoint), reconstruction_base=str(base)))
                        stream.flush()
                        print(f"ROLLOUT {args.method} {task_key} {layout} {y_cm:+d}cm seed={seed} "
                              f"success={success} steps={steps} {label}", flush=True)
                finally:
                    env.close()
    partial.replace(path)
    policies.clear()
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Exact checkpoint directory, or a directory containing T1 through T4 for task experts")
    parser.add_argument("--reconstruction-base", type=Path, default=Path("checkpoint-links/Pretrained-VLM"),
                        help="VLM checkpoint used to reconstruct the policy; use the original VLM for original_base")
    parser.add_argument("--out", type=Path, required=True, help="Shared output root for all paired methods")
    seed_args = parser.add_mutually_exclusive_group(required=True)
    seed_args.add_argument("--seed-manifest", type=Path, help="JSON manifest containing test_seeds")
    seed_args.add_argument("--seeds", nargs=8, type=int, help="Explicitly pass the frozen seeds 64000 through 64007")
    parser.add_argument("--tasks", nargs="+", type=int, choices=range(1, 5), default=(1, 2, 3, 4))
    parser.add_argument("--video", choices=("first-failure", "first", "none"), default="first-failure",
                        help="Save up to one replay per task, method, layout and station")
    script_dir = Path(__file__).resolve().parent
    archived_code = script_dir.parent.parent / ARCHIVE_08 / "05_复现材料"
    default_code = script_dir if (script_dir / "eval_stations.py").is_file() else archived_code
    parser.add_argument("--reference-code", type=Path, default=default_code,
                        help="Directory with stations.py and eval_stations.py from experiment 08")
    args = parser.parse_args()
    try:
        seeds = test_seeds(args.seed_manifest, args.seeds)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("--tasks must not contain duplicates")

    out = args.out / args.method
    out.mkdir(parents=True, exist_ok=True)
    base = args.reconstruction_base.resolve()
    if not base.is_dir():
        parser.error(f"Reconstruction base directory does not exist: {base}")
    with closing(connect_pairing(args.out / "initial_states.sqlite3")) as pairing:
        pending = []
        for task in args.tasks:
            checkpoint = args.checkpoint / f"T{task}" if args.method in TASK_CHECKPOINT_METHODS else args.checkpoint
            checkpoint = checkpoint.resolve()
            if not checkpoint.is_dir():
                parser.error(f"Checkpoint directory does not exist: {checkpoint}")
            path = out / f"T{task}.csv"
            if path.is_file():
                verify_completed(path, task, seeds, args.method, checkpoint, base, pairing)
            else:
                pending.append((path, task, checkpoint))
        if not pending:
            print(f"All {len(args.tasks)} task files already complete under {out}.")
            return

        reference = args.reference_code.resolve()
        if not all((reference / name).is_file() for name in ("stations.py", "eval_stations.py")):
            parser.error(f"Experiment 08 evaluator and station scripts were not found under {reference}")
        sys.path.insert(0, str(reference))
        import eval_stations as evaluator
        import imageio.v2 as imageio
        import numpy as np
        import stations
        import torch

        if tuple(stations.Y_CM) != HOME_CM or tuple(stations.LAYOUTS) != LAYOUTS:
            raise ValueError("The experiment 08 station homes or layout names differ from the frozen grid")
        for path, task, checkpoint in pending:
            evaluate_task(args, path, task, seeds, checkpoint, base, pairing, evaluator, stations, np, torch, imageio)


if __name__ == "__main__":
    main()
