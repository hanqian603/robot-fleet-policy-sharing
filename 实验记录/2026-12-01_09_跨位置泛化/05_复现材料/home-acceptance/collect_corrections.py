"""Collect successful state-feedback corrections from frozen expert roll-ins."""
import argparse
from collections import deque
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO, TextIOWrapper
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

REFERENCE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REFERENCE_DIR))
from cross_station_eval import TEST_SEEDS


TIP = "gripper0_grip_site"
DRAWER = "wooden_cabinet_1_middle_level"
DRAWER_BODY = "wooden_cabinet_1_cabinet_middle"
BOTTLE_BODY = "wine_bottle_1_main"
RACK = "wine_rack_1_top_region"
LAYOUTS = ("moving_table", "fixed_table")
DEFAULT_CHECKPOINTS = {1: Path("phase-experts/T1"), 4: Path("repaired-experts/T4")}
WARMUP_STEPS = 12
POLICY_LIMIT = 300
DATASETS = ("front", "wrist", "proprio", "action")
FIELDS = (
    "task", "layout", "seed", "phase", "checkpoint", "state_sha256", "handoff_state_sha256",
    "handoff_step", "handoff_reason", "prefix_steps", "teacher_steps", "outcome", "simulator_success",
    "handoff_gap_m", "handoff_angle_rad", "handoff_gripper_span_m", "handoff_object_motion_m",
    "prefix_min_gap_m", "teacher_min_gap_m", "teacher_first_close_step", "teacher_first_close_gap_m",
    "teacher_first_close_angle_rad", "teacher_min_gripper_span_m", "teacher_closed_span_m",
    "handoff_drawer_open_m", "final_drawer_open_m", "peak_drawer_open_m",
    "handoff_bottle_upright", "final_bottle_upright", "peak_bottle_lift_m", "final_bottle_to_rack_m",
    "file",
)


@dataclass(frozen=True)
class GraspState:
    gap: float
    height: float
    progress: float
    upright: float
    angle: float
    motion: float


def handoff_reason(task, phase, steps, state, closing, previously_closing, stalled):
    """Select a recoverable pre-grasp state before applying the pending action."""
    if steps < 6:
        return None
    new_close = closing and not previously_closing
    if task == 1:
        if state.progress >= .015:
            return None
        if phase == "near_grasp":
            if new_close and state.gap <= .145:
                return "drawer_pre_close"
            if state.gap <= .068:
                return "drawer_handle_proximity"
        elif stalled and state.gap <= .155:
            return "drawer_stalled_approach"
        return None

    recoverable = (state.upright > .85 and state.progress < .025 and state.motion < .075
                   and -.035 <= state.height <= .16)
    if not recoverable:
        return None
    if phase == "near_grasp":
        if new_close and state.gap <= .080:
            return "bottle_pre_close"
        if new_close and state.gap <= .145:
            return "bottle_early_pre_close"
        if not previously_closing and steps >= 20 and state.gap <= .065:
            return "bottle_early_approach"
        if stalled and state.gap <= .120:
            return "bottle_recoverable_approach"
    elif stalled and state.gap <= .155:
        return "bottle_stalled_approach"
    return None


def state_sha256(env):
    return hashlib.sha256(np.asarray(env.env.get_sim_state()).tobytes()).hexdigest()


class GraspGeometry:
    def __init__(self, env, task, phases):
        self.sim = env.env.sim
        self.task = task
        self.target = DRAWER_BODY if task == 1 else BOTTLE_BODY
        self.start = self.sim.data.get_body_xpos(self.target).copy()
        self.orientation = phases[1][1]
        self.offset = (np.array([.0028, .1016, .1104]) if task == 1 else phases[1][0] - self.start)
        self.initial_opening = self.drawer_opening() if task == 1 else 0.

    def drawer_opening(self):
        return abs(float(self.sim.data.get_joint_qpos(DRAWER)))

    def sample(self):
        data = self.sim.data
        target = data.get_body_xpos(self.target)
        delta = data.get_site_xpos(TIP) - (target + self.offset)
        angle = Rotation.from_matrix(self.orientation @ data.get_site_xmat(TIP).T).magnitude()
        progress = self.drawer_opening() - self.initial_opening if self.task == 1 else target[2] - self.start[2]
        upright = 1. if self.task == 1 else data.get_body_xmat(BOTTLE_BODY)[2, 2]
        return GraspState(float(np.linalg.norm(delta)), float(delta[2]), float(progress),
                          float(upright), float(angle), float(np.linalg.norm(target - self.start)))

    def bottle_to_rack(self):
        data = self.sim.data
        return float(np.linalg.norm(data.get_body_xpos(BOTTLE_BODY) - data.get_site_xpos(RACK)))


class TeacherRollout:
    """Record physics diagnostics while the existing scripted teacher steps the station."""

    def __init__(self, station, geometry, state, observation):
        self.station = station
        self.env = station.env
        self.geometry = geometry
        self.current = state
        self.steps = 0
        self.first_close_step = None
        self.first_close_gap = None
        self.first_close_angle = None
        self.closed_span = None
        self.min_span = float(np.ptp(observation["robot0_gripper_qpos"]))
        self.minimum_gap = state.gap
        self.peak_progress = max(0., state.progress)

    def step(self, action):
        closing = float(action[-1]) > 0
        if closing and self.first_close_step is None:
            self.first_close_step = self.steps + 1
            self.first_close_gap = self.current.gap
            self.first_close_angle = self.current.angle
        result = self.station.step(action)
        self.steps += 1
        self.current = self.geometry.sample()
        self.minimum_gap = min(self.minimum_gap, self.current.gap)
        self.peak_progress = max(self.peak_progress, self.current.progress)
        span = float(np.ptp(result[0]["robot0_gripper_qpos"]))
        self.min_span = min(self.min_span, span)
        if closing:
            self.closed_span = span if self.closed_span is None else min(self.closed_span, span)
        return result


def collect(env, task_no, language, policy, seed, phase, predict, episode, waypoints, encode_state):
    obs = env.reset(seed=seed)
    result = {"state_sha256": state_sha256(env)}
    for _ in range(WARMUP_STEPS):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    if env.env.check_success():
        raise RuntimeError(f"Seed {seed} completed the task before the policy rollout")

    geometry = GraspGeometry(env, task_no, waypoints(env, task_no - 1))
    pending = deque()
    gaps = deque(maxlen=12)
    previous_close = False
    done = False
    min_gap = float("inf")
    peak_progress = 0.
    steps = 0
    reason = None
    while steps < POLICY_LIMIT:
        state = geometry.sample()
        min_gap = min(min_gap, state.gap)
        peak_progress = max(peak_progress, state.progress)
        gaps.append(state.gap)
        if not pending:
            pending.extend(predict(policy, obs, language))
        action = np.asarray(pending.popleft())
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"Invalid policy action at seed {seed}, step {steps}")
        closing = action[-1] > 0
        stalled = steps >= 20 and len(gaps) == gaps.maxlen and max(gaps) - min(gaps) <= .014
        reason = handoff_reason(task_no, phase, steps, state, closing, previous_close, stalled)
        if reason is not None:
            break
        obs, _, done, _ = env.step(action.tolist())
        previous_close = closing
        steps += 1
        if done:
            break

    result.update(prefix_steps=steps, prefix_min_gap_m=min_gap, teacher_steps=0,
                  simulator_success=int(env.env.check_success()))
    rows = []
    if reason is None:
        if bool(done) != bool(result["simulator_success"]):
            raise RuntimeError(f"Policy terminal flag disagrees with simulator at seed {seed}")
        result["outcome"] = "policy_success" if done else "no_handoff"
        final = geometry.sample()
        peak_progress = max(peak_progress, final.progress)
    else:
        result.update(handoff_step=steps, handoff_reason=reason, handoff_state_sha256=state_sha256(env),
                      handoff_gap_m=state.gap, handoff_angle_rad=state.angle,
                      handoff_gripper_span_m=float(np.ptp(obs["robot0_gripper_qpos"])),
                      handoff_object_motion_m=state.motion)
        if task_no == 1:
            result["handoff_drawer_open_m"] = geometry.drawer_opening()
        else:
            result["handoff_bottle_upright"] = state.upright
        teacher = TeacherRollout(env, geometry, state, obs)
        ok, teacher_rows, _ = episode(teacher, task_no - 1, seed, record=True, compact=True,
                                      encode_state=encode_state, observation=obs, bottle_alignment=task_no == 4)
        sim_success = bool(env.env.check_success())
        if bool(ok) != sim_success or len(teacher_rows) != teacher.steps or (ok and not teacher_rows):
            raise RuntimeError(f"Teacher terminal flag or recorded rows disagree with simulator at seed {seed}")
        result.update(teacher_steps=teacher.steps, outcome="recovered" if ok else "teacher_failed",
                      simulator_success=int(sim_success), teacher_min_gap_m=teacher.minimum_gap,
                      teacher_first_close_step=teacher.first_close_step,
                      teacher_first_close_gap_m=teacher.first_close_gap,
                      teacher_first_close_angle_rad=teacher.first_close_angle,
                      teacher_min_gripper_span_m=teacher.min_span, teacher_closed_span_m=teacher.closed_span)
        if ok:
            rows = teacher_rows
        final = teacher.current
        peak_progress = max(peak_progress, teacher.peak_progress)

    if task_no == 1:
        result.update(final_drawer_open_m=geometry.drawer_opening(),
                      peak_drawer_open_m=geometry.initial_opening + peak_progress)
    else:
        result.update(final_bottle_upright=final.upright, peak_bottle_lift_m=peak_progress,
                      final_bottle_to_rack_m=geometry.bottle_to_rack())
    return result, rows


def write_demo(path, rows, attrs):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=".partial", delete=False) as stream:
        partial = Path(stream.name)
    try:
        with h5py.File(partial, "w") as file:
            for col, name in enumerate(DATASETS):
                file.create_dataset(name, data=np.stack([row[col] for row in rows]), compression="lzf")
            file.attrs.update({key: value for key, value in attrs.items() if value is not None})
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def saved_attempt(path, task_name):
    with h5py.File(path, "r") as file:
        attrs = file.attrs
        lengths = {file[name].shape[0] for name in DATASETS if name in file}
        if (set(file) != set(DATASETS) or lengths != {int(attrs["teacher_steps"])} or 0 in lengths
                or attrs["task"] != task_name or attrs["state_format"] != "libero_goal" or attrs["success"] != 1):
            raise ValueError(f"Invalid completed correction {path}")
        return {**{key: attrs[key] for key in FIELDS if key in attrs},
                "task": int(attrs["station"]), "file": path.name}


def resume_attempts(raw, args, task_name):
    """Validate the journal and recover an H5 committed immediately before an interruption."""
    raw.seek(0)
    contents = raw.read()
    end = contents.rfind(b"\n") + 1
    lines = contents[:end].splitlines(keepends=True)
    reader = csv.DictReader(StringIO(contents[:end].decode("utf-8"), newline=""), strict=True)
    if reader.fieldnames is not None and tuple(reader.fieldnames) != FIELDS:
        raise ValueError("Existing attempts.csv uses a different schema")
    rows = []
    previous_line = reader.line_num
    for row in reader:
        if None in row.values():
            if reader.line_num != len(lines):
                raise ValueError(f"Incomplete attempt at line {reader.line_num} in attempts.csv")
            end = sum(len(line) for line in lines[:previous_line])
            break
        if None in row:
            raise ValueError(f"Unexpected extra fields at line {reader.line_num} in attempts.csv")
        rows.append(row)
        previous_line = reader.line_num
    seeds = range(args.start, args.start + args.attempts)
    identity = (str(args.task), args.layout, args.phase, str(args.checkpoint))

    def validate(row, seed):
        actual = tuple(str(row[key]) for key in ("task", "layout", "phase", "checkpoint"))
        if actual != identity or str(row["seed"]) != str(seed) or seed not in seeds:
            raise ValueError(f"Existing collection settings or seed order differ at seed {seed}")

    saved = set()
    for seed, row in enumerate(rows, args.start):
        validate(row, seed)
        name = row["file"]
        if row["outcome"] == "recovered":
            if name != f"correction-{seed}.h5" or row["simulator_success"] != "1":
                raise ValueError(f"Invalid successful correction record for seed {seed}")
            attempt = saved_attempt(args.out / name, task_name)
            validate(attempt, seed)
            if any(str(attempt[key]) != row[key] for key in ("outcome", "simulator_success", "teacher_steps")):
                raise ValueError(f"Saved correction disagrees with attempts.csv for seed {seed}")
            saved.add(name)
        elif name != "":
            raise ValueError(f"Unexpected correction filename at seed {seed}")

    unlogged = {path.name for path in args.out.glob("correction-*.h5")} - saved
    orphan = None
    if unlogged:
        next_seed = args.start + len(rows)
        name = f"correction-{next_seed}.h5"
        if unlogged != {name}:
            raise ValueError(f"Unexpected unlogged correction files in {args.out}: {sorted(unlogged)}")
        orphan = saved_attempt(args.out / name, task_name)
        validate(orphan, next_seed)
        if orphan["outcome"] != "recovered" or orphan["simulator_success"] != 1:
            raise ValueError(f"Unlogged correction for seed {next_seed} is missing simulator success")
    if end != len(contents):
        raw.truncate(end)
    raw.seek(0, 2)
    return rows, orphan


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=DEFAULT_CHECKPOINTS, required=True)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--attempts", type=int, default=120)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("near_grasp", "stalled"), default="near_grasp")
    args = parser.parse_args(argv)
    seeds = range(args.start, args.start + args.attempts)
    if not 0 < args.count <= args.attempts or args.start < 0:
        parser.error("Require a nonnegative seed start and 0 < --count <= --attempts")
    if any(seed in seeds for seed in TEST_SEEDS):
        parser.error("Correction collection cannot use frozen main experiment seeds 64000–64007")
    if args.task == 4 and args.layout != "fixed_table":
        parser.error("T4 acquisition corrections use the fixed_table layout")
    args.checkpoint = (args.checkpoint or DEFAULT_CHECKPOINTS[args.task]).resolve()
    return args


def main():
    args = parse_args()
    from collect_home_demos import native_state
    from experiments.robot.libero import run_libero_eval as ev
    from qualify_experts import predict, public_policy
    from reference import episode, waypoints
    from stations import TASKS, Y_CM, Station, get_task

    args.out.mkdir(parents=True, exist_ok=True)
    task_idx = args.task - 1
    task_name = TASKS[task_idx]
    with (args.out / "attempts.csv").open("a+b") as raw:
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(raw, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recorded, orphan = resume_attempts(raw, args, task_name)
        complete = sum(row["outcome"] == "recovered" for row in recorded)
        trials = len(recorded)
        new_report = raw.tell() == 0
        with TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            if new_report:
                writer.writeheader()
                stream.flush()
            if orphan is not None:
                writer.writerow(orphan)
                stream.flush()
                trials += 1
                complete += 1
            if complete < args.count and trials < args.attempts:
                task, _ = get_task(task_idx)
                policy = public_policy(args.checkpoint, f"T{args.task}")
                env = Station(task, args.layout, Y_CM[task_idx], 224)
                try:
                    for seed in range(args.start + trials, args.start + args.attempts):
                        ev.set_seed_everywhere(seed)
                        outcome, rows = collect(env, args.task, task.language, policy, seed, args.phase,
                                                predict, episode, waypoints, native_state)
                        attempt = dict(task=args.task, layout=args.layout, seed=seed, phase=args.phase,
                                       checkpoint=str(args.checkpoint), **outcome)
                        if rows:
                            path = args.out / f"correction-{seed}.h5"
                            attrs = dict(attempt, task=task_name, station=args.task,
                                         teacher="reference-recovery", success=1, state_format="libero_goal")
                            write_demo(path, rows, attrs)
                            attempt["file"] = path.name
                            complete += 1
                        writer.writerow(attempt)
                        stream.flush()
                        trials += 1
                        reason = outcome.get("handoff_reason", "-")
                        print(f"T{args.task} {args.layout} seed={seed} {outcome['outcome']} {reason} "
                              f"policy={outcome['prefix_steps']} teacher={outcome['teacher_steps']} "
                              f"saved={complete}/{args.count}", flush=True)
                        if complete == args.count:
                            break
                finally:
                    env.close()
    print(f"Saved {complete}/{args.count} corrections after {trials} attempts in {args.out}", flush=True)
    return 0 if complete >= args.count else 3


if __name__ == "__main__":
    raise SystemExit(main())
