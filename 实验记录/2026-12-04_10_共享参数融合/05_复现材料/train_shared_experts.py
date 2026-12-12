"""Train four native H8 action heads against one Goal trunk."""
import argparse
from contextlib import ExitStack
from copy import copy, deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
from shutil import copy2
import sys
import time
from types import SimpleNamespace

import torch

TASK_KEYS = ("T1", "T2", "T3", "T4")
HEAD = "action_head--checkpoint.pt"
PROJECTOR = "proprio_projector--checkpoint.pt"
STATS = "dataset_statistics.json"
MODEL = "model.safetensors"
PHYSICAL_ACTION = dict(q01=[-1.0] * 6 + [0.0], q99=[1.0] * 7, mask=[True] * 6 + [False])
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def balanced_step(optimizer, parameters, loss_for):
    optimizer.zero_grad(set_to_none=True)
    for key in TASK_KEYS:
        loss = loss_for(key)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss for {key}")
        (loss / len(TASK_KEYS)).backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()


def verified_sources(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    stats = {}
    for key in TASK_KEYS:
        record = records[key]
        checkpoint = Path(record["checkpoint"])
        if record["status"] != "passed":
            raise ValueError(f"{key} has no accepted weights")
        for component in (HEAD, PROJECTOR, STATS):
            if digest(checkpoint / component) != record["sha256"][component]:
                raise ValueError(f"Unverified warm start: {checkpoint / component}")
        stats[key] = json.loads((checkpoint / STATS).read_text(encoding="utf-8"))[key]
        if stats[key]["action"] != PHYSICAL_ACTION:
            raise ValueError(f"{key} does not use physical motion targets")
    return records, stats


def load_demos(data, records, stack):
    import h5py
    import numpy as np
    from stations import LAYOUTS, TASKS, Y_CM

    groups, manifest = {}, {}
    for index, key in enumerate(TASK_KEYS):
        groups[key], manifest[key] = [], {}
        accepted_seeds = range(77500 + index * 80, 77500 + (index + 1) * 80)
        for layout in LAYOUTS:
            paths = sorted((data / layout / key).glob("teacher-*.h5"))
            if len(paths) < 24:
                raise ValueError(f"{key}/{layout} needs at least 24 successful demonstrations; found {len(paths)}")
            group, entries = [], []
            for path in paths:
                episode = stack.enter_context(h5py.File(path, "r"))
                seed = int(episode.attrs["seed"])
                expected = dict(task=TASKS[index], station=index + 1, layout=layout,
                                offset_cm=Y_CM[index], success=1, state_format="libero_goal",
                                teacher="qualified_native_policy",
                                teacher_head_sha256=records[key]["sha256"][HEAD])
                if seed not in accepted_seeds or path.name != f"teacher-{seed}.h5" or any(
                    episode.attrs[name] != value for name, value in expected.items()
                ):
                    raise ValueError(f"Invalid training provenance in {path}")
                action, proprio = episode["action"][:], episode["proprio"][:]
                frames = len(action)
                if frames == 0 or action.shape != (frames, 7) or proprio.shape != (frames, 8):
                    raise ValueError(f"Invalid H8 targets in {path}")
                if not np.isfinite(action).all() or not np.isfinite(proprio).all():
                    raise ValueError(f"Nonfinite H8 targets in {path}")
                if not np.isin(action[:, 6], (-1, 1)).all():
                    raise ValueError(f"Invalid binary gripper actions in {path}")
                for camera in ("front", "wrist"):
                    if episode[camera].shape != (frames, 224, 224, 3) or episode[camera].dtype != np.uint8:
                        raise ValueError(f"Invalid {camera} observations in {path}")
                grip = action[:, 6] > 0
                switches = np.flatnonzero(grip[1:] != grip[:-1]) + 1
                focus = key == "T4" and layout == "fixed_table"
                if focus:
                    closures = np.flatnonzero(grip[1:] & ~grip[:-1]) + 1
                    switches = closures[:1] if len(closures) else switches
                window = np.arange(-20, 15) if focus else np.arange(-8, 9)
                near_switch = np.flatnonzero(np.isin(np.arange(frames), (switches[:, None] + window).ravel()))
                group.append((episode, near_switch, .55 if focus else .35))
                entries.append(dict(path=str(path.relative_to(data)), seed=seed, frames=frames,
                                    motion_values_saturated=int((np.abs(action[:, :6]) > 1.0).sum()),
                                    sha256=digest(path)))
            groups[key].append(group)
            manifest[key][layout] = entries
    return groups, manifest


def stage_goal(base, view):
    view.mkdir()
    for source in base.iterdir():
        if not source.is_file() or ".back." in source.name:
            continue
        if source.suffix in {".pt", ".safetensors"}:
            (view / source.name).symlink_to(source.resolve(strict=True))
        else:
            copy2(source, view / source.name)


def native_forward():
    spec = importlib.util.spec_from_file_location("native_finetune", "/workspace/MergeVLA/vla-scripts/finetune.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native.run_forward_pass


def develop(backbone, heads, projectors, processor, config, tasks, seeds):
    from adapt_specialist import evaluate
    from stations import Y_CM

    details, counts, steps = {}, [], 0
    backbone.eval()
    for index, key in enumerate(TASK_KEYS):
        task, states = tasks[key]
        head = deepcopy(heads[key]).bfloat16().eval()
        cfg = copy(config)
        cfg.expert_name = cfg.unnorm_key = key
        _, details[key] = evaluate((cfg, backbone, head, projectors[key], processor),
                                  index, task, states, None, seeds, (Y_CM[index],))
        for rows in details[key].values():
            counts.append(sum(row["success"] for row in rows))
            steps += sum(row["steps"] for row in rows)
    return (min(counts), sum(counts), -steps), details


def save_candidate(work, base_view, backbone, heads, source, stats, provenance, frozen):
    shared = work / "backbone"
    shared.mkdir(parents=True, exist_ok=True)
    if frozen:
        if not (shared / MODEL).is_symlink():
            (shared / MODEL).symlink_to((base_view / MODEL).resolve(strict=True))
            copy2(base_view / "config.json", shared / "config.json")
    else:
        backbone.save_pretrained(shared, max_shard_size="5GB")
    backbone_hash = digest(shared / MODEL)
    if frozen and backbone_hash != provenance["goal_backbone_sha256"]:
        raise ValueError("Frozen checkpoint changed the Goal backbone")
    if not frozen and backbone_hash == provenance["goal_backbone_sha256"]:
        raise ValueError("Joint checkpoint retained the original Goal backbone")
    exports = {}
    for key in TASK_KEYS:
        dest = work / key
        dest.mkdir(exist_ok=True)
        if not (dest / MODEL).exists():
            for path in base_view.iterdir():
                if path.is_file() and ".back." not in path.name and path.name not in {MODEL, HEAD, PROJECTOR, STATS}:
                    copy2(path, dest / path.name)
        copy2(shared / "config.json", dest / "config.json")
        if not (dest / MODEL).is_symlink():
            (dest / MODEL).symlink_to(Path("..") / "backbone" / MODEL)
        if (dest / MODEL).resolve(strict=True) != (shared / MODEL).resolve(strict=True):
            raise ValueError(f"{key} did not export the common backbone")
        torch.save({name: value.detach().bfloat16().cpu() for name, value in heads[key].state_dict().items()},
                   dest / HEAD)
        copy2(Path(source[key]["checkpoint"]) / PROJECTOR, dest / PROJECTOR)
        projector_hash = digest(dest / PROJECTOR)
        if projector_hash != source[key]["sha256"][PROJECTOR]:
            raise ValueError(f"{key} projector changed")
        write_json(dest / STATS, {key: stats[key]})
        exports[key] = {MODEL: backbone_hash, HEAD: digest(dest / HEAD), PROJECTOR: projector_hash,
                        STATS: digest(dest / STATS), "config.json": digest(dest / "config.json")}
    if len({hashes[HEAD] for hashes in exports.values()}) != len(TASK_KEYS):
        raise ValueError("Expected four distinct action heads")
    write_json(work / "manifest.json", dict(provenance, exports=exports))


def train(args, sources, stats, groups, demonstrations):
    import numpy as np
    from peft import LoraConfig, get_peft_model
    from torch.nn import functional as F
    from adapt_specialist import batch
    from experiments.robot.openvla_utils import get_action_head, get_proprio_projector
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSBatchTransform
    from qualify_experts import public_policy
    from stations import Y_CM, get_task

    args.out.mkdir(parents=True, exist_ok=False)
    base_view = args.out / "goal-view"
    stage_goal(args.base, base_view)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = {key: np.random.default_rng(args.seed + i) for i, key in enumerate(TASK_KEYS)}
    config, backbone, goal_head, goal_projector, processor = public_policy(base_view, "libero_goal")
    num_patches = goal_head.num_task_tokens
    del goal_head, goal_projector
    backbone.requires_grad_(False)
    backbone.norm_stats.update(stats)
    frozen = args.variant == "frozen"
    counts = {"shared_backbone": sum(p.numel() for p in backbone.parameters())}
    model = backbone if frozen else get_peft_model(backbone, LoraConfig(
        r=8, lora_alpha=16, target_modules="all-linear", init_lora_weights="gaussian",
    ))
    # Action queries are part of the original shared trunk in both variants.
    shared_parameters = [p for p in model.parameters() if p.requires_grad]
    if bool(shared_parameters) == frozen:
        raise ValueError("Unexpected trainability for the shared trunk")
    heads, projectors = {}, {}
    for key in TASK_KEYS:
        cfg = copy(config)
        cfg.pretrained_checkpoint = sources[key]["checkpoint"]
        heads[key] = get_action_head(cfg, backbone.llm_dim).float().requires_grad_(True)
        heads[key].num_task_tokens = num_patches
        projectors[key] = get_proprio_projector(cfg, backbone.llm_dim, 8).requires_grad_(False).eval()
    counts.update(shared_trainable=sum(p.numel() for p in shared_parameters),
                  action_heads={key: sum(p.numel() for p in head.parameters()) for key, head in heads.items()},
                  frozen_projectors={key: sum(p.numel() for p in proj.parameters()) for key, proj in projectors.items()})
    head_parameters = [p for head in heads.values() for p in head.parameters()]
    optimizer_groups = [dict(params=head_parameters, lr=args.head_lr)]
    if shared_parameters:
        optimizer_groups.append(dict(params=shared_parameters, lr=args.lora_lr))
    optimizer = torch.optim.AdamW(optimizer_groups, foreach=False)
    tokenizer = ActionTokenizer(processor.tokenizer)
    transform = RLDSBatchTransform(tokenizer, processor.tokenizer, processor.image_processor.apply_transform,
                                   PurePromptBuilder, use_wrist_image=True, use_minivlm=True)
    collator = PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                                               processor.tokenizer.pad_token_id, padding_side="right")
    forward = native_forward()
    tasks = {key: get_task(i) for i, key in enumerate(TASK_KEYS)}
    counters = dict.fromkeys(TASK_KEYS, 0)
    progress = {}

    def loss_for(key):
        values = batch(groups[key], rng[key], transform, collator, stats[key], key, tasks[key][0].language, 1, config)
        # The OSC_POSE controller clips these six commands before executing them.
        values["actions"][..., :6].clamp_(-1.0, 1.0)
        predicted = []

        def predict(*inputs, **kwargs):
            output = heads[key].predict_action(*inputs, **kwargs)
            predicted.append(output)
            return output

        with torch.autocast("cuda", dtype=torch.bfloat16):
            forward(vla=model, action_head=SimpleNamespace(module=SimpleNamespace(predict_action=predict)),
                    proprio_projector=projectors[key], batch=values, action_tokenizer=tokenizer,
                    device_id=0, use_l1_regression=True, use_proprio=True, use_film=False,
                    num_patches=num_patches, cfg=SimpleNamespace(phase="Inference"))
            prediction = predicted.pop().float()
            target = values["actions"].float()
            motion = F.l1_loss(prediction[..., :6], target[..., :6])
            gripper = F.binary_cross_entropy_with_logits(4 * (prediction[..., 6] - .5), target[..., 6])
            loss = motion + .18 * gripper + .12 * F.l1_loss(prediction[..., 6], target[..., 6])
        progress[key] = dict(motion_l1=motion.item(), gripper_bce=gripper.item(), loss=loss.item())
        counters[key] += 1
        return loss

    provenance = dict(variant=args.variant, goal_path=str(args.base.resolve()),
                      goal_backbone_sha256=digest(args.base / MODEL), qualified_sources=sources,
                      training_data=str(args.data.resolve()), demonstrations=demonstrations,
                      parameter_counts=counts, physical_action_stats=PHYSICAL_ACTION,
                      task_examples_per_step=dict.fromkeys(TASK_KEYS, 1), optimizer="AdamW",
                      horizon=8, head_lr=args.head_lr, lora_lr=None if frozen else args.lora_lr,
                      lora_rank=0 if frozen else 8, lora_alpha=None if frozen else 16,
                      lora_target_modules=None if frozen else "all-linear", random_seed=args.seed,
                      match_policy_image_preprocess=True, action_queries_trainable=False,
                      motion_target_clamp=[-1.0, 1.0],
                      sampling="uniform layout then episode, with gripper transition weighting",
                      development_offsets_cm=dict(zip(TASK_KEYS, Y_CM)), dev_seeds=args.dev_seeds,
                      max_updates=args.updates, dev_interval=args.interval)
    print(json.dumps({"variant": args.variant, "parameter_counts": counts}), flush=True)
    best, started = None, time.monotonic()
    candidate = args.out / "selected.pending"
    for step in range(1, args.updates + 1):
        model.train(not frozen)
        for head in heads.values():
            head.train()
        balanced_step(optimizer, head_parameters + shared_parameters, loss_for)
        if step == 1 or step % 30 == 0:
            print(json.dumps(dict(step=step, tasks=progress, task_examples=counters,
                                  seconds=round(time.monotonic() - started, 1),
                                  peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20))), flush=True)
        if step % args.interval != 0 and step != args.updates:
            continue
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        # Score exactly the bfloat16 merged trunk and heads that native inference will load.
        screened = backbone if frozen else deepcopy(model).merge_and_unload(safe_merge=True)
        if not frozen:
            screened.to(torch.bfloat16)
        score, details = develop(screened, heads, projectors, processor, config, tasks, args.dev_seeds)
        result = dict(step=step, score=score, details=details)
        print(json.dumps(result), flush=True)
        with (args.out / "development.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result) + "\n")
        if best is None or score > best["score"]:
            best = result
            save_candidate(candidate, base_view, screened, heads, sources, stats,
                           dict(provenance, selected=best), frozen)
        del screened
    selected = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    write_json(candidate / "manifest.json", dict(selected, completed_optimizer_steps=step, task_examples_seen=counters))
    candidate.replace(args.out / "selected")
    print("EXPORTED", args.out / "selected", best["step"], best["score"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("frozen", "joint"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "weights" / "goal")
    parser.add_argument("--qualified", type=Path, default=ROOT / "qualified-models.json")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "demos")
    parser.add_argument("--validate-sources-only", action="store_true")
    parser.add_argument("--validate-data-only", action="store_true")
    parser.add_argument("--updates", type=int, default=360)
    parser.add_argument("--interval", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--head-lr", type=float, default=3e-5)
    parser.add_argument("--lora-lr", type=float, default=1e-5)
    parser.add_argument("--dev-seeds", type=int, nargs="+", default=[78000, 78001])
    args = parser.parse_args()
    if args.updates <= 0 or args.interval <= 0 or min(args.head_lr, args.lora_lr) <= 0:
        parser.error("Optimizer steps, development interval and learning rates must be positive")
    seeds = set(args.dev_seeds)
    if len(seeds) != len(args.dev_seeds) or not seeds.issubset(range(78000, 78100)):
        parser.error("Development uses distinct seeds from 78000 to 78099")
    sources, stats = verified_sources(args.qualified)
    if args.validate_sources_only:
        print(json.dumps(dict(tasks=list(stats), physical_action_stats=PHYSICAL_ACTION,
                              goal_backbone_sha256=digest(args.base / MODEL))))
        return
    sys.path.insert(0, str(ROOT / "multistation-direct"))
    sys.path.insert(1, str(ROOT))
    with ExitStack() as stack:
        groups, manifest = load_demos(args.data, sources, stack)
        counts = {key: {layout: len(episodes) for layout, episodes in cells.items()} for key, cells in manifest.items()}
        print("VALIDATED", json.dumps(counts), flush=True)
        if not args.validate_data_only:
            train(args, sources, stats, groups, manifest)


if __name__ == "__main__":
    main()
