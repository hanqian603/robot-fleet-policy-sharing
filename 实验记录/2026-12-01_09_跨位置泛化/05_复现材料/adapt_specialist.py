"""Adapt a public Goal policy to a task, then export native weights."""
import argparse
import copy
import importlib.util
import json
import random
import time
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F

from experiments.robot.openvla_utils import normalize_proprio, prepare_images_for_vla, resize_image_for_policy
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import NUM_ACTIONS_CHUNK
from prismatic.vla.datasets import RLDSBatchTransform
from qualify_experts import public_policy, run
from stations import LAYOUTS, TASKS, Station, Y_CM, get_task


NINE_STATION_OFFSETS = tuple(range(-12, 13, 3))


def use_physical_motion_outputs(head, stats):
    """Reparameterize the output layer while preserving the physical action."""
    layer = head.model.fc2
    motion_low = torch.as_tensor(stats["action"]["q01"][:6], device=layer.weight.device)
    motion_high = torch.as_tensor(stats["action"]["q99"][:6], device=layer.weight.device)
    scale, offset = (motion_high - motion_low) / 2, (motion_high + motion_low) / 2
    assert stats["action"]["mask"] == [True] * 6 + [False]
    with torch.no_grad():
        sample = torch.linspace(-1, 1, layer.in_features, device=layer.weight.device)
        before = layer(sample)
        layer.weight[:6].mul_(scale[:, None])
        layer.bias[:6].mul_(scale).add_(offset)
        after = layer(sample)
        torch.testing.assert_close(after[:6], before[:6] * scale + offset, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(after[6], before[6])
    stats = copy.deepcopy(stats)
    stats["action"] = {"q01": [-1.] * 6 + [0.], "q99": [1.] * 7, "mask": [True] * 6 + [False]}
    return stats


def match_policy_image(image, cfg):
    resized = resize_image_for_policy(image, 224)
    return np.asarray(prepare_images_for_vla([resized], cfg)[0], dtype=np.uint8)


def batch(groups, rng, transform, collator, stats, key, language, size, vision_cfg=None):
    rows = []
    for _ in range(size):
        group = groups[int(rng.integers(len(groups)))]
        ep, near_switch, probability = group[int(rng.integers(len(group)))]
        if len(near_switch) and rng.random() < probability:
            frame = int(rng.choice(near_switch))
        else:
            frame = int(rng.integers(len(ep["action"])))
        action = ep["action"][frame:frame + NUM_ACTIONS_CHUNK].astype(np.float32)
        missing = NUM_ACTIONS_CHUNK - len(action)
        if missing:
            action = np.pad(action, ((0, missing), (0, 0)), mode="edge")
        action[:, 6] = (1 - action[:, 6]) / 2
        state = normalize_proprio(ep["proprio"][frame], stats["proprio"]).astype(np.float32)
        front, wrist = ep["front"][frame], ep["wrist"][frame]
        if vision_cfg is not None:
            front = match_policy_image(front, vision_cfg)
            wrist = match_policy_image(wrist, vision_cfg)
        rows.append(transform(dict(
            dataset_name=key, action=action,
            observation=dict(image_primary=[front], image_wrist=[wrist], proprio=state),
            task={"language_instruction": language.encode()},
        )))
    return {name: value.cuda() if isinstance(value, torch.Tensor) else value
            for name, value in collator(rows).items()}


def evaluate(policy, task_idx, task, states, dev, dev_seeds, offsets):
    rows = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for layout in LAYOUTS:
            rows[layout] = []
            for offset in offsets:
                env = Station(task, layout, offset, 224)
                try:
                    for index in (dev_seeds or dev):
                        initial, seed = (None, index) if dev_seeds else (states[index], 7)
                        ok, steps, _ = run(env, task_idx, task, initial, seed, policy, "goal", False)
                        rows[layout].append(dict(trial=index, seed=seed, offset_cm=offset,
                                                 success=int(ok), steps=steps))
                finally:
                    env.close()
    counts = [sum(r["success"] for r in group) for group in rows.values()]
    speed = -sum(r["steps"] for group in rows.values() for r in group)
    return (min(counts), sum(counts), speed), rows


def load_demonstrations(args, stack, key, idx, offsets):
    groups, manifests = [], {}
    for station, offset in enumerate(offsets, 1):
        for layout in LAYOUTS:
            folder = args.data / f"S{station}" / layout if args.nine_station else args.data / layout
            paths = sorted((folder / key).glob("script-*.h5" if args.nine_station else "*.h5"))
            if (len(paths) != 16 if args.nine_station else len(paths) < 12):
                raise ValueError(f"{folder / key} has {len(paths)} complete demonstrations")
            group, entries = [], []
            for path in paths:
                episode = stack.enter_context(h5py.File(path, "r"))
                attrs = episode.attrs
                seed = int(attrs["seed"])
                assert attrs["state_format"] == "libero_goal" and attrs["success"] == 1, path
                assert attrs["task"] == TASKS[idx] and attrs["layout"] == layout, path
                assert attrs["station"] == args.task, path
                if args.nine_station:
                    assert attrs["offset_cm"] == offset and attrs["teacher"] == "script", path
                    assert 71000 <= seed < 76000 and path.name == f"script-{seed}.h5", path
                    frames = len(episode["action"])
                    assert frames > 0 and episode["action"].shape == (frames, 7), path
                    assert episode["proprio"].shape == (frames, 8), path
                    for camera in ("front", "wrist"):
                        assert episode[camera].shape == (frames, 224, 224, 3), path
                        assert episode[camera].dtype == np.uint8, path
                    assert np.isfinite(episode["action"][:]).all(), path
                    assert np.isfinite(episode["proprio"][:]).all(), path
                    with path.open("rb") as stream:
                        digest = sha256()
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            digest.update(chunk)
                    entries.append(dict(path=str(path.relative_to(args.data)), seed=seed,
                                        frames=frames, sha256=digest.hexdigest()))
                else:
                    assert 50000 <= seed < 60000, path
                    entries.append(path.name)
                grip = episode["action"][:, 6] > 0
                switches = np.flatnonzero(grip[1:] != grip[:-1]) + 1
                focus = args.fixed_grasp_focus and layout == "fixed_table"
                if focus:
                    closures = np.flatnonzero(grip[1:] & ~grip[:-1]) + 1
                    switches = closures[:1] if len(closures) else switches
                window = np.arange(-20, 15) if focus else np.arange(-8, 9)
                frames = np.flatnonzero(np.isin(np.arange(len(grip)), (switches[:, None] + window).ravel()))
                group.append((episode, frames, .55 if focus else .35))
            groups.append(group)
            if args.nine_station:
                manifests[f"S{station}/{layout}"] = dict(offset_cm=offset, episodes=entries)
            else:
                manifests[layout] = entries
    return groups, manifests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=int, choices=range(1, 5))
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("weights/goal"))
    p.add_argument("--base-key", default="libero_goal")
    p.add_argument("--data", type=Path, default=Path("training-data"))
    p.add_argument("--updates", type=int, default=960)
    p.add_argument("--interval", type=int, default=240)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--horizon", type=int, choices=(2, 4, 8), default=8)
    p.add_argument("--dev", type=int, nargs="+", default=[0, 1, 10, 11])
    p.add_argument("--dev-seeds", type=int, nargs="+")
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument("--fixed-grasp-focus", action="store_true")
    p.add_argument("--match-vision-preprocess", action="store_true")
    p.add_argument("--nine-station", action="store_true")
    p.add_argument("--validate-data-only", action="store_true")
    args = p.parse_args()
    assert args.updates > 0 and args.interval > 0 and args.batch > 0
    assert len(set(args.dev)) == len(args.dev) and set(args.dev) <= {0, 1, 10, 11}
    assert args.lr_scale > 0
    if args.nine_station and not args.dev_seeds:
        p.error("Nine-station development requires explicitly reserved --dev-seeds.")
    if args.dev_seeds:
        first, last = (76200, 76300) if args.nine_station else (63100, 63200)
        assert len(set(args.dev_seeds)) == len(args.dev_seeds)
        assert all(first <= s < last for s in args.dev_seeds)
    idx = args.task - 1
    key = f"T{args.task}"
    offsets = NINE_STATION_OFFSETS if args.nine_station else (Y_CM[idx],)
    if args.validate_data_only:
        with ExitStack() as stack:
            groups, _ = load_demonstrations(args, stack, key, idx, offsets)
            print(f"VALIDATED {key} {len(groups)} cells {sum(map(len, groups))} demonstrations")
        return
    task, states = get_task(idx)
    work = args.out / key
    work.mkdir(parents=True, exist_ok=False)
    seed = 49 + args.task
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg, backbone, head, projector, processor = public_policy(args.base, args.base_key, args.horizon)
    head, projector = head.float(), projector.float()
    stats = use_physical_motion_outputs(head, backbone.norm_stats[cfg.unnorm_key])
    backbone.norm_stats[key] = stats
    cfg.unnorm_key = key
    processor.save_pretrained(work)
    model = get_peft_model(backbone, LoraConfig(
        r=8, lora_alpha=16, target_modules="all-linear", init_lora_weights="gaussian",
    ))
    model.base_model.model.action_queries.weight.requires_grad_(True)
    # Small updates preserve the released robot policy while specializing it to the new station.
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if p.requires_grad], lr=1e-5 * args.lr_scale),
        dict(params=list(head.parameters()) + list(projector.parameters()), lr=3e-5 * args.lr_scale),
    ])
    spec = importlib.util.spec_from_file_location("native_finetune", "/workspace/MergeVLA/vla-scripts/finetune.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    tokenizer = ActionTokenizer(processor.tokenizer)
    transform = RLDSBatchTransform(tokenizer, processor.tokenizer, processor.image_processor.apply_transform,
                                   PurePromptBuilder, use_wrist_image=True, use_minivlm=True)
    collator = PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                                               processor.tokenizer.pad_token_id, padding_side="right")
    captured = {}

    def predict(*inputs, **kwargs):
        captured["action"] = head.predict_action(*inputs, **kwargs)
        return captured["action"]

    fit_args = dict(
        vla=model, action_head=SimpleNamespace(module=SimpleNamespace(predict_action=predict)),
        proprio_projector=projector, action_tokenizer=tokenizer, device_id=0,
        use_l1_regression=True, use_proprio=True, use_film=False, num_patches=head.num_task_tokens,
        cfg=SimpleNamespace(phase="Inference"),
    )
    best = None
    started = time.monotonic()
    with ExitStack() as stack:
        groups, manifests = load_demonstrations(args, stack, key, idx, offsets)

        for step in range(1, args.updates + 1):
            model.train()
            head.train()
            projector.train()
            values = batch(groups, rng, transform, collator, stats, key, task.language, args.batch,
                           cfg if args.match_vision_preprocess else None)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native.run_forward_pass(batch=values, **fit_args)
                pred = captured.pop("action").float()
                target = values["actions"].float()
                motion = F.l1_loss(pred[..., :6], target[..., :6])
                gripper = F.binary_cross_entropy_with_logits(4 * (pred[..., 6] - .5), target[..., 6])
                loss = motion + .18 * gripper + .12 * F.l1_loss(pred[..., 6], target[..., 6])
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.)
            optimizer.step()
            if step == 1 or step % 60 == 0:
                print(json.dumps(dict(step=step, motion_l1=motion.item(), gripper_bce=gripper.item(),
                                      seconds=round(time.monotonic() - started, 1))), flush=True)
            if step % args.interval != 0 and step != args.updates:
                continue
            model.eval()
            head.eval()
            projector.eval()
            score, details = evaluate((cfg, model.base_model.model, head, projector, processor),
                                      idx, task, states, args.dev, args.dev_seeds, offsets)
            row = dict(step=step, score=score, details=details)
            print(json.dumps(row), flush=True)
            with (work / "development.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if best is None or score > best["score"]:
                best = row
                model.save_pretrained(work / "selected-adapter")
                torch.save({k: v.bfloat16().cpu() for k, v in head.state_dict().items()},
                           work / "action_head--checkpoint.pt")
                torch.save({k: v.bfloat16().cpu() for k, v in projector.state_dict().items()},
                           work / "proprio_projector--checkpoint.pt")
                torch.save(model.base_model.model.action_queries.weight.detach().cpu(), work / "action_queries.pt")
            n_dev = len(args.dev_seeds or args.dev) * len(offsets)
            if score[:2] == (n_dev, 2 * n_dev):
                break

    del model, backbone, optimizer, fit_args, head, projector
    torch.cuda.empty_cache()
    _, backbone, _, _, _ = public_policy(args.base, args.base_key)
    queries = torch.load(work / "action_queries.pt", weights_only=True)
    with torch.no_grad():
        backbone.action_queries.weight.copy_(queries)
    PeftModel.from_pretrained(backbone, work / "selected-adapter").merge_and_unload(safe_merge=True).save_pretrained(work)
    (work / "dataset_statistics.json").write_text(json.dumps({key: stats}, indent=2))
    (work / "training.json").write_text(json.dumps(dict(
        trained_from=str(args.base), task=args.task, action_format="physical_motion", proprio_format="libero_goal",
        horizon=args.horizon, random_seed=seed, development_seeds=args.dev_seeds,
        lr_scale=args.lr_scale, fixed_grasp_focus=args.fixed_grasp_focus,
        match_vision_preprocess=args.match_vision_preprocess,
        lora_rank=8, base_key=args.base_key, batch_size=args.batch,
        max_updates=args.updates, dev_interval=args.interval, development_offsets_cm=offsets,
        sampling="uniform_cell_then_episode" if args.nine_station else "uniform_layout_then_episode",
        demonstrations=manifests, selected=best,
    ), indent=2))
    print("EXPORTED", work, best["step"], best["score"], flush=True)


if __name__ == "__main__":
    main()
