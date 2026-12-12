"""Adapt one home expert and select a checkpoint on paired development rollouts."""

import argparse
import importlib.util
import json
import random
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace


COLLECTION_SEEDS = (range(50_000, 60_000), range(65_000, 65_400), range(66_000, 66_400))
DEVELOPMENT_SEEDS = {1: range(65_400, 65_420), 4: range(65_440, 65_460)}


def is_collection_seed(seed):
    return any(seed in allowed for allowed in COLLECTION_SEEDS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=tuple(DEVELOPMENT_SEEDS))
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=Path("weights/goal"))
    parser.add_argument("--base-key", default="libero_goal")
    parser.add_argument("--data", type=Path, default=Path("training-data"))
    parser.add_argument("--updates", type=int, default=480)
    parser.add_argument("--interval", type=int, choices=(120,), default=120)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--horizon", type=int, choices=(8,), default=8)
    parser.add_argument("--dev-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--fixed-grasp-focus", action="store_true")
    parser.add_argument("--match-vision-preprocess", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.updates <= 480 or args.updates % args.interval:
        parser.error("--updates must be a multiple of --interval between 120 and 480")
    if args.batch <= 0 or args.lr_scale <= 0:
        parser.error("--batch and --lr-scale must be positive")
    expected = DEVELOPMENT_SEEDS[args.task]
    if sorted(args.dev_seeds) != list(expected):
        parser.error(f"T{args.task} requires development seeds {expected.start} through {expected.stop - 1}")
    return args


def development_row(step, details):
    counts = {layout: sum(row["success"] for row in group) for layout, group in details.items()}
    speed = -sum(row["steps"] for group in details.values() for row in group)
    return dict(step=step, score=(min(counts.values()), sum(counts.values()), speed),
                layout_counts=counts, details=details)


def evaluate(policy, task_idx, task, seeds, step, *, autocast):
    import torch

    from qualify_experts import run
    from stations import LAYOUTS, Station, Y_CM

    rows = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        for layout in LAYOUTS:
            env = Station(task, layout, Y_CM[task_idx], 224)
            try:
                rows[layout] = []
                for seed in seeds:
                    ok, steps, _ = run(env, task_idx, task, None, seed, policy, "goal", False)
                    rows[layout].append(dict(trial=seed, seed=seed, success=int(ok), steps=steps))
            finally:
                env.close()
    return development_row(step, rows)


def read_demonstrations(args, stack):
    import h5py
    import numpy as np

    from stations import LAYOUTS, TASKS

    key = f"T{args.task}"
    groups, manifests, seeds = [], {}, {}
    for layout in LAYOUTS:
        paths = sorted((args.data / layout / key).glob("*.h5"))
        if len(paths) < 12:
            raise ValueError(f"{layout}/{key} has only {len(paths)} complete demonstrations")
        group = []
        seeds[layout] = []
        for path in paths:
            episode = stack.enter_context(h5py.File(path, "r"))
            attrs = episode.attrs
            if (attrs["state_format"] != "libero_goal" or attrs["success"] != 1
                    or attrs["task"] != TASKS[args.task - 1] or attrs["layout"] != layout
                    or attrs["station"] != args.task):
                raise ValueError(f"{path}: incorrect task, layout, station, success, or proprio format")
            seed = int(attrs["seed"])
            if not is_collection_seed(seed):
                raise ValueError(f"{path}: seed {seed} is outside the collection ranges")
            seeds[layout].append(seed)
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
        manifests[layout] = [path.name for path in paths]
    return groups, manifests, seeds


def record_development(work, row):
    line = json.dumps(row)
    with (work / "development.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import numpy as np
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn import functional as F

    from adapt_specialist import batch, use_physical_motion_outputs
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSBatchTransform
    from qualify_experts import public_policy
    from stations import get_task

    idx = args.task - 1
    key = f"T{args.task}"
    base = args.base.absolute()
    work = (args.out / key).absolute()
    task, _ = get_task(idx)
    seed = 49 + args.task
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    with ExitStack() as stack:
        groups, manifests, demonstration_seeds = read_demonstrations(args, stack)
        work.mkdir(parents=True, exist_ok=False)
        cfg, backbone, head, projector, processor = public_policy(base, args.base_key, args.horizon)
        baseline = evaluate((cfg, backbone, head, projector, processor),
                            idx, task, args.dev_seeds, 0, autocast=False)
        record_development(work, baseline)
        best = baseline

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        head, projector = head.float(), projector.float()
        stats = use_physical_motion_outputs(head, backbone.norm_stats[cfg.unnorm_key])
        backbone.norm_stats[key] = stats
        cfg.unnorm_key = key
        model = get_peft_model(backbone, LoraConfig(
            r=8, lora_alpha=16, target_modules="all-linear", init_lora_weights="gaussian",
        ))
        model.base_model.model.action_queries.weight.requires_grad_(True)
        optimizer = torch.optim.AdamW([
            dict(params=[p for p in model.parameters() if p.requires_grad], lr=1e-5 * args.lr_scale),
            dict(params=list(head.parameters()) + list(projector.parameters()), lr=3e-5 * args.lr_scale),
        ])
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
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
        started = time.monotonic()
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
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
            if step == 1 or step % 60 == 0:
                print(json.dumps(dict(step=step, motion_l1=motion.item(), gripper_bce=gripper.item(),
                                      seconds=round(time.monotonic() - started, 1))), flush=True)
            if step % args.interval:
                continue
            model.eval()
            head.eval()
            projector.eval()
            row = evaluate((cfg, model.base_model.model, head, projector, processor),
                           idx, task, args.dev_seeds, step, autocast=True)
            record_development(work, row)
            if row["score"] > best["score"]:
                best = row
                model.save_pretrained(work / "selected-adapter")
                torch.save({k: v.bfloat16().cpu() for k, v in head.state_dict().items()},
                           work / "action_head--checkpoint.pt")
                torch.save({k: v.bfloat16().cpu() for k, v in projector.state_dict().items()},
                           work / "proprio_projector--checkpoint.pt")
                torch.save(model.base_model.model.action_queries.weight.detach().cpu(), work / "action_queries.pt")

    selected_checkpoint, selected_checkpoint_key = base, args.base_key
    action_format = "native"
    if best["step"]:
        from experiments.robot.openvla_utils import update_auto_map

        del model, backbone, optimizer, fit_args, head, projector, parameters
        torch.cuda.empty_cache()
        _, backbone, _, _, _ = public_policy(base, args.base_key, args.horizon)
        queries = torch.load(work / "action_queries.pt", weights_only=True)
        with torch.no_grad():
            backbone.action_queries.weight.copy_(queries)
        processor.save_pretrained(work)
        PeftModel.from_pretrained(backbone, work / "selected-adapter").merge_and_unload(safe_merge=True).save_pretrained(work)
        update_auto_map(str(work))
        (work / "dataset_statistics.json").write_text(json.dumps({key: stats}, indent=2), encoding="utf-8")
        selected_checkpoint, selected_checkpoint_key = work, key
        action_format = "physical_motion"

    metadata = dict(
        trained_from=str(base), base_key=args.base_key, task=args.task, action_format=action_format,
        proprio_format="libero_goal", horizon=args.horizon, updates=args.updates, evaluation_interval=args.interval,
        random_seed=seed, development_seeds=args.dev_seeds, development_layout_counts=best["layout_counts"],
        lr_scale=args.lr_scale, fixed_grasp_focus=args.fixed_grasp_focus,
        match_vision_preprocess=args.match_vision_preprocess,
        demonstrations=manifests, demonstration_seeds=demonstration_seeds,
        demonstration_layout_counts={layout: len(seeds) for layout, seeds in demonstration_seeds.items()},
        baseline=baseline, selected=best, selected_checkpoint=str(selected_checkpoint),
        selected_checkpoint_key=selected_checkpoint_key,
    )
    temporary = work / "training.json.partial"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(work / "training.json")
    print("SELECTED", selected_checkpoint, best["step"], best["score"], flush=True)


if __name__ == "__main__":
    main()
