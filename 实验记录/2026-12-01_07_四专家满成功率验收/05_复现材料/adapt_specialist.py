"""Adapt a public Goal policy to one home-station task, then export native weights."""
import argparse
import copy
import importlib.util
import json
import random
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F

from experiments.robot.openvla_utils import normalize_proprio
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import NUM_ACTIONS_CHUNK
from prismatic.vla.datasets import RLDSBatchTransform
from qualify_experts import public_policy, run
from stations import LAYOUTS, TASKS, Station, Y_CM, get_task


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


def batch(groups, rng, transform, collator, stats, key, language, size):
    rows = []
    for _ in range(size):
        group = groups[int(rng.integers(len(groups)))]
        ep, near_switch = group[int(rng.integers(len(group)))]
        if len(near_switch) and rng.random() < .35:
            frame = int(rng.choice(near_switch))
        else:
            frame = int(rng.integers(len(ep["action"])))
        action = ep["action"][frame:frame + NUM_ACTIONS_CHUNK].astype(np.float32)
        missing = NUM_ACTIONS_CHUNK - len(action)
        if missing:
            action = np.pad(action, ((0, missing), (0, 0)), mode="edge")
        action[:, 6] = (1 - action[:, 6]) / 2
        state = normalize_proprio(ep["proprio"][frame], stats["proprio"]).astype(np.float32)
        rows.append(transform(dict(
            dataset_name=key, action=action,
            observation=dict(image_primary=[ep["front"][frame]], image_wrist=[ep["wrist"][frame]], proprio=state),
            task={"language_instruction": language.encode()},
        )))
    return {name: value.cuda() if isinstance(value, torch.Tensor) else value
            for name, value in collator(rows).items()}


def evaluate(policy, task_idx, task, states, dev):
    rows = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for layout in LAYOUTS:
            env = Station(task, layout, Y_CM[task_idx], 224)
            try:
                rows[layout] = []
                for index in dev:
                    ok, steps, _ = run(env, task_idx, task, states[index], 7, policy, "goal", False)
                    rows[layout].append(dict(index=index, success=int(ok), steps=steps))
            finally:
                env.close()
    counts = [sum(r["success"] for r in group) for group in rows.values()]
    speed = -sum(r["steps"] for group in rows.values() for r in group)
    return (min(counts), sum(counts), speed), rows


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
    args = p.parse_args()
    assert args.updates > 0 and args.interval > 0 and args.batch > 0
    assert len(set(args.dev)) == len(args.dev) and set(args.dev) <= {0, 1, 10, 11}
    idx = args.task - 1
    key = f"T{args.task}"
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
        dict(params=[p for p in model.parameters() if p.requires_grad], lr=1e-5),
        dict(params=list(head.parameters()) + list(projector.parameters()), lr=3e-5),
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
        groups = []
        manifests = {}
        for layout in LAYOUTS:
            paths = sorted((args.data / layout / key).glob("*.h5"))
            if len(paths) < 12:
                raise ValueError(f"{layout}/{key} has only {len(paths)} complete demonstrations")
            group = []
            for path in paths:
                episode = stack.enter_context(h5py.File(path, "r"))
                assert episode.attrs["state_format"] == "libero_goal" and episode.attrs["success"] == 1
                assert episode.attrs["task"] == TASKS[idx] and episode.attrs["layout"] == layout
                assert episode.attrs["station"] == args.task
                assert 50000 <= int(episode.attrs["seed"]) < 60000
                grip = episode["action"][:, 6] > 0
                switches = np.flatnonzero(grip[1:] != grip[:-1]) + 1
                frames = np.flatnonzero(np.isin(np.arange(len(grip)), (switches[:, None] + np.arange(-8, 9)).ravel()))
                group.append((episode, frames))
            groups.append(group)
            manifests[layout] = [path.name for path in paths]

        for step in range(1, args.updates + 1):
            model.train()
            head.train()
            projector.train()
            values = batch(groups, rng, transform, collator, stats, key, task.language, args.batch)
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
                                      idx, task, states, args.dev)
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
            if score[:2] == (len(args.dev), 2 * len(args.dev)):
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
        horizon=args.horizon, random_seed=seed, demonstrations=manifests, selected=best,
    ), indent=2))
    print("EXPORTED", work, best["step"], best["score"], flush=True)


if __name__ == "__main__":
    main()
