"""Exp 14-B2: Frozen-Trunk Lightweight Viewpoint Adapters, Sample Efficiency Ablation, and 6-Arm Paired 20-Seed Holdout."""
import contextlib
import copy
import csv
import gc
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.nn import functional as F

ROOT_CROSS = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = Path("/workspace/outputs/exp14-viewpoint-20261209")
STAGED_BASE = EXP / "staged_base/goal"

sys.path.insert(0, "/workspace/MergeVLA")
sys.path.insert(0, "/workspace/LIBERO")
sys.path.insert(0, str(ROOT_CROSS))
sys.path.insert(0, str(EXP / "scripts"))

from experiments.robot.libero import run_libero_eval as ev
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets import RLDSBatchTransform
from qualify_experts import public_policy, predict
from stations import get_task
from exp14_a_viewpoint_boundary import MultiViewCameraWrapper
from exp14_b1_demos_and_fullft import (
    BATCH_SIZE,
    EVAL_INTERVAL,
    UPDATES,
    eval_on_dev,
    load_episodes,
    lr_cos,
    sample_batch,
    use_physical_motion_outputs,
)

# Active station state for single- or mixed-batch VisLoRA routing (None=base, str=single, list[str]=per-sample)
_ACTIVE_STATIONS = None


@contextlib.contextmanager
def vislora_context(stations):
    global _ACTIVE_STATIONS
    prev = _ACTIVE_STATIONS
    _ACTIVE_STATIONS = stations
    try:
        yield
    finally:
        _ACTIVE_STATIONS = prev


class MultiStationLoRALinear(nn.Module):
    """Frozen base linear with lightweight per-station rank-r LoRA slots for single- or mixed-batch execution."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.adapters = nn.ModuleDict()

    def ensure_station(self, station_id: str, trainable: bool = False):
        if station_id not in self.adapters:
            dev = self.base.weight.device
            dt = torch.float32 if trainable else self.base.weight.dtype
            a = nn.Parameter(torch.empty((self.r, self.base.in_features), device=dev, dtype=dt), requires_grad=trainable)
            b = nn.Parameter(torch.zeros((self.base.out_features, self.r), device=dev, dtype=dt), requires_grad=trainable)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            slot = nn.Module()
            slot.register_parameter("A", a)
            slot.register_parameter("B", b)
            self.adapters[station_id] = slot
        else:
            slot = self.adapters[station_id]
            slot.A.requires_grad_(trainable)
            slot.B.requires_grad_(trainable)
        return self.adapters[station_id]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.base.weight, self.base.bias)
        ctx = _ACTIVE_STATIONS
        if ctx is None:
            return out
        if isinstance(ctx, str):
            if ctx not in self.adapters:
                return out
            slot = self.adapters[ctx]
            # Handle dtype safely under bf16 autocast or fp32 training
            xd = x.to(slot.A.dtype)
            delta = (xd @ slot.A.t()) @ slot.B.t()
            return out + (delta * self.scale).to(out.dtype)
        # Mixed batch: ctx is list[str] with len == x.shape[0]
        if len(ctx) != x.shape[0]:
            raise ValueError(f"VisLoRA mixed batch len mismatch: {len(ctx)} vs x.shape[0]={x.shape[0]}")
        out_clone = out
        added = False
        for sid in set(ctx):
            if sid not in self.adapters:
                continue
            if not added:
                out_clone = out.clone()
                added = True
            idx = [i for i, s in enumerate(ctx) if s == sid]
            idx_t = torch.tensor(idx, device=x.device, dtype=torch.long)
            xs = x.index_select(0, idx_t)
            slot = self.adapters[sid]
            xd = xs.to(slot.A.dtype)
            delta = ((xd @ slot.A.t()) @ slot.B.t()) * self.scale
            out_clone.index_add_(0, idx_t, delta.to(out_clone.dtype))
        return out_clone


def wrap_vision_backbone_with_multilora(vision_backbone: nn.Module, r: int = 8, alpha: float = 16.0):
    """Replace all nn.Linear modules in vision_backbone with frozen MultiStationLoRALinear."""
    replaced = []
    for name, mod in list(vision_backbone.named_modules()):
        if isinstance(mod, nn.Linear):
            parts = name.split(".")
            parent = vision_backbone
            for p in parts[:-1]:
                parent = getattr(parent, p)
            wrapped = MultiStationLoRALinear(mod, r=r, alpha=alpha)
            setattr(parent, parts[-1], wrapped)
            replaced.append(name)
    return replaced


def export_vislora_state(vision_backbone: nn.Module, station_id: str) -> dict:
    sd = {}
    for name, mod in vision_backbone.named_modules():
        if isinstance(mod, MultiStationLoRALinear) and station_id in mod.adapters:
            slot = mod.adapters[station_id]
            sd[f"{name}.A"] = slot.A.detach().bfloat16().cpu()
            sd[f"{name}.B"] = slot.B.detach().bfloat16().cpu()
    return sd


def load_vislora_state(vision_backbone: nn.Module, station_id: str, state: dict, trainable: bool = False):
    for name, mod in vision_backbone.named_modules():
        if isinstance(mod, MultiStationLoRALinear):
            slot = mod.ensure_station(station_id, trainable=trainable)
            with torch.no_grad():
                slot.A.copy_(state[f"{name}.A"].to(device=slot.A.device, dtype=slot.A.dtype))
                slot.B.copy_(state[f"{name}.B"].to(device=slot.B.device, dtype=slot.B.dtype))


def head_tail_state(head: nn.Module) -> dict:
    return {
        k: v.detach().bfloat16().cpu()
        for k, v in head.state_dict().items()
        if (
            k.startswith("model.layer_norm2.")
            or k.startswith("model.fc2.")
            or (k.startswith("model.mlp_resnet_blocks.") and int(k.split(".")[2]) >= 20)
        )
    }


def load_lightweight_payload_into_policy(policy, payload: dict, station_id: str = "active", base_head_sd: dict = None):
    """Hot-swap a compact lightweight adapter payload onto a loaded base Goal trunk in <10 ms."""
    cfg, model, head, projector, processor = policy
    stats = payload["stats"]
    tk = payload["task_label"]
    model.norm_stats[tk] = stats
    cfg.unnorm_key = tk

    if payload.get("vis_lora"):
        load_vislora_state(model.vision_backbone, station_id, payload["vis_lora"], trainable=False)
    # Restore base head first if supplied so early blocks 0..19 match frozen Goal exactly
    if base_head_sd is not None:
        head.load_state_dict({k: v.to(head.model.fc1.weight.device, dtype=head.model.fc1.weight.dtype) for k, v in base_head_sd.items()}, strict=True)

    model.projector.load_state_dict(
        {k: v.to(model.projector.fc1.weight.device, dtype=model.projector.fc1.weight.dtype) for k, v in payload["projector"].items()},
        strict=True,
    )
    projector.load_state_dict(
        {k: v.to(projector.fc1.weight.device, dtype=projector.fc1.weight.dtype) for k, v in payload["proprio"].items()},
        strict=True,
    )
    cur_hd = head.state_dict()
    for k, v in payload["head_tail"].items():
        cur_hd[k] = v.to(cur_hd[k].device, dtype=cur_hd[k].dtype)
    head.load_state_dict(cur_hd, strict=True)


def train_one_lightweight(
    variant: str,
    tidx: int,
    view_cfg: dict,
    n_demos: int,
    updates: int = UPDATES,
    out_pt: Path = None,
    seed_offset: int = 0,
):
    """Train either 'proj_headtail' or 'vislora_proj_headtail' with trunk completely frozen."""
    t_lbl = f"T{tidx+1}"
    v_lbl = view_cfg["view_id"]
    if out_pt.exists():
        payload = torch.load(out_pt, map_location="cpu", weights_only=False)
        print(f"[LIGHT CACHE] {variant} {t_lbl}@{v_lbl} (n={n_demos}) exists: dev={payload['dev_successes']}/10", flush=True)
        return payload

    spec = importlib.util.spec_from_file_location("native_finetune", "/workspace/MergeVLA/vla-scripts/finetune.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)

    seed = 700 + tidx * 20 + seed_offset + (100 if "vislora" in variant else 0) + n_demos
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    task, _ = get_task(tidx)

    cfg, backbone, head, projector, processor = public_policy(STAGED_BASE, "libero_goal", horizon=8, center_crop=True)
    # Cast trainable tail / projector cleanly to float32 while keeping frozen LM + vision base in bf16
    backbone.requires_grad_(False)
    head.float().requires_grad_(False)
    head.model.layer_norm2.requires_grad_(True)
    head.model.fc2.requires_grad_(True)
    for bidx in range(20, 24):
        head.model.mlp_resnet_blocks[bidx].requires_grad_(True)
    backbone.projector.float().requires_grad_(True)
    projector.float().requires_grad_(True)

    # Apply physical motion scaling cleanly to fc2 after casting tail float
    stats = use_physical_motion_outputs(head, backbone.norm_stats[cfg.unnorm_key])
    backbone.norm_stats[t_lbl] = stats
    cfg.unnorm_key = t_lbl

    trainable_params = list(backbone.projector.parameters()) + list(projector.parameters())
    for p in head.parameters():
        if p.requires_grad:
            trainable_params.append(p)

    use_vislora = variant == "vislora_proj_headtail"
    if use_vislora:
        wrap_vision_backbone_with_multilora(backbone.vision_backbone, r=8, alpha=16.0)
        for mod in backbone.vision_backbone.modules():
            if isinstance(mod, MultiStationLoRALinear):
                slot = mod.ensure_station(t_lbl, trainable=True)
                trainable_params.extend([slot.A, slot.B])

    n_trainable = sum(p.numel() for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: lr_cos(s, updates))

    tokenizer = ActionTokenizer(processor.tokenizer)
    transform = RLDSBatchTransform(
        tokenizer, processor.tokenizer, processor.image_processor.apply_transform,
        PurePromptBuilder, use_wrist_image=True, use_minivlm=True,
    )
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    captured = {}

    def predict_fn(*inputs, **kwargs):
        captured["action"] = head.predict_action(*inputs, **kwargs)
        return captured["action"]

    fit_args = dict(
        vla=backbone,
        action_head=SimpleNamespace(module=SimpleNamespace(predict_action=predict_fn)),
        proprio_projector=projector,
        action_tokenizer=tokenizer,
        device_id=0,
        use_l1_regression=True,
        use_proprio=True,
        use_film=False,
        num_patches=head.num_task_tokens,
        cfg=SimpleNamespace(phase="Inference"),
    )

    eps = load_episodes(EXP / "demos" / f"train_{t_lbl}.h5", v_lbl, max_eps=n_demos)
    assert len(eps) == n_demos
    best_score = None
    best_step = 0
    best_payload = None
    t_s = time.time()

    ctx_name = t_lbl if use_vislora else None
    with vislora_context(ctx_name):
        for step in range(1, updates + 1):
            backbone.eval()  # keeps frozen BN/LayerNorm stable while projector + VisLoRA still get grads
            backbone.projector.train()
            head.train()
            projector.train()
            values = sample_batch(eps, rng, transform, collator, stats, t_lbl, task.language, BATCH_SIZE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native.run_forward_pass(batch=values, **fit_args)
                pred = captured.pop("action").float()
                target = values["actions"].float()
                motion = F.l1_loss(pred[..., :6], target[..., :6])
                gripper = F.binary_cross_entropy_with_logits(4 * (pred[..., 6] - 0.5), target[..., 6])
                loss = motion + 0.18 * gripper + 0.12 * F.l1_loss(pred[..., 6], target[..., 6])
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            sched.step()
            if step == 1 or step % 120 == 0:
                print(f"[{variant} {t_lbl}@{v_lbl} n={n_demos}] step {step:3d}/{updates} l1={motion.item():.4f} bce={gripper.item():.4f} ({time.time()-t_s:.1f}s)", flush=True)

            if step % EVAL_INTERVAL == 0 or step == updates:
                backbone.projector.eval()
                head.eval()
                projector.eval()
                sc, _ = eval_on_dev((cfg, backbone, head, projector, processor), tidx, view_cfg)
                print(f"[{variant}-DEV {t_lbl}@{v_lbl} n={n_demos}] step={step} dev={sc[0]}/10", flush=True)
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_step = step
                    best_payload = {
                        "variant": variant,
                        "task_label": t_lbl,
                        "view_id": v_lbl,
                        "n_demos": n_demos,
                        "best_step": best_step,
                        "dev_successes": sc[0],
                        "dev_episodes": 10,
                        "params_M": round(n_trainable / 1e6, 4),
                        "mib_bf16": round(n_trainable * 2 / (1024 ** 2), 3),
                        "vis_lora": export_vislora_state(backbone.vision_backbone, t_lbl) if use_vislora else {},
                        "projector": {k: v.detach().bfloat16().cpu() for k, v in backbone.projector.state_dict().items()},
                        "proprio": {k: v.detach().bfloat16().cpu() for k, v in projector.state_dict().items()},
                        "head_tail": head_tail_state(head),
                        "stats": stats,
                    }
                if sc[0] == 10:
                    break

    train_sec = time.time() - t_s
    best_payload["train_sec"] = round(train_sec, 1)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_payload, out_pt)
    best_payload["disk_mib"] = round(out_pt.stat().st_size / (1024 ** 2), 3)
    torch.save(best_payload, out_pt)
    print(f"[LIGHT SAVED] {out_pt.name}: dev={best_payload['dev_successes']}/10, params={best_payload['params_M']}M, disk={best_payload['disk_mib']} MiB, {train_sec:.1f}s", flush=True)

    del backbone, head, projector, optimizer, sched, fit_args
    gc.collect()
    torch.cuda.empty_cache()
    return best_payload


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def exact_mcnemar_p(a_vec, b_vec):
    """Exact two-sided binomial McNemar p-value over discordant paired episodes."""
    b = sum(1 for a, x in zip(a_vec, b_vec) if a == 1 and x == 0)
    c = sum(1 for a, x in zip(a_vec, b_vec) if a == 0 and x == 1)
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    p_one = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return round(min(1.0, 2.0 * p_one), 6)


def eval_holdout_arm(
    arm_name: str,
    policy_loader,
    selected_views,
    capture_prefix: str = None,
):
    """Evaluate one arm across paired holdout seeds init_id=0..19 on T1@V1..T4@V4."""
    cache_path = EXP / "results" / f"exp14_b2_arm_{arm_name}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        print(f"[HOLDOUT CACHE] {arm_name}: {sum(r['success'] for r in cached['rows'])}/80", flush=True)
        return cached["rows"], cached["sec"]
    rows = []
    t0 = time.time()
    for tidx in range(4):
        t_lbl = f"T{tidx+1}"
        v_cfg = selected_views[tidx]
        v_lbl = v_cfg["view_id"]
        task, states = get_task(tidx)
        pol = policy_loader(tidx, t_lbl, v_lbl)
        raw_env, _ = ev.get_libero_env(task, "mergevla", resolution=224)
        ce = MultiViewCameraWrapper(raw_env)
        ce.set_pose(v_cfg["yaw_deg"], v_cfg["pitch_deg"], v_cfg["dist_scale"], ext_only=False)

        ctx_station = t_lbl if arm_name == "light_vislora_proj_headtail" else None
        with vislora_context(ctx_station), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for iid in range(20):
                obs = ce.reset(seed=7)
                obs = ce.set_init_state(states[iid])
                sha = hashlib.sha256(np.asarray(ce.env.get_sim_state()).tobytes()).hexdigest()
                for _ in range(10):
                    obs, _, _, _ = ce.step(ev.get_libero_dummy_action("mergevla"))
                cam_delta = float(np.linalg.norm(ce.env.sim.model.cam_pos[ce.agent_id] - ce.nom_pos))
                assert cam_delta > 0.05
                frames_cap = []
                save_cap = capture_prefix is not None and iid == 0
                actions = deque()
                done = False
                for step in range(1, 301):
                    if save_cap:
                        frames_cap.append((step, ev.get_libero_image(obs).copy()))
                    if not actions:
                        actions.extend(predict(pol, obs, task.language))
                    act = actions.popleft()
                    obs, _, done, _ = ce.step(np.asarray(act).tolist())
                    if done:
                        break
                ok = bool(done and ce.env.check_success())
                if save_cap:
                    frames_cap.append((step, ev.get_libero_image(obs).copy()))
                    idxs = [0, len(frames_cap) // 2, len(frames_cap) - 1]
                    for tag, idx_f in zip(("start", "mid", "end"), idxs):
                        Image.fromarray(frames_cap[idx_f][1]).save(EXP / "frames" / f"holdout_{capture_prefix}_{t_lbl}_{tag}.png")
                rows.append({
                    "arm": arm_name, "task_label": t_lbl, "view_id": v_lbl,
                    "init_id": iid, "init_sha256": sha, "success": int(ok), "steps": step,
                })
        ce.close()
        task_ok = sum(r["success"] for r in rows if r["task_label"] == t_lbl)
        print(f"[HOLDOUT {arm_name:28s}] {t_lbl}@{v_lbl}: {task_ok}/20", flush=True)
    sec = round(time.time() - t0, 1)
    cache_path.write_text(json.dumps({"rows": rows, "sec": sec}))
    return rows, sec


def main():
    t0 = time.time()
    torch.cuda.set_device(0)
    with open(EXP / "results/exp14_a_selected_views.json") as f:
        selected_views = json.load(f)

    # 1. Train both frozen-trunk lightweight variants on T1@V1..T4@V4 (16 demos)
    light_summary = {"proj_headtail": {}, "vislora_proj_headtail": {}}
    for variant in ("proj_headtail", "vislora_proj_headtail"):
        for tidx in range(4):
            t_lbl = f"T{tidx+1}"
            v_cfg = selected_views[tidx]
            v_lbl = v_cfg["view_id"]
            out_pt = EXP / "models" / f"light_{variant}_{t_lbl}_{v_lbl}_n16.pt"
            pl = train_one_lightweight(variant, tidx, v_cfg, n_demos=16, out_pt=out_pt)
            light_summary[variant][t_lbl] = {
                "view_id": v_lbl, "dev_successes": pl["dev_successes"],
                "best_step": pl["best_step"], "params_M": pl["params_M"],
                "mib_bf16": pl["mib_bf16"], "disk_mib": pl["disk_mib"],
                "train_sec": pl["train_sec"],
            }

    dev_proj = sum(v["dev_successes"] for v in light_summary["proj_headtail"].values())
    dev_vis = sum(v["dev_successes"] for v in light_summary["vislora_proj_headtail"].values())
    best_light_variant = "vislora_proj_headtail" if dev_vis >= dev_proj else "proj_headtail"
    print(f"[LIGHT DEV TOTAL] proj_headtail={dev_proj}/40 vs vislora_proj_headtail={dev_vis}/40 -> best={best_light_variant}", flush=True)

    # 2. Same-Task Pure-Viewpoint Ablation: T1 across V1..V4 with 4, 8, 16 demos
    ablation_rows = []
    for v_cfg in selected_views:
        v_lbl = v_cfg["view_id"]
        for n_demos in (4, 8, 16):
            if v_lbl == selected_views[0]["view_id"] and n_demos == 16:
                out_pt = EXP / "models" / f"light_{best_light_variant}_T1_{v_lbl}_n16.pt"
            else:
                out_pt = EXP / "models" / f"ablation_{best_light_variant}_T1_{v_lbl}_n{n_demos}.pt"
            pl = train_one_lightweight(best_light_variant, 0, v_cfg, n_demos=n_demos, out_pt=out_pt, seed_offset=50)
            ablation_rows.append({
                "variant": best_light_variant,
                "task_label": "T1",
                "view_id": v_lbl,
                "n_demos": n_demos,
                "dev_successes": pl["dev_successes"],
                "dev_episodes": 10,
                "dev_rate": pl["dev_successes"] / 10.0,
                "train_sec": pl["train_sec"],
            })

    with open(EXP / "results/exp14_b2_sample_eff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    # 3. 6-Arm Paired 20-Seed Holdout (init_id=0..19)
    all_holdout_rows = []

    # Prepare base physical-motion reference state dicts once for selective sharing arms
    base_cfg, base_m, base_hd_raw, base_pr_raw, base_proc = public_policy(STAGED_BASE, "libero_goal", horizon=8, center_crop=True)
    use_physical_motion_outputs(base_hd_raw, base_m.norm_stats[base_cfg.unnorm_key])
    base_bb_sd = {k: v.detach().bfloat16().cpu() for k, v in base_m.state_dict().items()}
    base_hd_sd = {k: v.detach().bfloat16().cpu() for k, v in base_hd_raw.state_dict().items()}
    base_norm_stats = copy.deepcopy(base_m.norm_stats)
    del base_m, base_hd_raw, base_pr_raw
    gc.collect()
    torch.cuda.empty_cache()

    # Load Full-FT state dicts on CPU cleanly
    sp_paths = {f"T{i+1}": EXP / "models" / f"fullft_T{i+1}_{selected_views[i]['view_id']}" for i in range(4)}

    # Arm 1: Zero-Shot Nominal Goal
    zs_pol = public_policy(STAGED_BASE, "libero_goal", horizon=8, center_crop=True)
    rows_zs, sec_zs = eval_holdout_arm("zero_shot", lambda tidx, t_lbl, v_lbl: zs_pol, selected_views, capture_prefix="zero_shot")
    all_holdout_rows.extend(rows_zs)
    del zs_pol
    gc.collect(); torch.cuda.empty_cache()

    # Arm 2: Independent Full-FT
    cached_sp = [None]

    def load_sp(tidx, t_lbl, v_lbl):
        if cached_sp[0] is not None:
            cached_sp[0] = None
            gc.collect(); torch.cuda.empty_cache()
        cached_sp[0] = public_policy(sp_paths[t_lbl], expert_name=t_lbl, horizon=8, center_crop=True)
        return cached_sp[0]

    rows_fullft, sec_fullft = eval_holdout_arm("fullft_indep", load_sp, selected_views)
    all_holdout_rows.extend(rows_fullft)
    cached_sp[0] = None
    gc.collect(); torch.cuda.empty_cache()

    # Arm 3: Full-FT + Naive Exp-12 Selective (Shared Base VLM+Vision+Head0-19, Private Proprio+Head20-23+ln2+fc2)
    shared_pol = public_policy(STAGED_BASE, "libero_goal", horizon=8, center_crop=True)
    sh_cfg, sh_m, sh_hd, sh_pr, sh_proc = shared_pol
    sh_m.eval(); sh_hd.eval(); sh_pr.eval()

    def load_fullft_naive_sel(tidx, t_lbl, v_lbl):
        d = sp_paths[t_lbl]
        sh_m.norm_stats[t_lbl] = json.loads((d / "dataset_statistics.json").read_text())[t_lbl]
        sh_cfg.unnorm_key = t_lbl
        hd_sd = torch.load(d / "action_head--checkpoint.pt", map_location="cpu", weights_only=True)
        pr_sd = torch.load(d / "proprio_projector--checkpoint.pt", map_location="cpu", weights_only=True)
        sh_pr.load_state_dict({k: v.to(sh_pr.fc1.weight.device, dtype=sh_pr.fc1.weight.dtype) for k, v in pr_sd.items()}, strict=True)
        cur = {k: v.to(sh_hd.model.fc1.weight.device, dtype=sh_hd.model.fc1.weight.dtype) for k, v in base_hd_sd.items()}
        for k, v in hd_sd.items():
            if k.startswith("model.layer_norm2.") or k.startswith("model.fc2.") or (k.startswith("model.mlp_resnet_blocks.") and int(k.split(".")[2]) >= 20):
                cur[k] = v.to(cur[k].device, dtype=cur[k].dtype)
        sh_hd.load_state_dict(cur, strict=True)
        return shared_pol

    rows_naive, sec_naive = eval_holdout_arm("fullft_sel_vlm", load_fullft_naive_sel, selected_views)
    all_holdout_rows.extend(rows_naive)

    # Arm 4: Full-FT + Viewpoint-Selective (Shared Base LLM+AQ+Head0-19, Private Full-FT Vision+Proj+Proprio+Head20-23)
    def load_fullft_view_sel(tidx, t_lbl, v_lbl):
        d = sp_paths[t_lbl]
        _, sp_m, sp_hd, sp_pr, _ = public_policy(d, expert_name=t_lbl, horizon=8, center_crop=True)
        sh_m.norm_stats[t_lbl] = sp_m.norm_stats[t_lbl]
        sh_cfg.unnorm_key = t_lbl
        with torch.no_grad():
            sh_m.vision_backbone.load_state_dict(sp_m.vision_backbone.state_dict(), strict=True)
            sh_m.projector.load_state_dict(sp_m.projector.state_dict(), strict=True)
        sh_pr.load_state_dict(sp_pr.state_dict(), strict=True)
        cur = {k: v.to(sh_hd.model.fc1.weight.device, dtype=sh_hd.model.fc1.weight.dtype) for k, v in base_hd_sd.items()}
        sp_hd_sd = sp_hd.state_dict()
        for k, v in sp_hd_sd.items():
            if k.startswith("model.layer_norm2.") or k.startswith("model.fc2.") or (k.startswith("model.mlp_resnet_blocks.") and int(k.split(".")[2]) >= 20):
                cur[k] = v.to(cur[k].device, dtype=cur[k].dtype)
        sh_hd.load_state_dict(cur, strict=True)
        del sp_m, sp_hd, sp_pr
        gc.collect(); torch.cuda.empty_cache()
        return shared_pol

    rows_vsel, sec_vsel = eval_holdout_arm("fullft_view_sel", load_fullft_view_sel, selected_views)
    all_holdout_rows.extend(rows_vsel)

    # Restore shared vision_backbone & projector strictly to frozen Goal base before evaluating Frozen-Trunk adapters!
    sh_m.load_state_dict({k: v.to(sh_m.device, dtype=sh_m.dtype) for k, v in base_bb_sd.items()}, strict=True)

    # Arm 5: Frozen-Trunk Proj+HeadTail
    def load_light_proj(tidx, t_lbl, v_lbl):
        pl = torch.load(EXP / "models" / f"light_proj_headtail_{t_lbl}_{v_lbl}_n16.pt", map_location="cpu", weights_only=False)
        load_lightweight_payload_into_policy(shared_pol, pl, station_id=t_lbl, base_head_sd=base_hd_sd)
        return shared_pol

    rows_proj, sec_proj = eval_holdout_arm(
        "light_proj_headtail", load_light_proj, selected_views,
        capture_prefix="light_proj_headtail" if best_light_variant == "proj_headtail" else None,
    )
    all_holdout_rows.extend(rows_proj)

    # Arm 6: Frozen-Trunk VisLoRA-r8+Proj+HeadTail
    wrap_vision_backbone_with_multilora(sh_m.vision_backbone, r=8, alpha=16.0)

    def load_light_vislora(tidx, t_lbl, v_lbl):
        pl = torch.load(EXP / "models" / f"light_vislora_proj_headtail_{t_lbl}_{v_lbl}_n16.pt", map_location="cpu", weights_only=False)
        load_lightweight_payload_into_policy(shared_pol, pl, station_id=t_lbl, base_head_sd=base_hd_sd)
        return shared_pol

    rows_vislora, sec_vislora = eval_holdout_arm(
        "light_vislora_proj_headtail", load_light_vislora, selected_views,
        capture_prefix="light_vislora_proj_headtail" if best_light_variant == "vislora_proj_headtail" else None,
    )
    all_holdout_rows.extend(rows_vislora)

    del shared_pol
    gc.collect(); torch.cuda.empty_cache()

    # Verify exact initial_state_sha256 pairing across all 6 arms!
    by_arm = {}
    for r in all_holdout_rows:
        by_arm.setdefault(r["arm"], {})[(r["task_label"], r["init_id"])] = r
    ref_arm = "zero_shot"
    for arm, d in by_arm.items():
        assert len(d) == 80
        for key in by_arm[ref_arm]:
            assert d[key]["init_sha256"] == by_arm[ref_arm][key]["init_sha256"], f"SHA mismatch {arm} {key}"
    print("VERIFIED EXACT INITIAL_STATE SHA256 PAIRING ACROSS ALL 6 ARMS x 80 EPISODES!", flush=True)

    with open(EXP / "results/exp14_b2_holdout.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_holdout_rows[0].keys()))
        w.writeheader()
        w.writerows(all_holdout_rows)

    arms_order = [
        "zero_shot",
        "fullft_indep",
        "fullft_sel_vlm",
        "fullft_view_sel",
        "light_proj_headtail",
        "light_vislora_proj_headtail",
    ]
    arm_stats = {}
    for arm in arms_order:
        rs = [r for r in all_holdout_rows if r["arm"] == arm]
        k = sum(r["success"] for r in rs)
        ci_lo, ci_hi = wilson_ci(k, 80)
        per_task = {
            f"T{i+1}": sum(r["success"] for r in rs if r["task_label"] == f"T{i+1}")
            for i in range(4)
        }
        arm_stats[arm] = {
            "successes": k, "episodes": 80, "rate": round(k / 80.0, 4),
            "ci95": [ci_lo, ci_hi], "per_task_out_of_20": per_task,
            "mean_steps": round(float(np.mean([r["steps"] for r in rs])), 1),
        }

    keys_sorted = sorted(by_arm[ref_arm].keys())
    vec = {arm: [by_arm[arm][k]["success"] for k in keys_sorted] for arm in arms_order}
    mcnemar = {
        "fullft_indep_vs_zero_shot": exact_mcnemar_p(vec["fullft_indep"], vec["zero_shot"]),
        "fullft_view_sel_vs_fullft_indep": exact_mcnemar_p(vec["fullft_view_sel"], vec["fullft_indep"]),
        "fullft_view_sel_vs_fullft_sel_vlm": exact_mcnemar_p(vec["fullft_view_sel"], vec["fullft_sel_vlm"]),
        "vislora_vs_zero_shot": exact_mcnemar_p(vec["light_vislora_proj_headtail"], vec["zero_shot"]),
        "vislora_vs_fullft_indep": exact_mcnemar_p(vec["light_vislora_proj_headtail"], vec["fullft_indep"]),
        "vislora_vs_proj_headtail": exact_mcnemar_p(vec["light_vislora_proj_headtail"], vec["light_proj_headtail"]),
        "proj_headtail_vs_fullft_sel_vlm": exact_mcnemar_p(vec["light_proj_headtail"], vec["fullft_sel_vlm"]),
    }

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "best_light_variant": best_light_variant,
        "light_train_summary": light_summary,
        "holdout_summary": arm_stats,
        "mcnemar_p": mcnemar,
    }
    with open(EXP / "results/exp14_b2_holdout_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE EXP14_B2:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
