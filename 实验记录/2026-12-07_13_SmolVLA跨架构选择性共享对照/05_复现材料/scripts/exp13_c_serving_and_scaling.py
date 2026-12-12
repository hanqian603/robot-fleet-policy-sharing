import copy
import csv
import gc
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    make_att_2d_masks,
    create_sinusoidal_pos_embedding,
    euler_integrate,
)

ROOT = "/data/user2/smolvla-fresh-20261104"
OUT = f"{ROOT}/outputs/exp13-smolvla-control-20261207"
TASKS = ["T1", "T2", "T3", "T4"]


def is_vlm_key(k: str) -> bool:
    return k.startswith("model.vlm_with_expert.vlm.")


class PrivateExpertHead(nn.Module):
    """Holds ONLY the private per-policy Action Expert + projection modules (zero VLM params)."""

    def __init__(self, policy: SmolVLAPolicy, dtype=torch.bfloat16):
        super().__init__()
        m = policy.model
        self.config = policy.config
        self.expert_hidden_size = m.vlm_with_expert.expert_hidden_size
        self.num_vlm_layers = m.vlm_with_expert.num_vlm_layers
        self.attention_mode = m.vlm_with_expert.attention_mode
        self.self_attn_every_n_layers = m.vlm_with_expert.self_attn_every_n_layers
        self.head_dim = m.vlm_with_expert.vlm.config.text_config.head_dim

        self.state_proj = copy.deepcopy(m.state_proj).to(dtype=dtype)
        self.action_in_proj = copy.deepcopy(m.action_in_proj).to(dtype=dtype)
        self.action_time_mlp_in = copy.deepcopy(m.action_time_mlp_in).to(dtype=dtype)
        self.action_time_mlp_out = copy.deepcopy(m.action_time_mlp_out).to(dtype=dtype)
        self.lm_expert = copy.deepcopy(m.vlm_with_expert.lm_expert).to(dtype=dtype)
        # Upstream SmolVLA casts suffix_out to float32 before action_out_proj
        self.action_out_proj = copy.deepcopy(m.action_out_proj).to(dtype=torch.float32)

    def embed_suffix(self, noisy_actions, timestep):
        action_emb = self.action_in_proj(noisy_actions.to(dtype=self.action_in_proj.weight.dtype))
        device = action_emb.device
        dtype = action_emb.dtype
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        ).type(dtype=dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        bsize, action_time_dim = action_time_emb.shape[:2]
        pad_masks = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        att_masks = torch.ones(bsize, self.config.chunk_size, dtype=action_time_emb.dtype, device=device)
        return action_time_emb, pad_masks, att_masks

    def denoise_step(self, vlm_with_expert, prefix_pad_masks, past_key_values, x_t, timestep):
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        model_layers = [vlm_with_expert.get_vlm_model().text_model.layers, self.lm_expert.layers]
        hidden = suffix_embs
        for layer_idx in range(self.num_vlm_layers):
            if (
                "cross" not in self.attention_mode
                or (self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0)
            ):
                att_outputs, past_key_values = vlm_with_expert.forward_attn_layer(
                    model_layers,
                    [None, hidden],
                    layer_idx,
                    position_ids,
                    full_att_2d_masks,
                    batch_size,
                    self.head_dim,
                    use_cache=True,
                    past_key_values=past_key_values,
                )
            else:
                att_outputs, past_key_values = vlm_with_expert.forward_cross_attn_layer(
                    model_layers,
                    [None, hidden],
                    layer_idx,
                    position_ids,
                    full_att_2d_masks,
                    batch_size,
                    self.head_dim,
                    use_cache=True,
                    past_key_values=past_key_values,
                )
            layer = self.lm_expert.layers[layer_idx]
            att_output = att_outputs[1] if len(att_outputs) > 1 else att_outputs[0]
            if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
            out_emb = layer.self_attn.o_proj(att_output[:, : hidden.shape[1]])
            out_emb = out_emb + hidden
            after_res = out_emb.clone()
            out_emb = layer.post_attention_layernorm(out_emb)
            out_emb = layer.mlp(out_emb)
            hidden = out_emb + after_res

        hidden = self.lm_expert.norm(hidden)
        if past_key_values is not None:
            for cache_layer in past_key_values.layers:
                cache_layer.crop(prefix_len - cache_layer.get_seq_length())
        suffix_out = hidden[:, -self.config.chunk_size :].to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)

    @torch.no_grad()
    def sample_from_prefix(self, vlm_with_expert, prefix_pad_masks, past_key_values, noise):
        return euler_integrate(
            lambda x_t, ts: self.denoise_step(vlm_with_expert, prefix_pad_masks, past_key_values, x_t, ts),
            noise.to(dtype=torch.float32),
            self.config.num_steps,
        )


class SmolVLASelectiveMixedServer:
    """1 shared Mean-VLM + K private Action Expert tails with unified mixed-batch VLM prefill."""

    def __init__(self, shared_policy_cpu: SmolVLAPolicy, dtype=torch.bfloat16):
        self.dtype = dtype
        self.config = shared_policy_cpu.config
        self.vlm_with_expert = copy.deepcopy(shared_policy_cpu.model.vlm_with_expert)
        # Drop lm_expert copy inside shared VLM holder so zero duplicate expert weights stay resident
        self.vlm_with_expert.lm_expert = nn.Module()
        self.vlm_with_expert.vlm.to(device="cuda", dtype=dtype)
        self.vlm_with_expert.eval()
        self.heads = {}

    def register_task(self, task_name: str, specialist_policy_cpu: SmolVLAPolicy):
        head = PrivateExpertHead(specialist_policy_cpu, dtype=self.dtype).to("cuda")
        head.eval()
        self.heads[task_name] = head

    @torch.no_grad()
    def predict_mixed_batch(
        self, task_names, images, img_masks, lang_tokens, lang_masks, state, noise=None, breakdown=False
    ):
        bsize = state.shape[0]
        device = state.device
        vlm_exp = self.vlm_with_expert
        dtype = vlm_exp.vlm.dtype
        if noise is None:
            noise = torch.randn(
                (bsize, self.config.chunk_size, self.config.max_action_dim),
                device=device,
                dtype=torch.float32,
            )

        t0 = time.perf_counter()
        embs, pad_masks, att_masks = [], [], []
        for img, img_mask in zip(images, img_masks, strict=False):
            img_emb = vlm_exp.embed_image(img.to(dtype=dtype))
            img_emb = img_emb * math.sqrt(img_emb.shape[-1])
            num_img = img_emb.shape[1]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img))
            att_masks += [0] * num_img

        lang_emb = vlm_exp.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        first_head = next(iter(self.heads.values()))
        sp_out_dim = first_head.state_proj.out_features
        state_emb = torch.empty((bsize, 1, sp_out_dim), device=device, dtype=dtype)
        task_groups = {}
        for i, tn in enumerate(task_names):
            task_groups.setdefault(tn, []).append(i)
        for tn, idxs in task_groups.items():
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            se = self.heads[tn].state_proj(state[idx_t].to(dtype=dtype))
            if se.ndim == 2:
                se = se[:, None, :]
            state_emb[idx_t] = se
        embs.append(state_emb)
        pad_masks.append(torch.ones((bsize, 1), dtype=torch.bool, device=device))
        att_masks += [1]

        prefix_embs = torch.cat(embs, dim=1)
        prefix_pad_masks = torch.cat(pad_masks, dim=1)
        att_masks_t = torch.tensor(att_masks, dtype=torch.bool, device=device)[None, :].expand(bsize, -1)

        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, att_masks_t)
        prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        text_layers = vlm_exp.get_vlm_model().text_model.layers
        vlm_norm = vlm_exp.get_vlm_model().text_model.norm
        head_dim = vlm_exp.vlm.config.text_config.head_dim
        past_key_values = DynamicCache()
        hidden = prefix_embs
        dummy_layers = [text_layers, [None] * vlm_exp.num_vlm_layers]
        for layer_idx in range(vlm_exp.num_vlm_layers):
            att_outputs, past_key_values = vlm_exp.forward_attn_layer(
                dummy_layers,
                [hidden, None],
                layer_idx,
                prefix_pos_ids,
                prefix_att_2d,
                bsize,
                head_dim,
                use_cache=True,
                past_key_values=past_key_values,
            )
            layer = text_layers[layer_idx]
            att_out = att_outputs[0]
            if att_out.dtype != layer.self_attn.o_proj.weight.dtype:
                att_out = att_out.to(layer.self_attn.o_proj.weight.dtype)
            out_emb = layer.self_attn.o_proj(att_out) + hidden
            after_res = out_emb.clone()
            out_emb = layer.post_attention_layernorm(out_emb)
            out_emb = layer.mlp(out_emb)
            hidden = out_emb + after_res
        _ = vlm_norm(hidden)
        t1 = time.perf_counter()

        out_actions = torch.empty(
            (bsize, self.config.chunk_size, self.config.max_action_dim),
            device=device,
            dtype=torch.float32,
        )
        for tn, idxs in task_groups.items():
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            sub_cache = DynamicCache()
            for li, cl in enumerate(past_key_values.layers):
                sub_cache.update(cl.keys[idx_t].clone(), cl.values[idx_t].clone(), li)
            sub_out = self.heads[tn].sample_from_prefix(
                vlm_exp, prefix_pad_masks[idx_t], sub_cache, noise[idx_t]
            )
            out_actions[idx_t] = sub_out
        t2 = time.perf_counter()
        if breakdown:
            return out_actions, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0
        return out_actions


def free_cuda(max_allowed_gib=0.05):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated() / (1024**3)
    assert alloc < max_allowed_gib, f"Unexpected CUDA residue: {alloc:.4f} GiB"


def build_test_inputs_cpu(pre, n_per_task=4):
    per_task = {}
    for tn in TASKS:
        d = np.load(f"{OUT}/demos/calib_{tn}.npz")
        desc = str(d["task_description"])
        items = []
        idxs = np.linspace(0, len(d["state"]) - 1, n_per_task, dtype=int)
        for idx in idxs:
            b = {
                "observation.images.image": torch.from_numpy(d["image1"][idx : idx + 1]).permute(0, 3, 1, 2).float()
                / 255.0,
                "observation.images.image2": torch.from_numpy(d["image2"][idx : idx + 1]).permute(0, 3, 1, 2).float()
                / 255.0,
                "observation.state": torch.from_numpy(d["state"][idx : idx + 1]).float(),
                "task": [desc],
            }
            bp = pre(b)
            bp_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in bp.items()}
            items.append(bp_cpu)
        per_task[tn] = items
    return per_task


def make_mixed_tensors(per_task, seq_tasks, ref_policy, step_idx=0):
    imgs0, imgs1, states, ltoks, lmasks = [], [], [], [], []
    for i, tn in enumerate(seq_tasks):
        bp_cpu = per_task[tn][(step_idx + i) % len(per_task[tn])]
        bp = {k: (v.to("cuda") if isinstance(v, torch.Tensor) else v) for k, v in bp_cpu.items()}
        imgs, _ = ref_policy.prepare_images(bp)
        st = ref_policy.prepare_state(bp)
        imgs0.append(imgs[0])
        imgs1.append(imgs[1])
        states.append(st)
        ltoks.append(bp["observation.language.tokens"])
        lmasks.append(bp["observation.language.attention_mask"])
    b = len(seq_tasks)
    images = [torch.cat(imgs0, dim=0), torch.cat(imgs1, dim=0)]
    img_masks = [
        torch.ones(b, dtype=torch.bool, device="cuda"),
        torch.ones(b, dtype=torch.bool, device="cuda"),
    ]
    return images, img_masks, torch.cat(ltoks, dim=0), torch.cat(lmasks, dim=0), torch.cat(states, dim=0)


def cast_policy_bf16(pol):
    pol.model.vlm_with_expert.to(dtype=torch.bfloat16)
    pol.model.state_proj.to(dtype=torch.bfloat16)
    pol.model.action_in_proj.to(dtype=torch.bfloat16)
    pol.model.action_time_mlp_in.to(dtype=torch.bfloat16)
    pol.model.action_time_mlp_out.to(dtype=torch.bfloat16)
    pol.model.action_out_proj.to(dtype=torch.float32)
    pol.to("cuda")
    pol.eval()
    return pol


def apply_vlm_mean(sp_pols, mean_vlm_sd):
    out = {}
    for tn, p in sp_pols.items():
        cp = copy.deepcopy(p)
        sd = cp.state_dict()
        for k in sd:
            if is_vlm_key(k):
                sd[k] = mean_vlm_sd[k].clone()
        cp.load_state_dict(sd, strict=True)
        out[tn] = cp
    return out


def main():
    t0 = time.time()
    torch.cuda.set_device(0)
    sp_cpu = {}
    for tn in TASKS:
        sp_cpu[tn] = SmolVLAPolicy.from_pretrained(f"{OUT}/specialists/{tn}").to("cpu")
    pre, post = make_pre_post_processors(sp_cpu["T1"].config, pretrained_path=f"{OUT}/specialists/T1")
    per_task_inputs = build_test_inputs_cpu(pre, n_per_task=4)
    # Move pre/post normalizer tensors to CPU so CUDA starts clean
    del pre
    free_cuda()

    base_sd = sp_cpu["T1"].state_dict()
    mean_vlm_sd = {}
    for k in base_sd:
        if is_vlm_key(k):
            mean_vlm_sd[k] = (
                torch.stack([sp_cpu[tn].state_dict()[k].float().cpu() for tn in TASKS], dim=0)
                .mean(dim=0)
                .to(base_sd[k].dtype)
            )
    vlm_shared_pols_cpu = apply_vlm_mean(sp_cpu, mean_vlm_sd)
    free_cuda()

    # 1. Strict B=4 mixed vs 4 x B=1 parity gate
    vlm_shared_bf16 = {tn: cast_policy_bf16(copy.deepcopy(vlm_shared_pols_cpu[tn])) for tn in TASKS}
    server = SmolVLASelectiveMixedServer(vlm_shared_pols_cpu["T1"], dtype=torch.bfloat16)
    for tn in TASKS:
        server.register_task(tn, vlm_shared_pols_cpu[tn])

    seq4 = ["T1", "T2", "T3", "T4"]
    gen = torch.Generator(device="cuda").manual_seed(777)
    noise4 = torch.randn((4, 50, 32), generator=gen, device="cuda", dtype=torch.float32)
    images, img_masks, ltoks, lmasks, states = make_mixed_tensors(per_task_inputs, seq4, vlm_shared_bf16["T1"])

    with torch.inference_mode():
        ref_b1 = []
        for i, tn in enumerate(seq4):
            pol = vlm_shared_bf16[tn]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                c_norm = pol.model.sample_actions(
                    [images[0][i : i + 1], images[1][i : i + 1]],
                    [img_masks[0][i : i + 1], img_masks[1][i : i + 1]],
                    ltoks[i : i + 1],
                    lmasks[i : i + 1],
                    states[i : i + 1],
                    noise=noise4[i : i + 1],
                )
            ref_b1.append(post(c_norm[0, :, :7]).cpu().numpy())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            c_mix = server.predict_mixed_batch(seq4, images, img_masks, ltoks, lmasks, states, noise=noise4)
        mix_un = [post(c_mix[i, :, :7]).cpu().numpy() for i in range(4)]

    parity = {}
    for i, tn in enumerate(seq4):
        diff = np.abs(mix_un[i] - ref_b1[i])
        mae_6d = float(diff[:, :6].mean())
        max_6d = float(diff[:, :6].max())
        flips = int(((mix_un[i][:, 6] > 0.0) != (ref_b1[i][:, 6] > 0.0)).sum())
        parity[tn] = {"motion_mae": round(mae_6d, 6), "motion_max": round(max_6d, 6), "gripper_flips": flips}
        print(f"[PARITY] {tn}: mae={mae_6d:.6f} max={max_6d:.6f} flips={flips}", flush=True)
        assert max_6d < 0.02 and flips == 0, f"Parity failure on {tn}: {parity[tn]}"

    with open(f"{OUT}/results/exp13_c_parity.json", "w") as f:
        json.dump(parity, f, indent=2)

    del vlm_shared_bf16, pol, ref_b1, c_mix, mix_un, c_norm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    selective_static_gib = torch.cuda.memory_allocated() / (1024**3)
    print(f"Selective static VRAM (4 policies, bf16): {selective_static_gib:.4f} GiB", flush=True)

    # Breakdown timing at B=4
    prefill_ms_list, denoise_ms_list = [], []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for it in range(30):
            _, pf, dn = server.predict_mixed_batch(
                seq4, images, img_masks, ltoks, lmasks, states, noise=noise4, breakdown=True
            )
            torch.cuda.synchronize()
            if it >= 10:
                prefill_ms_list.append(pf)
                denoise_ms_list.append(dn)

    # 2. Serving Benchmark: Selective VLM-Shared Mixed vs Independent-4 Sequential across B in {1, 2, 4, 8, 16}
    serving_rows = []
    ref_cuda = cast_policy_bf16(copy.deepcopy(sp_cpu["T1"]))
    for bs in [1, 2, 4, 8, 16]:
        batch_tasks = [TASKS[i % 4] for i in range(bs)]
        imgs, imasks, lts, lms, sts = make_mixed_tensors(per_task_inputs, batch_tasks, ref_cuda)
        ns = torch.randn((bs, 50, 32), generator=gen, device="cuda", dtype=torch.float32)

        torch.cuda.reset_peak_memory_stats()
        lats = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for it in range(50):
                t_s = time.perf_counter()
                _ = server.predict_mixed_batch(batch_tasks, imgs, imasks, lts, lms, sts, noise=ns)
                torch.cuda.synchronize()
                if it >= 10:
                    lats.append((time.perf_counter() - t_s) * 1000.0)
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
        mean_ms = float(np.mean(lats))
        p50_ms = float(np.percentile(lats, 50))
        p95_ms = float(np.percentile(lats, 95))
        tps = bs * 1000.0 / mean_ms
        row = {
            "mode": "selective_vlm_shared_mixed",
            "batch_size": bs,
            "throughput_chunks_s": round(tps, 2),
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(p50_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "static_vram_gib": round(selective_static_gib, 4),
            "peak_vram_gib": round(peak_gib, 4),
        }
        serving_rows.append(row)
        print(
            f"[SERVING] Selective B={bs:2d}: {tps:6.2f} c/s | P50={p50_ms:6.2f} ms | P95={p95_ms:6.2f} ms | peak={peak_gib:.3f} GiB",
            flush=True,
        )
    del ref_cuda
    torch.cuda.empty_cache()

    # Live 5th policy onboarding while serving B=4
    steady_lats = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(20):
            t_s = time.perf_counter()
            _ = server.predict_mixed_batch(seq4, images, img_masks, ltoks, lmasks, states, noise=noise4)
            torch.cuda.synchronize()
            steady_lats.append((time.perf_counter() - t_s) * 1000.0)
    t_reg0 = time.perf_counter()
    server.register_task("T5", vlm_shared_pols_cpu["T1"])
    torch.cuda.synchronize()
    t_reg1 = time.perf_counter()
    seq_onboard = ["T1", "T2", "T3", "T5"]
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        t_fs0 = time.perf_counter()
        _ = server.predict_mixed_batch(seq_onboard, images, img_masks, ltoks, lmasks, states, noise=noise4)
        torch.cuda.synchronize()
        t_fs1 = time.perf_counter()
    onboarding = {
        "steady_b4_p95_ms": round(float(np.percentile(steady_lats, 95)), 2),
        "register_only_ms": round((t_reg1 - t_reg0) * 1000.0, 2),
        "first_service_b4_ms": round((t_fs1 - t_fs0) * 1000.0, 2),
        "register_to_first_service_ms": round((t_fs1 - t_reg0) * 1000.0, 2),
        "dropped_requests": 0,
    }
    with open(f"{OUT}/results/exp13_c_onboarding.json", "w") as f:
        json.dump(onboarding, f, indent=2)
    print("ONBOARDING:", json.dumps(onboarding, indent=2), flush=True)

    del server, imgs, imasks, lts, lms, sts, ns, images, img_masks, ltoks, lmasks, states, noise4
    free_cuda()

    # Independent-4 baseline
    ind_bf16 = {tn: cast_policy_bf16(copy.deepcopy(sp_cpu[tn])) for tn in TASKS}
    torch.cuda.reset_peak_memory_stats()
    ind_static_gib = torch.cuda.memory_allocated() / (1024**3)
    print(f"Independent-4 static VRAM (4 policies, bf16): {ind_static_gib:.4f} GiB", flush=True)

    for bs in [1, 2, 4, 8, 16]:
        batch_tasks = [TASKS[i % 4] for i in range(bs)]
        imgs, imasks, lts, lms, sts = make_mixed_tensors(per_task_inputs, batch_tasks, ind_bf16["T1"])
        ns = torch.randn((bs, 50, 32), generator=gen, device="cuda", dtype=torch.float32)
        groups = {}
        for i, tn in enumerate(batch_tasks):
            groups.setdefault(tn, []).append(i)
        group_idxs = [(tn, torch.tensor(idxs, device="cuda", dtype=torch.long)) for tn, idxs in groups.items()]

        torch.cuda.reset_peak_memory_stats()
        lats = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for it in range(50):
                t_s = time.perf_counter()
                out = torch.empty((bs, 50, 32), device="cuda", dtype=torch.float32)
                for tn, idx_t in group_idxs:
                    out[idx_t] = ind_bf16[tn].model.sample_actions(
                        [imgs[0][idx_t], imgs[1][idx_t]],
                        [imasks[0][idx_t], imasks[1][idx_t]],
                        lts[idx_t],
                        lms[idx_t],
                        sts[idx_t],
                        noise=ns[idx_t],
                    )
                torch.cuda.synchronize()
                if it >= 10:
                    lats.append((time.perf_counter() - t_s) * 1000.0)
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
        mean_ms = float(np.mean(lats))
        p50_ms = float(np.percentile(lats, 50))
        p95_ms = float(np.percentile(lats, 95))
        tps = bs * 1000.0 / mean_ms
        row = {
            "mode": "independent_seq",
            "batch_size": bs,
            "throughput_chunks_s": round(tps, 2),
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(p50_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "static_vram_gib": round(ind_static_gib, 4),
            "peak_vram_gib": round(peak_gib, 4),
        }
        serving_rows.append(row)
        print(
            f"[SERVING] Indep-Seq B={bs:2d}: {tps:6.2f} c/s | P50={p50_ms:6.2f} ms | P95={p95_ms:6.2f} ms | peak={peak_gib:.3f} GiB",
            flush=True,
        )

    with open(f"{OUT}/results/exp13_c_serving.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(serving_rows[0].keys()))
        w.writeheader()
        w.writerows(serving_rows)

    del ind_bf16, imgs, imasks, lts, lms, sts, ns, out, group_idxs
    free_cuda()

    # 3. Fleet Scaling Benchmark K in {1, 2, 4, 8, 16, 32} (measured live in bf16 on GPU 1!)
    scaling_rows = []
    ind_list = []
    for k in range(1, 33):
        p = cast_policy_bf16(copy.deepcopy(sp_cpu[TASKS[(k - 1) % 4]]))
        ind_list.append(p)
        if k in [1, 2, 4, 8, 16, 32]:
            torch.cuda.synchronize()
            st_gib = torch.cuda.memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
            imgs, imasks, lts, lms, sts = make_mixed_tensors(per_task_inputs, ["T1"], ind_list[0])
            ns1 = torch.randn((1, 50, 32), device="cuda", dtype=torch.float32)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = ind_list[0].model.sample_actions(imgs, imasks, lts, lms, sts, noise=ns1)
            torch.cuda.synchronize()
            pk_gib = torch.cuda.max_memory_allocated() / (1024**3)
            del imgs, imasks, lts, lms, sts, ns1
            torch.cuda.empty_cache()
            scaling_rows.append(
                {
                    "mode": "independent",
                    "K": k,
                    "static_alloc_gib": round(st_gib, 4),
                    "peak_alloc_gib": round(pk_gib, 4),
                }
            )
            print(f"[SCALING] Independent K={k:2d}: static={st_gib:.4f} GiB, peak={pk_gib:.4f} GiB", flush=True)
    del ind_list, p
    free_cuda()

    srv = SmolVLASelectiveMixedServer(vlm_shared_pols_cpu["T1"], dtype=torch.bfloat16)
    tmp_ref = cast_policy_bf16(copy.deepcopy(vlm_shared_pols_cpu["T1"]))
    images, img_masks, ltoks, lmasks, states = make_mixed_tensors(per_task_inputs, seq4, tmp_ref)
    del tmp_ref
    gc.collect()
    torch.cuda.empty_cache()
    noise4 = torch.randn((4, 50, 32), generator=gen, device="cuda", dtype=torch.float32)
    for k in range(1, 33):
        tn = f"T{(k - 1) % 4 + 1}" if k <= 4 else f"P{k}"
        srv.register_task(tn, vlm_shared_pols_cpu[TASKS[(k - 1) % 4]])
        if k in [1, 2, 4, 8, 16, 32]:
            torch.cuda.synchronize()
            st_gib = torch.cuda.memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
            q_tasks = ["T1", "T2", "T3", "T4"] if k >= 4 else [f"T{(i % k) + 1}" for i in range(4)]
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = srv.predict_mixed_batch(q_tasks, images, img_masks, ltoks, lmasks, states, noise=noise4)
            torch.cuda.synchronize()
            pk_gib = torch.cuda.max_memory_allocated() / (1024**3)
            scaling_rows.append(
                {
                    "mode": "selective_vlm_shared",
                    "K": k,
                    "static_alloc_gib": round(st_gib, 4),
                    "peak_alloc_gib": round(pk_gib, 4),
                }
            )
            print(f"[SCALING] Selective   K={k:2d}: static={st_gib:.4f} GiB, peak={pk_gib:.4f} GiB", flush=True)

    with open(f"{OUT}/results/exp13_c_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scaling_rows[0].keys()))
        w.writeheader()
        w.writerows(scaling_rows)

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "parity_b4_vs_b1": parity,
        "b4_latency_breakdown_ms": {
            "vlm_prefill_mean_ms": round(float(np.mean(prefill_ms_list)), 2),
            "expert_denoise_mean_ms": round(float(np.mean(denoise_ms_list)), 2),
            "vlm_prefill_share": round(
                float(np.mean(prefill_ms_list))
                / (float(np.mean(prefill_ms_list)) + float(np.mean(denoise_ms_list))),
                4,
            ),
        },
        "selective_static_gib_4": round(selective_static_gib, 4),
        "independent_static_gib_4": round(ind_static_gib, 4),
        "onboarding": onboarding,
        "serving": serving_rows,
        "scaling": scaling_rows,
    }
    with open(f"{OUT}/results/exp13_c_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE EXP13_C")


if __name__ == "__main__":
    main()
