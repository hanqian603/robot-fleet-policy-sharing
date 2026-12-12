"""Exp 12-C Part B: Live multiprocessing concurrent multi-environment LIBERO serving on 1 GPU."""
import os
# Note: parent/server keeps GPU CUDA; simulator worker subprocesses set MUJOCO_GL=osmesa (or egl fallback) before robosuite import.
import csv
import gc
import hashlib
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import queue
import sys
import time
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

ROOT = Path("/workspace/outputs/cross-station-generalization-20261201")
EXP = ROOT / "exp12-20261207"
OUT = EXP / "exp12c"
TASK_KEYS = ("T1", "T2", "T3", "T4")
FLEET_SIZES = (1, 2, 4, 8)
EPISODES_PER_WORKER = 4
SEEDS = (83000, 83001, 83002, 83003)
COALESCE_WINDOW_S = 0.004  # 4.0 ms

# SharedMemory layout constants per worker slot
FRONT_NBYTES = 224 * 224 * 3
WRIST_NBYTES = 224 * 224 * 3
PROPRIO_NBYTES = 8 * 4
ACTION_NBYTES = 8 * 7 * 4
SLOT_NBYTES = FRONT_NBYTES + WRIST_NBYTES + PROPRIO_NBYTES + ACTION_NBYTES


def slot_views(buf):
    off = 0
    front = np.ndarray((224, 224, 3), dtype=np.uint8, buffer=buf, offset=off); off += FRONT_NBYTES
    wrist = np.ndarray((224, 224, 3), dtype=np.uint8, buffer=buf, offset=off); off += WRIST_NBYTES
    proprio = np.ndarray((8,), dtype=np.float32, buffer=buf, offset=off); off += PROPRIO_NBYTES
    action = np.ndarray((8, 7), dtype=np.float32, buffer=buf, offset=off)
    return front, wrist, proprio, action


def strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def init_server_models(mode: str, k_end: int):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, "/workspace/MergeVLA")
    from experiments.robot.openvla_utils import center_crop_image, normalize_proprio
    from prismatic.vla.constants import ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK, NUM_TOKENS
    from qualify_experts import public_policy
    from stations import get_task

    all_stats = {}
    prompts = {}
    for tidx, tk in enumerate(TASK_KEYS):
        all_stats.update(json.loads((EXP / "inputs" / tk / "dataset_statistics.json").read_text()))
        task, _ = get_task(tidx)
        prompts[tk] = f"In: What action should the robot take to {task.language.lower()}?\nOut:"

    if mode == "independent_grouped":
        experts = {}
        proc = None
        for tk in TASK_KEYS:
            _, m, h, p, pr = public_policy(EXP / "inputs" / tk, tk, horizon=8, center_crop=True)
            m.eval(); h.eval(); p.eval()
            experts[tk] = (m, h, p)
            if proc is None:
                proc = pr
        state = {"experts": experts, "proc": proc, "prompts": prompts}
    else:
        _, shared_model, shared_head, _, proc = public_policy(EXP / "inputs/goal", "libero_goal", horizon=8, center_crop=True)
        shared_model.norm_stats.update(all_stats)
        shared_model.eval(); shared_head.eval()
        num_patches = shared_head.num_task_tokens
        del shared_head.model.layer_norm2
        del shared_head.model.fc2
        while len(shared_head.model.mlp_resnet_blocks) > (k_end + 1):
            del shared_head.model.mlp_resnet_blocks[-1]

        late_heads, projs = {}, {}
        for tk in TASK_KEYS:
            _c, _m, h, p, _p = public_policy(EXP / "inputs" / tk, tk, horizon=8, center_crop=True)
            projs[tk] = p.eval()
            late_heads[tk] = {
                "blocks": nn.ModuleList([h.model.mlp_resnet_blocks[i] for i in range(k_end + 1, 24)]).eval(),
                "ln2": h.model.layer_norm2.eval(), "fc2": h.model.fc2.eval(),
            }
            del _c, _m, _p, h
        gc.collect(); torch.cuda.empty_cache()
        state = {
            "model": shared_model, "early_head": shared_head.model,
            "late_heads": late_heads, "projs": projs, "proc": proc,
            "prompts": prompts, "num_patches": num_patches, "k_end": k_end,
        }

    torch.cuda.synchronize()
    return state, (center_crop_image, normalize_proprio, ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK, NUM_TOKENS)


def server_process_main(mode: str, k_end: int, max_batch: int, shm_names, req_q, resp_qs, ready_ev, out_stats_q):
    state, (center_crop_image, normalize_proprio, ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK, NUM_TOKENS) = init_server_models(mode, k_end)
    proc = state["proc"]
    prompts = state["prompts"]
    pad_id = proc.tokenizer.pad_token_id or 0
    shms = [shared_memory.SharedMemory(name=nm) for nm in shm_names]
    views = [slot_views(s.buf) for s in shms]

    def prep_batch(items, model_for_stats):
        ids_list, mask_list, lbl_list, pix_list, prop_list, prompt_lens, tkeys = [], [], [], [], [], [], []
        for wid, seq_id, tk, _ in items:
            front, wrist, prop, _ = views[wid]
            p_im = center_crop_image(Image.fromarray(front).convert("RGB"))
            w_im = center_crop_image(Image.fromarray(wrist).convert("RGB"))
            pr = prompts[tk]
            inp = proc(pr, p_im)
            winp = proc(pr, w_im)
            pix = torch.cat([inp["pixel_values"], winp["pixel_values"]], dim=1)
            raw_ids, raw_mask = inp["input_ids"], inp["attention_mask"]
            raw_lbl = torch.full_like(raw_ids, IGNORE_INDEX)
            prompt_lens.append(int(raw_ids.shape[-1] - 1))
            prep_ids, prep_mask = model_for_stats._prepare_input_for_action_prediction(raw_ids, raw_mask)
            prep_lbl = model_for_stats._prepare_labels_for_action_prediction(raw_lbl, prep_ids)
            ids_list.append(prep_ids.squeeze(0))
            mask_list.append(prep_mask.squeeze(0))
            lbl_list.append(prep_lbl.squeeze(0))
            pix_list.append(pix.squeeze(0))
            prop_list.append(normalize_proprio(prop.copy(), model_for_stats.norm_stats[tk]["proprio"]))
            tkeys.append(tk)

        max_len = max(x.shape[0] for x in ids_list)
        bsz = len(items)
        pids = torch.full((bsz, max_len), pad_id, dtype=ids_list[0].dtype)
        pmask = torch.zeros((bsz, max_len), dtype=mask_list[0].dtype)
        plbl = torch.full((bsz, max_len), IGNORE_INDEX, dtype=lbl_list[0].dtype)
        for i in range(bsz):
            n = ids_list[i].shape[0]
            pids[i, :n] = ids_list[i]; pmask[i, :n] = mask_list[i]; plbl[i, :n] = lbl_list[i]
        return (
            pids.to("cuda:0"), pmask.to("cuda:0"), plbl.to("cuda:0"),
            torch.stack(pix_list, dim=0).to("cuda:0", dtype=torch.bfloat16),
            torch.tensor(np.stack(prop_list, axis=0), device="cuda:0", dtype=torch.bfloat16),
            prompt_lens, tkeys,
        )

    def vlm_fwd(model, pids, pmask, plbl, pix, prompt_lens):
        ie = model.get_input_embeddings()(pids)
        am = model._process_action_masks(plbl)
        pe = model._process_vision_features(pix, None, use_film=False)
        npatch = model.vision_backbone.get_num_patches() * model.vision_backbone.get_num_images_in_input()
        aq = model.action_queries.weight.unsqueeze(0).expand(ie.shape[0], -1, -1)
        ie = model._replace_input_embeddings(ie, am, aq)
        mm_e, mm_m = model._build_multimodal_attention(ie, pe, pmask)
        lm = model.language_model(
            input_ids=None, attention_mask=mm_m, position_ids=None, past_key_values=None,
            inputs_embeds=mm_e, labels=None, use_cache=False, output_attentions=False,
            output_hidden_states=True, return_dict=True,
        )
        all_l = torch.stack(lm.hidden_states, dim=1)
        th = all_l[:, :, :npatch, :]
        if len(set(prompt_lens)) == 1:
            p0 = prompt_lens[0]
            ah = all_l[:, :, npatch + p0 : npatch + p0 + NUM_TOKENS, :]
        else:
            ah = torch.cat([all_l[i:i+1, :, npatch + pl : npatch + pl + NUM_TOKENS, :] for i, pl in enumerate(prompt_lens)], dim=0)
        return torch.cat((th, ah), dim=2).to(torch.bfloat16)

    # Warmup 3 dummy passes using zeros so CUDA graphs / cuBLAS caches warm before fleet timer starts
    with torch.inference_mode():
        # Warm with static small tensor
        views[0][0].fill(128); views[0][1].fill(128); views[0][2].fill(0.0)
        for tk in TASK_KEYS:
            items = [(0, 0, tk, time.perf_counter_ns())]
            dm = state["experts"][tk][0] if mode == "independent_grouped" else state["model"]
            pids, pmask, plbl, pix, props, plens, tkeys = prep_batch(items, dm)
            if mode == "independent_grouped":
                m, h, p = state["experts"][tk]
                mh = vlm_fwd(m, pids, pmask, plbl, pix, plens)
                _ = h.predict_action(mh, proprio=props, proprio_projector=p)
            else:
                mh = vlm_fwd(state["model"], pids, pmask, plbl, pix, plens)
                npatch = state["num_patches"]
                h_t, h_a = mh[:, :, :npatch, :], mh[:, :, npatch:, :]
                pf = state["projs"][tk](props).unsqueeze(1)
                x = torch.zeros((1, NUM_ACTIONS_CHUNK, ACTION_DIM * state["model"].llm_dim), device="cuda:0", dtype=torch.bfloat16)
                x = state["early_head"].relu(state["early_head"].fc1(state["early_head"].layer_norm1(x)))
                for i in range(k_end + 1):
                    x = state["early_head"].mlp_resnet_blocks[i](x, h_t=h_t[:, i+1, :], h_a=h_a[:, i+1, :], p=pf)
                tail = state["late_heads"][tk]
                for j, blk in enumerate(tail["blocks"]):
                    x = blk(x, h_t=h_t[:, k_end+2+j, :], h_a=h_a[:, k_end+2+j, :], p=pf)
                _ = tail["fc2"](tail["ln2"](x))
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    ready_ev.set()

    batch_sizes_seen = []
    with torch.inference_mode():
        while True:
            first = req_q.get()
            if first is None:
                break
            batch = [first]
            t_recv_first_ns = time.perf_counter_ns()
            deadline = time.perf_counter() + COALESCE_WINDOW_S
            while len(batch) < max_batch:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    nxt = req_q.get(timeout=rem)
                    if nxt is None:
                        # Push None back and exit after processing queued batch
                        req_q.put(None)
                        break
                    batch.append(nxt)
                except queue.Empty:
                    break

            t_coalesced_ns = time.perf_counter_ns()
            bsz = len(batch)
            batch_sizes_seen.append(bsz)

            if mode == "independent_grouped":
                groups = {}
                for pos, it in enumerate(batch):
                    groups.setdefault(it[2], []).append((pos, it))
                actions_out = [None] * bsz
                for tk, grp in groups.items():
                    m, h, p = state["experts"][tk]
                    sub_items = [it for _, it in grp]
                    pids, pmask, plbl, pix, props, plens, tkeys = prep_batch(sub_items, m)
                    mh = vlm_fwd(m, pids, pmask, plbl, pix, plens)
                    na = h.predict_action(mh, proprio=props, proprio_projector=p).float().cpu().numpy()
                    for j, (pos, _) in enumerate(grp):
                        actions_out[pos] = m._unnormalize_actions(na[j], unnorm_key=tk)
                torch.cuda.synchronize()
            else:
                sm = state["model"]
                eh = state["early_head"]
                npatch = state["num_patches"]
                pids, pmask, plbl, pix, props, plens, tkeys = prep_batch(batch, sm)
                mh = vlm_fwd(sm, pids, pmask, plbl, pix, plens)

                p_feats = torch.empty((bsz, 1, sm.llm_dim), device="cuda:0", dtype=torch.bfloat16)
                for tk in set(tkeys):
                    idx = [i for i, k in enumerate(tkeys) if k == tk]
                    idx_t = torch.tensor(idx, device="cuda:0", dtype=torch.long)
                    p_feats.index_copy_(0, idx_t, state["projs"][tk](props.index_select(0, idx_t)).unsqueeze(1))

                h_t, h_a = mh[:, :, :npatch, :], mh[:, :, npatch:, :]
                x = torch.zeros((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM * sm.llm_dim), device="cuda:0", dtype=torch.bfloat16)
                x = eh.relu(eh.fc1(eh.layer_norm1(x)))
                for i in range(k_end + 1):
                    x = eh.mlp_resnet_blocks[i](x, h_t=h_t[:, i+1, :], h_a=h_a[:, i+1, :], p=p_feats)

                norm_act = torch.empty((bsz, NUM_ACTIONS_CHUNK, ACTION_DIM), device="cuda:0", dtype=torch.float32)
                for tk in set(tkeys):
                    idx = [i for i, k in enumerate(tkeys) if k == tk]
                    idx_t = torch.tensor(idx, device="cuda:0", dtype=torch.long)
                    xt = x.index_select(0, idx_t)
                    ht_t, ha_t, pt_t = h_t.index_select(0, idx_t), h_a.index_select(0, idx_t), p_feats.index_select(0, idx_t)
                    tail = state["late_heads"][tk]
                    for j, blk in enumerate(tail["blocks"]):
                        xt = blk(xt, h_t=ht_t[:, k_end+2+j, :], h_a=ha_t[:, k_end+2+j, :], p=pt_t)
                    xt = tail["fc2"](tail["ln2"](xt))
                    norm_act.index_copy_(0, idx_t, xt.float())

                na_np = norm_act.cpu().numpy()
                torch.cuda.synchronize()
                actions_out = [sm._unnormalize_actions(na_np[i], unnorm_key=tkeys[i]) for i in range(bsz)]

            t_gpu_done_ns = time.perf_counter_ns()
            gpu_ms = (t_gpu_done_ns - t_coalesced_ns) / 1e6
            for pos, (wid, seq_id, tk, t_obs_ns) in enumerate(batch):
                views[wid][3][:] = actions_out[pos]
                # Queue coalesce from first item's recv or this item's arrival (use t_coalesced - t_recv_first capped >=0, exact per-req ipc_req)
                resp_qs[wid].put((seq_id, t_obs_ns, t_recv_first_ns, t_coalesced_ns, t_gpu_done_ns, bsz))

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
    for s in shms:
        s.close()
    out_stats_q.put({"peak_alloc_gib": peak_alloc, "batch_sizes": batch_sizes_seen})


def worker_process_main(wid: int, n_workers: int, shm_name: str, req_q, resp_q, start_barrier,
                        capture_video: bool, out_q, gl_backend: str):
    os.environ["MUJOCO_GL"] = gl_backend
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, "/workspace/MergeVLA")
    from experiments.robot.libero import run_libero_eval as ev
    from stations import LAYOUTS, Y_CM, Station, get_task

    task_idx = wid % 4
    tk = TASK_KEYS[task_idx]
    task, _ = get_task(task_idx)
    shm = shared_memory.SharedMemory(name=shm_name)
    front_buf, wrist_buf, prop_buf, act_buf = slot_views(shm.buf)

    # Create paired layouts across the 4 episodes per worker
    episodes_cfg = [(LAYOUTS[ep_i % 2], SEEDS[ep_i]) for ep_i in range(EPISODES_PER_WORKER)]
    envs = {ly: Station(task, ly, Y_CM[task_idx], 224) for ly in LAYOUTS}

    start_barrier.wait()
    ep_records = []
    lat_records = []
    seq_counter = 0

    try:
        for ep_i, (layout, seed) in enumerate(episodes_cfg):
            env = envs[layout]
            ev.set_seed_everywhere(seed)
            obs = env.reset(seed=seed)
            shash = hashlib.sha256(np.asarray(env.env.get_sim_state()).tobytes()).hexdigest()
            for _ in range(12):
                obs, _, _, _ = env.step(ev.get_libero_dummy_action("mergevla"))

            max_steps = 300
            t = 0
            success = False
            frames = []
            while t < max_steps:
                prep_obs, front_raw = ev.prepare_observation(obs, 224)
                if capture_video and ep_i == 0:
                    frames.append(front_raw)
                front_buf[:] = prep_obs["full_image"]
                wrist_buf[:] = prep_obs["wrist_image"]
                prop_buf[:] = np.asarray(prep_obs["state"], dtype=np.float32)

                seq_counter += 1
                t_obs_ns = time.perf_counter_ns()
                req_q.put((wid, seq_counter, tk, t_obs_ns))
                r_seq, _, t_recv_ns, t_coal_ns, t_gpu_ns, bsz = resp_q.get()
                t_done_ns = time.perf_counter_ns()
                assert r_seq == seq_counter

                chunk = act_buf.copy()
                rtt_ms = (t_done_ns - t_obs_ns) / 1e6
                lat_records.append({
                    "worker_id": wid, "task": tk, "episode_idx": ep_i, "step": t,
                    "batch_size_seen": bsz,
                    "ipc_req_ms": round(max(0.0, (t_recv_ns - t_obs_ns) / 1e6), 3),
                    "queue_coalesce_ms": round(max(0.0, (t_coal_ns - t_recv_ns) / 1e6), 3),
                    "gpu_compute_ms": round(max(0.0, (t_gpu_ns - t_coal_ns) / 1e6), 3),
                    "ipc_reply_ms": round(max(0.0, (t_done_ns - t_gpu_ns) / 1e6), 3),
                    "total_rtt_ms": round(rtt_ms, 3),
                })

                for a_row in chunk:
                    ctrl = ev.process_action(a_row.copy(), "mergevla")
                    obs, reward, done, info = env.step(np.asarray(ctrl).tolist())
                    t += 1
                    if done:
                        success = True
                        break
                    if t >= max_steps:
                        break
                if success:
                    break

            ep_records.append({
                "worker_id": wid, "task": tk, "layout": layout, "reset_seed": seed,
                "initial_state_sha256": shash, "success": int(success), "steps": int(t),
            })
            if capture_video and ep_i == 0 and frames:
                vpath = OUT / f"tmp_live_w{wid}_{tk}_s{int(success)}.npz"
                np.savez_compressed(vpath, frames=np.stack(frames, axis=0))
    finally:
        for e in envs.values():
            e.close()
        shm.close()

    out_q.put((wid, ep_records, lat_records))


def run_fleet_case(mode: str, n_workers: int, k_end: int, gl_backend: str):
    for old in OUT.glob("tmp_live_w*"):
        old.unlink()
    ctx = mp.get_context("spawn")
    shms = []
    shm_names = []
    for _ in range(n_workers):
        s = shared_memory.SharedMemory(create=True, size=SLOT_NBYTES)
        shms.append(s)
        shm_names.append(s.name)

    req_q = ctx.Queue()
    resp_qs = [ctx.Queue() for _ in range(n_workers)]
    ready_ev = ctx.Event()
    srv_stats_q = ctx.Queue()
    wrk_out_q = ctx.Queue()
    start_barrier = ctx.Barrier(n_workers + 1)

    workers = []
    srv = None
    try:
        srv = ctx.Process(
            target=server_process_main,
            args=(mode, k_end, n_workers, shm_names, req_q, resp_qs, ready_ev, srv_stats_q),
        )
        srv.start()
        ready_ev.wait(timeout=180)
        assert ready_ev.is_set(), f"Server failed to become ready for {mode} N={n_workers}"

        for wid in range(n_workers):
            cap = (n_workers == 4 and mode != "independent_grouped")
            p = ctx.Process(
                target=worker_process_main,
                args=(wid, n_workers, shm_names[wid], req_q, resp_qs[wid], start_barrier, cap, wrk_out_q, gl_backend),
            )
            p.start()
            workers.append(p)

        start_barrier.wait(timeout=180)
        t_wall_0 = time.perf_counter()

        ep_all, lat_all = [], []
        for _ in range(n_workers):
            _, eps, lats = wrk_out_q.get(timeout=900)
            ep_all.extend(eps)
            lat_all.extend(lats)

        t_wall_1 = time.perf_counter()
        wall_s = t_wall_1 - t_wall_0

        for p in workers:
            p.join(timeout=30)
        req_q.put(None)
        srv_stats = srv_stats_q.get(timeout=60)
        srv.join(timeout=30)
    finally:
        for p in workers:
            if p.is_alive():
                p.terminate()
        if srv is not None and srv.is_alive():
            srv.terminate()
        for s in shms:
            try:
                s.close()
            finally:
                try:
                    s.unlink()
                except FileNotFoundError:
                    pass

    # Compose 2x2 mosaic video if N=4 Selective finished capturing
    if n_workers == 4 and mode != "independent_grouped":
        npzs = sorted(OUT.glob("tmp_live_w*.npz"))
        if len(npzs) == 4:
            all_f = [np.load(p)["frames"] for p in npzs]
            max_len = max(len(x) for x in all_f)
            mosaic = []
            for idx in range(max_len):
                fs = [x[min(idx, len(x) - 1)] for x in all_f]
                top = np.concatenate([fs[0], fs[1]], axis=1)
                bot = np.concatenate([fs[2], fs[3]], axis=1)
                mosaic.append(np.concatenate([top, bot], axis=0))
            imageio.mimsave(OUT / f"live_fleet_N4_{mode}.mp4", mosaic, fps=20)
            for p in npzs:
                p.unlink()

    return ep_all, lat_all, wall_s, srv_stats


def preflight_gl_backend():
    """Verify osmesa vs egl works cleanly in a child spawn before 8-worker fleet runs."""
    for gl in ("osmesa", "egl"):
        try:
            env = os.environ.copy()
            env["MUJOCO_GL"] = gl
            p = __import__("subprocess").run(
                [sys.executable, "-c",
                 "import sys; sys.path.insert(0, '/workspace/outputs/cross-station-generalization-20261201'); "
                 "from stations import Station, get_task, Y_CM; t,_=get_task(0); e=Station(t,'moving_table',Y_CM[0],224); e.reset(83000); e.close(); print('GL_OK')"],
                env=env, capture_output=True, text=True, timeout=60,
            )
            if p.returncode == 0 and "GL_OK" in p.stdout:
                print(f"Preflight MUJOCO_GL={gl}: OK", flush=True)
                return gl
            print(f"Preflight MUJOCO_GL={gl} failed: {p.stderr[-200:]}", flush=True)
        except Exception as e:
            print(f"Preflight MUJOCO_GL={gl} exc: {e}", flush=True)
    raise RuntimeError("No working MUJOCO_GL backend found for worker processes")


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    sens_path = EXP / "exp12a/holdout_deep_sensitivity.json"
    exp12a_sum = json.loads((EXP / "exp12a/exp12a_summary.json").read_text())
    if sens_path.is_file():
        k_end = int(json.loads(sens_path.read_text()).get("k_deploy", exp12a_sum.get("selected_k_end", 15)))
    else:
        k_end = int(exp12a_sum.get("selected_k_end", 15))
    gl_backend = preflight_gl_backend()

    modes = ("independent_grouped", f"selective_head_0_{k_end}_mixed")
    ep_rows, lat_rows, fleet_summaries = [], [], []
    pairing = {}

    for n_w in FLEET_SIZES:
        # Interleave mode order cleanly across N (forward on odd index, reverse on even)
        order = modes if n_w in (1, 4) else tuple(reversed(modes))
        for mode in order:
            eps, lats, wall_s, srv_stats = run_fleet_case(mode, n_w, k_end, gl_backend)
            for r in eps:
                pkey = (n_w, r["worker_id"], r["task"], r["layout"], r["reset_seed"])
                if pkey in pairing:
                    assert pairing[pkey] == r["initial_state_sha256"], f"Live fleet hash mismatch {pkey}"
                else:
                    pairing[pkey] = r["initial_state_sha256"]
                ep_rows.append({"mode": mode, "N": n_w, **r})
            for lr in lats:
                lat_rows.append({"mode": mode, "N": n_w, **lr})

            rtts = np.array([x["total_rtt_ms"] for x in lats], dtype=float)
            reqs_ms = np.array([x["ipc_req_ms"] for x in lats], dtype=float)
            coals_ms = np.array([x["queue_coalesce_ms"] for x in lats], dtype=float)
            gpus_ms = np.array([x["gpu_compute_ms"] for x in lats], dtype=float)
            reps_ms = np.array([x["ipc_reply_ms"] for x in lats], dtype=float)
            bszs = np.array(srv_stats["batch_sizes"], dtype=float)

            n_eps = len(eps)
            succ = sum(x["success"] for x in eps)
            n_chunks = len(lats)
            sum_row = {
                "mode": mode, "N": n_w, "gl_backend": gl_backend,
                "episodes": n_eps, "successes": succ, "success_rate": round(succ / n_eps, 4),
                "total_chunks": n_chunks, "wall_sec": round(wall_s, 2),
                "episodes_per_hour": round(n_eps / wall_s * 3600.0, 1),
                "chunks_per_sec": round(n_chunks / wall_s, 2),
                "mean_batch_size": round(float(bszs.mean()), 2) if len(bszs) else 0.0,
                "rtt_p50_ms": round(float(np.percentile(rtts, 50)), 2),
                "rtt_p95_ms": round(float(np.percentile(rtts, 95)), 2),
                "rtt_p99_ms": round(float(np.percentile(rtts, 99)), 2),
                "ipc_req_mean_ms": round(float(reqs_ms.mean()), 2),
                "coalesce_mean_ms": round(float(coals_ms.mean()), 2),
                "gpu_compute_mean_ms": round(float(gpus_ms.mean()), 2),
                "ipc_reply_mean_ms": round(float(reps_ms.mean()), 2),
                "miss_gt_100ms_pct": round(float((rtts > 100.0).mean() * 100.0), 2),
                "miss_gt_200ms_pct": round(float((rtts > 200.0).mean() * 100.0), 2),
                "peak_alloc_gib": srv_stats["peak_alloc_gib"],
            }
            fleet_summaries.append(sum_row)
            print(f"[LiveFleet][N={n_w}][{mode}] succ={succ}/{n_eps} wall={wall_s:.1f}s "
                  f"ep/hr={sum_row['episodes_per_hour']} p95={sum_row['rtt_p95_ms']}ms miss200={sum_row['miss_gt_200ms_pct']}% avgB={sum_row['mean_batch_size']}", flush=True)

    with (OUT / "live_fleet_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        w.writeheader(); w.writerows(ep_rows)
    with (OUT / "live_fleet_latency.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lat_rows[0].keys()))
        w.writeheader(); w.writerows(lat_rows)
    out = {"k_end": k_end, "gl_backend": gl_backend, "runs": fleet_summaries, "elapsed_sec": round(time.monotonic() - t0, 1)}
    (OUT / "live_fleet_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Exp 12-C Part B Complete!", flush=True)


if __name__ == "__main__":
    main()
