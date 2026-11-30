"""Continue the native T1 expert using phase-balanced corrective demonstrations."""
import argparse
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
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F

from drawer_gate import rollout, starting_observation
from eval_stations import load_policy
from stations import LAYOUTS, Station, Y_CM, get_task
from train_station import (ActionTokenizer, NUM_ACTIONS_CHUNK, PaddedCollatorForActionPrediction,
                           PurePromptBuilder, RLDSBatchTransform, STATS, normalize_proprio)


def training_batch(episodes, recovery, rng, transform, collator, language, size):
    rows=[]
    for _ in range(size):
        layout = int(rng.integers(len(episodes)))
        group = episodes[layout]
        if recovery:
            phase = int(rng.choice(4,p=(.18,.24,.40,.18)))
            if phase != 0 and rng.random() < .55:
                group = recovery[layout][phase]
            episode, phase_indices = group[int(rng.integers(len(group)))]
        else:
            episode, phase_indices = group[int(rng.integers(len(group)))]
            phase = int(rng.choice(4,p=(.18,.24,.40,.18)))
        frame = int(rng.choice(phase_indices[phase]))
        actions = episode["action"][frame:frame+NUM_ACTIONS_CHUNK]
        if len(actions) < NUM_ACTIONS_CHUNK:
            actions = np.pad(actions,((0,NUM_ACTIONS_CHUNK-len(actions)),(0,0)),mode="edge")
        actions[:,6]=(1-actions[:,6])/2
        state=episode["proprio"][frame].copy()
        state[1]-=Y_CM[0]/100
        observed=dict(image_primary=[episode["front"][frame]],
                      image_wrist=[episode["wrist"][frame]],
                      proprio=normalize_proprio(state,STATS["proprio"]).astype(np.float32))
        rows.append(transform(dict(dataset_name="T1",action=actions.astype(np.float32),
                                   observation=observed,task={"language_instruction":language.encode()})))
    return {name:value.cuda() if isinstance(value,torch.Tensor) else value
            for name,value in collator(rows).items()}


def development(policy,task,seed_start):
    results={}
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
        for layout in LAYOUTS:
            env=Station(task,layout,Y_CM[0],224)
            try:
                results[layout]=[]
                for seed in (seed_start,seed_start+1):
                    obs=starting_observation(env,seed=seed)
                    stats,_=rollout(env,obs,policy,task.language)
                    results[layout].append(dict(seed=seed,success=stats[0],steps=stats[1],
                                                peak_m=stats[2],nearest_m=stats[3],close_near=stats[5]))
            finally:
                env.close()
    counts=[sum(row["success"] for row in results[layout]) for layout in LAYOUTS]
    peak = float(np.mean([row["peak_m"] for layout in LAYOUTS for row in results[layout]]))
    return (min(counts),sum(counts),round(peak,6)),results


def export(model,head,projector,processor,adapter_path,checkpoint,metadata):
    checkpoint.mkdir()
    processor.save_pretrained(checkpoint)
    # Save only the selected adapter and auxiliary heads during training.
    model.save_pretrained(adapter_path)
    torch.save({k:v.to(torch.bfloat16).cpu() for k,v in head.state_dict().items()},
               checkpoint/"action_head--checkpoint.pt")
    torch.save({k:v.to(torch.bfloat16).cpu() for k,v in projector.state_dict().items()},
               checkpoint/"proprio_projector--checkpoint.pt")
    torch.save(model.base_model.model.action_queries.weight.detach().cpu(),
               checkpoint/"action_queries.pt")
    (checkpoint/"dataset_statistics.json").write_text(json.dumps({"T1":STATS}))
    (checkpoint/"training.json").write_text(json.dumps(metadata,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=1800)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--interval",type=int,default=600)
    parser.add_argument("--name",default="drawer-recovery")
    parser.add_argument("--base",type=Path,default=Path("prior-expert-long"))
    parser.add_argument("--extra",type=Path)
    parser.add_argument("--seed",type=int,default=27)
    parser.add_argument("--dev-seed",type=int,default=4200)
    args=parser.parse_args()
    work=Path(args.name)
    work.mkdir()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    task,_=get_task(0)
    cfg,backbone,head,projector,processor=load_policy(args.base,"T1","dual",False)
    model=get_peft_model(backbone,LoraConfig(r=8,lora_alpha=16,target_modules="all-linear",
                                            init_lora_weights="gaussian"))
    model.base_model.model.action_queries.weight.requires_grad_(True)
    head.float()
    projector.float()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]+
                                list(head.parameters())+list(projector.parameters()),lr=8e-5)
    spec=importlib.util.spec_from_file_location("native_finetune","/workspace/MergeVLA/vla-scripts/finetune.py")
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    action_tokenizer=ActionTokenizer(processor.tokenizer)
    transform=RLDSBatchTransform(action_tokenizer,processor.tokenizer,
                                 processor.image_processor.apply_transform,PurePromptBuilder,
                                 use_wrist_image=True,use_minivlm=True)
    collator=PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                                               processor.tokenizer.pad_token_id,padding_side="right")
    captured={}
    def capture_pred(*inputs,**kwargs):
        captured["action"]=head.predict_action(*inputs,**kwargs)
        return captured["action"]

    forward_args=dict(vla=model,action_head=SimpleNamespace(module=SimpleNamespace(predict_action=capture_pred)),
                      proprio_projector=projector,action_tokenizer=action_tokenizer,device_id=0,
                      use_l1_regression=True,use_proprio=True,use_film=False,num_patches=head.num_task_tokens,
                      cfg=SimpleNamespace(phase="Training"))
    best=(-1,-1,-1.) if args.extra else (-1,-1)
    selected=None
    with ExitStack() as stack:
        episodes=[]
        recovery=[]
        train_files={}
        for layout in LAYOUTS:
            files=sorted((Path("recovery-data")/layout).glob("seed-*.h5"))
            assert len(files)==36, (layout,len(files))
            group=[]
            for path in files:
                episode=stack.enter_context(h5py.File(path,"r"))
                phase=episode["phase"][:]
                positions=[np.flatnonzero(phase==i) for i in range(4)]
                assert all(len(x)>0 for x in positions),path
                group.append((episode,positions))
            episodes.append(group)
            train_files[layout]=[p.name for p in files]
            if args.extra:
                correction_files=sorted((args.extra/layout).glob("seed-*.h5"))
                assert len(correction_files)>=12,layout
                by_phase=[[] for _ in range(4)]
                for path in correction_files:
                    episode=stack.enter_context(h5py.File(path,"r"))
                    phases=episode["phase"][:]
                    indices=[np.flatnonzero(phases==i) for i in range(4)]
                    for i in range(1,4):
                        if len(indices[i]):
                            by_phase[i].append((episode,indices))
                assert all(by_phase[1:]),layout
                recovery.append(by_phase)
                train_files[layout+"_student_recovery"]=[p.name for p in correction_files]
        started=time.monotonic()
        for step in range(1,args.steps+1):
            captured.clear()
            model.train()
            head.train()
            projector.train()
            batch=training_batch(episodes,recovery,rng,transform,collator,task.language,args.batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                native.run_forward_pass(batch=batch,**forward_args)
                prediction=captured["action"].float()
                target=batch["actions"].float()
                motion=F.l1_loss(prediction[...,:6],target[...,:6])
                grip_value=prediction[...,6]
                grip_target=target[...,6]
                grip=F.binary_cross_entropy_with_logits(4*(grip_value-.5),grip_target)
                loss=motion+.15*grip+.15*F.l1_loss(grip_value,grip_target)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            if step==1 or step%100==0:
                print(json.dumps(dict(step=step,motion_l1=float(motion.item()),
                                      grip_bce=float(grip.item()),elapsed_s=round(time.monotonic()-started,1))),
                      flush=True)
            if step%args.interval==0 or step==args.steps:
                captured.clear()
                model.eval()
                head.eval()
                projector.eval()
                score, details=development((cfg,model.base_model.model,head,projector,processor),task,args.dev_seed)
                if not args.extra:
                    score=score[:2]
                row=dict(step=step,score=score,results=details)
                with (work/"development.jsonl").open("a") as f:
                    f.write(json.dumps(row)+"\n")
                print(json.dumps(row),flush=True)
                if score>best:
                    best=score
                    selected=step
                    export(model,head,projector,processor,work/f"adapter-{step}",work/f"checkpoint-{step}",
                           dict(step=step,trained_from=str(args.base),training_files=train_files,
                                training_seed=args.seed,dev=row))
                if score[:2]==(2,4):
                    break

    # Reconstruct exactly the selected model from its initial weights and adapter.
    from peft import PeftModel
    del model, backbone, optimizer, forward_args
    torch.cuda.empty_cache()
    _,base,_,_,_=load_policy(args.base,"T1","dual",False)
    queries=torch.load(work/f"checkpoint-{selected}"/"action_queries.pt",weights_only=True)
    with torch.no_grad():
        base.action_queries.weight.copy_(queries)
    best_model=PeftModel.from_pretrained(base,work/f"adapter-{selected}")
    best_model.merge_and_unload(safe_merge=True).save_pretrained(work/f"checkpoint-{selected}")
    (work/"selection.json").write_text(json.dumps(dict(step=selected,score=best,
                                                      checkpoint=f"checkpoint-{selected}")))
    print("selected",selected,best,flush=True)


if __name__=="__main__":
    main()
