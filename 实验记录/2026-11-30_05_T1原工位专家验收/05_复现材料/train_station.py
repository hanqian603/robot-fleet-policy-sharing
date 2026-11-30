"""Fine-tune the MergeVLA backbone, continuous head, and proprio projector."""
import argparse
import importlib.util
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor

from experiments.robot.openvla_utils import get_vla, normalize_proprio
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.models.projectors import ProprioProjector
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import NUM_ACTIONS_CHUNK
from prismatic.vla.datasets import RLDSBatchTransform
from stations import LAYOUTS, Y_CM, get_task

BASE = Path("checkpoint-links/Pretrained-VLM").resolve()
CONFIG = Path("/workspace/MergeVLA/pretrained_models/configs")
# Prespecified physical bounds shared across all tasks and both layouts.
STATS = {
    "action": {"q01": [-1.]*6+[0.], "q99": [1.]*7, "mask": [True]*6+[False]},
    "proprio": {"q01": [-.85,-.55,.80,-np.pi,-np.pi,-np.pi,-.05,-.05],
                "q99": [.45,.55,1.40,np.pi,np.pi,np.pi,.05,.05]},
}


def sample_batch(episodes, rng, transform, collator, task, task_index, camera, size):
    rows = []
    for _ in range(size):
        ep = episodes[int(rng.integers(len(episodes)))]
        i = int(rng.integers(len(ep["action"])))
        actions = ep["action"][i:i+NUM_ACTIONS_CHUNK]
        if len(actions) < NUM_ACTIONS_CHUNK:
            actions = np.pad(actions,((0,NUM_ACTIONS_CHUNK-len(actions)),(0,0)),mode="edge")
        actions[:,6] = (1-actions[:,6])/2  # Robosuite closes at +1. MergeVLA closes below 0.5.
        proprio = ep["proprio"][i].copy()
        proprio[1] -= Y_CM[task_index]/100
        images = {"image_primary":[ep["front" if camera=="dual" else "wrist"][i]],
                  "proprio":normalize_proprio(proprio, STATS["proprio"]).astype(np.float32)}
        if camera=="dual":
            images["image_wrist"]=[ep["wrist"][i]]
        rows.append(transform({"dataset_name":f"T{task_index+1}","action":actions.astype(np.float32),
                      "observation":images,"task":{"language_instruction":task.language.encode()}}))
    values = collator(rows)
    return {k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in values.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("task",type=int,choices=range(1,5))
    parser.add_argument("camera",choices=("dual","wrist"))
    parser.add_argument("--steps",type=int,default=180)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--run",default="experts")
    parser.add_argument("--demonstrations",default="demonstrations")
    args=parser.parse_args()
    task_index=args.task-1
    task,_=get_task(task_index)
    random.seed(7)
    torch.manual_seed(7)
    rng=np.random.default_rng(7)
    val_rng=np.random.default_rng(19)
    train=[]
    dev=[]
    handles=[]
    out=Path(args.run)/args.camera/f"T{args.task}"
    out.parent.mkdir(parents=True,exist_ok=True)
    partial=out.with_name(out.name+".partial")
    partial.mkdir()
    split={}
    for layout in LAYOUTS:
        files=sorted((Path(args.demonstrations)/layout/f"T{args.task}").glob("seed-*.h5"))
        assert len(files)==12
        split[layout]={"train":[f.name for f in files[:10]],"dev":[f.name for f in files[10:]]}
        for i,path in enumerate(files):
            h=h5py.File(path,"r")
            handles.append(h)
            (train if i<10 else dev).append(h)
    spec=importlib.util.spec_from_file_location("native_finetune","/workspace/MergeVLA/vla-scripts/finetune.py")
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    n_images = 2 if args.camera=="dual" else 1
    backbone=get_vla(SimpleNamespace(pretrained_checkpoint=str(BASE),num_images_in_input=n_images))
    processor=AutoProcessor.from_pretrained(CONFIG,trust_remote_code=False)
    action_tokenizer=ActionTokenizer(processor.tokenizer)
    transform=RLDSBatchTransform(action_tokenizer,processor.tokenizer,
                                 processor.image_processor.apply_transform,PurePromptBuilder,
                                 use_wrist_image=n_images==2,use_minivlm=True)
    collator=PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                                               processor.tokenizer.pad_token_id,padding_side="right")
    patches=backbone.vision_backbone.get_num_patches()*n_images
    head=L1RegressionActionHead(backbone.llm_dim,backbone.llm_dim,num_task_tokens=patches).cuda()
    proprio=ProprioProjector(backbone.llm_dim,8).cuda()
    model=get_peft_model(backbone,LoraConfig(r=8,lora_alpha=16,target_modules="all-linear",
                                             init_lora_weights="gaussian"))
    model.base_model.model.action_queries.weight.requires_grad_(True)
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]+
                           list(head.parameters())+list(proprio.parameters()),lr=2e-4)
    started=time.monotonic()
    history=[]
    for step in range(1,args.steps+1):
        model.train()
        head.train()
        batch=sample_batch(train,rng,transform,collator,task,task_index,args.camera,args.batch)
        opt_args=dict(vla=model,action_head=SimpleNamespace(module=head),
                      proprio_projector=proprio,action_tokenizer=action_tokenizer,
                      device_id=0,use_l1_regression=True,use_proprio=True,use_film=False,num_patches=patches)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,_=native.run_forward_pass(**opt_args,batch=batch,cfg=SimpleNamespace(phase="Training"))
        assert torch.isfinite(loss).item()
        loss.backward()
        optim.step()
        if step==1 or step%20==0 or step==args.steps:
            model.eval()
            head.eval()
            dev_scores=[]
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                for _ in range(4):
                    vb=sample_batch(dev,val_rng,transform,collator,task,task_index,args.camera,args.batch)
                    value,_=native.run_forward_pass(**opt_args,batch=vb,cfg=SimpleNamespace(phase="Inference"))
                    dev_scores.append(value.item())
            row=dict(step=step,train_l1=loss.item(),dev_l1=float(np.mean(dev_scores)),
                     elapsed_s=round(time.monotonic()-started,2))
            history.append(row)
            print(json.dumps(row),flush=True)
    for handle in handles:
        handle.close()
    processor.save_pretrained(partial)
    model.merge_and_unload(safe_merge=True).save_pretrained(partial)
    torch.save({k:v.to(torch.bfloat16).cpu() for k,v in head.state_dict().items()},
               partial/"action_head--checkpoint.pt")
    torch.save({k:v.to(torch.bfloat16).cpu() for k,v in proprio.state_dict().items()},
               partial/"proprio_projector--checkpoint.pt")
    (partial/"dataset_statistics.json").write_text(json.dumps({f"T{args.task}":STATS},indent=2))
    (partial/"training.json").write_text(json.dumps(dict(config=vars(args),split=split,history=history),indent=2))
    partial.rename(out)


if __name__=="__main__":
    main()
