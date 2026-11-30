"""Compare training and deployment predictions on identical recorded simulator frames."""
import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from PIL import Image

from eval_stations import ev, load_policy
from stations import LAYOUTS, Y_CM, get_task
from train_station import (ActionTokenizer, NUM_ACTIONS_CHUNK, PaddedCollatorForActionPrediction,
                           PurePromptBuilder, RLDSBatchTransform, STATS, normalize_proprio)
from prismatic.vla.constants import NUM_TOKENS


def main():
    cfg,model,head,projector,processor=load_policy(Path("drawer-student/checkpoint-480"),"T1","dual",False)
    task,_=get_task(0)
    spec=importlib.util.spec_from_file_location("native_finetune","/workspace/MergeVLA/vla-scripts/finetune.py")
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    action_tokenizer=ActionTokenizer(processor.tokenizer)
    transform=RLDSBatchTransform(action_tokenizer,processor.tokenizer,
                                 processor.image_processor.apply_transform,PurePromptBuilder,
                                 use_wrist_image=True,use_minivlm=True)
    collate=PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                                             processor.tokenizer.pad_token_id,padding_side="right")
    captured={}
    def capture_head(*inputs,**kwargs):
        result=head.predict_action(*inputs,**kwargs)
        captured["train"]=result[0].float().cpu().numpy()
        return result

    original_predict=model.predict_action
    def capture_deploy(*inputs,**kwargs):
        captured["eval_ids"]=kwargs["input_ids"][0].cpu()
        captured["eval_pixels"]=kwargs["pixel_values"].cpu()
        return original_predict(*inputs,**kwargs)
    model.predict_action=capture_deploy

    with open("path-audit.csv","x",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(("layout","seed","frame","phase","prompt_exact","raw_pixels_exact",
                      "deploy_jpeg_pixel_mae","train_raw_motion_mae","train_jpeg_motion_mae",
                      "raw_jpeg_motion_mae","teacher_closes","train_closes","raw_closes","jpeg_closes"))
        for layout in LAYOUTS:
            for example in sorted((Path("recovery-data")/layout).glob("seed-*.h5"))[:2]:
                with h5py.File(example,"r") as episode:
                    phases=episode["phase"][:]
                    close=int(np.flatnonzero(phases==2)[0])
                    for frame in (0,max(0,close-3),close,close+5,close+17,close+23):
                        if frame>=len(phases):
                            continue
                        state=episode["proprio"][frame].copy()
                        state[1]-=Y_CM[0]/100
                        front=episode["front"][frame]
                        wrist=episode["wrist"][frame]
                        labels=episode["action"][frame:frame+NUM_ACTIONS_CHUNK]
                        if len(labels)<NUM_ACTIONS_CHUNK:
                            labels=np.pad(labels,((0,NUM_ACTIONS_CHUNK-len(labels)),(0,0)),mode="edge")
                        labels[:,6]=(1-labels[:,6])/2
                        sample=dict(dataset_name="T1",action=labels.astype(np.float32),
                                    observation=dict(image_primary=[front],image_wrist=[wrist],
                                        proprio=normalize_proprio(state,STATS["proprio"]).astype(np.float32)),
                                    task={"language_instruction":task.language.encode()})
                        batch={k:v.cuda() if isinstance(v,torch.Tensor) else v
                               for k,v in collate([transform(sample)]).items()}
                        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                            native.run_forward_pass(model,SimpleNamespace(module=SimpleNamespace(predict_action=capture_head)),
                                projector,batch,action_tokenizer,0,True,True,False,head.num_task_tokens,
                                cfg=SimpleNamespace(phase="Inference"))
                            action_raw=np.array(ev.get_action(cfg,model,dict(full_image=front,wrist_image=wrist,state=state.copy()),
                                                               task.language,processor,head,projector,True))
                            prompt_eq=torch.equal(batch["input_ids"][0,:-NUM_TOKENS].cpu(),captured["eval_ids"])
                            pixels_eq=torch.equal(batch["pixel_values"].bfloat16().cpu(),captured["eval_pixels"])
                            raw_pixels=captured["eval_pixels"]
                            action_jpeg=np.array(ev.get_action(cfg,model,dict(
                                full_image=ev.resize_image_for_policy(front,224),
                                wrist_image=ev.resize_image_for_policy(wrist,224),state=state.copy()),
                                task.language,processor,head,projector,True))
                        trained=captured["train"]
                        motion=lambda before,after:float(np.mean(np.abs(before[...,:6]-after[...,:6])))
                        jpeg_pixel_mae=float((raw_pixels.float()-captured["eval_pixels"].float()).abs().mean().item())
                        row=(layout,int(episode.attrs["seed"]),frame,int(phases[frame]),int(prompt_eq),int(pixels_eq),
                             jpeg_pixel_mae,motion(trained,action_raw),motion(trained,action_jpeg),
                             motion(action_raw,action_jpeg),int(labels[0,6]<.5),int(trained[0,6]<.5),
                             int(action_raw[0,6]<.5),int(action_jpeg[0,6]<.5))
                        out.writerow(row)
                        stream.flush()
                        print(row,flush=True)


if __name__=="__main__":
    main()
