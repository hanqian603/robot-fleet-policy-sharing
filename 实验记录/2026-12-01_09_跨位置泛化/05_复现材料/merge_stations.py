"""Reuse the official MergeVLA merge with four freshly trained task checkpoints."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from shutil import copy2

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from experiments.robot.libero import run_libero_eval as ev
from model_merging import mergy

TASKS = ("T1", "T2", "T3", "T4")
BASE = Path("checkpoint-links/Pretrained-VLM").resolve()


def native_merge(inputs, destination, camera):
    aliases = ["spatial", "object", "goal", "10"]
    # The entry point uses "spatial" for key discovery. The aliases never reach evaluation.
    mergy.tasks = dict(zip(aliases, TASKS))
    mergy.ckptsprosigmoid = dict(zip(aliases, map(str, inputs)))
    original_merge = mergy.merge

    def station_config(pretrained_checkpoint, task_suite_name="T1"):
        cfg = ev.GenerateConfig(pretrained_checkpoint=pretrained_checkpoint,
                                task_suite_name="libero_goal", num_images_in_input=2 if camera=="dual" else 1)
        cfg.expert_name = task_suite_name
        return cfg

    mergy.GenerateConfig = station_config
    mergy.load_vlm_from_vla = lambda: ev.get_model(station_config(str(BASE)))
    mergy.TaskSuite = type("StationTask", (), {"__new__":lambda _, key: str(key),
                                             "has":staticmethod(lambda key: key in TASKS)})
    native_identity = mergy.get_identity_keys
    cache = destination/"identity-cache"
    cache.mkdir(parents=True)
    mergy.get_identity_keys = lambda _, __, models: native_identity(str(cache),camera,models)
    original_merge(aliases,["TATallMask","weighted_average"],save_dir=str(destination))


def mean_tensors(values):
    if not values[0].is_floating_point():
        assert all(torch.equal(values[0],item) for item in values[1:])
        return values[0]
    total = values[0].float().clone()
    for value in values[1:]:
        total.add_(value.float())
    return total.div_(len(values)).to(values[0].dtype)


def parameter_average(inputs, destination):
    output=destination/"mean"
    output.mkdir(parents=True)
    for name in ("config.json","generation_config.json","preprocessor_config.json",
                 "tokenizer_config.json","special_tokens_map.json","tokenizer.json",
                 "added_tokens.json","vocab.json","merges.txt"):
        copy2(inputs[0]/name,output/name)
    with ExitStack() as stack:
        files=[stack.enter_context(safe_open(path/"model.safetensors",framework="pt")) for path in inputs]
        keys=files[0].keys()
        assert all(f.keys()==keys for f in files)
        shared={k:mean_tensors([f.get_tensor(k) for f in files]) for k in keys}
        save_file(shared,output/"model.safetensors",metadata={"format":"pt"})
    for filename in ("action_head--checkpoint.pt","proprio_projector--checkpoint.pt"):
        weights=[torch.load(path/filename,weights_only=True,map_location="cpu") for path in inputs]
        assert all(w.keys()==weights[0].keys() for w in weights)
        torch.save({key:mean_tensors([w[key] for w in weights]) for key in weights[0]},output/filename)
    stats={}
    for path in inputs:
        stats.update(json.loads((path/"dataset_statistics.json").read_text()))
    (output/"dataset_statistics.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("camera",choices=["dual","wrist"])
    p.add_argument("kind",choices=["native","mean"])
    p.add_argument("--experts",default="experts")
    p.add_argument("--output",default="fusion")
    a=p.parse_args()
    inputs=[(Path(a.experts)/a.camera/t).resolve() for t in TASKS]
    output=(Path(a.output)/a.camera).resolve()
    required = ("config.json", "model.safetensors", "action_head--checkpoint.pt",
                "proprio_projector--checkpoint.pt", "dataset_statistics.json")
    for path in inputs:
        for filename in required:
            if not (path / filename).is_file():
                p.error(f"Missing checkpoint file: {path / filename}")
    if a.kind=="native":
        native_merge(inputs,output,a.camera)
    else:
        parameter_average(inputs,output)
