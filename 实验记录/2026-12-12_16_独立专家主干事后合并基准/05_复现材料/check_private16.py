"""Reproduce the H adapter lifecycle and compare every active tensor to disk."""
import json,shutil
import torch
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file
import exp14_c_multiview_serving as c
from merge16 import experts,goal,root,prev,sha
from evaluate16 import install

def run():
    staged=root/"goal_check"
    if not staged.exists():
        shutil.copytree(goal,staged,symlinks=True,ignore=shutil.ignore_patterns("*.back.*","__pycache__"))
    _,model,_,_,_=c.public_policy(staged,"libero_goal",horizon=8,center_crop=True)
    manifest=json.loads((root/"results/weights.json").read_text())["sources"]
    src=goal/"model.safetensors"
    assert sha(src)==manifest[str(src.relative_to(prev))]
    sd=load_file(str(src))
    sd.setdefault("language_model.lm_head.weight",sd["language_model.model.embed_tokens.weight"])
    result=[]
    for i,d in enumerate(experts,1):
        install(model,sd)
        assert not any("lora_" in k for k in model.state_dict())
        stale=hasattr(model,"peft_config")
        p=d/"selected-adapter"
        w=p/"adapter_model.safetensors"
        assert sha(w)==manifest[str(w.relative_to(prev))]
        with torch.no_grad():
            model.action_queries.weight.copy_(torch.load(d/"action_queries.pt",map_location="cpu",weights_only=True))
        wrapper=PeftModel.from_pretrained(model,str(p),is_trainable=False).eval()
        current=get_peft_model_state_dict(wrapper,save_embedding_layers=False)
        ref=load_file(str(w))
        # PEFT also serializes a copy of the base language output embedding.
        head="base_model.model.language_model.lm_head.base_layer.weight"
        current[head]=wrapper.state_dict()[head]
        assert set(current)==set(ref),(set(current)-set(ref),set(ref)-set(current))
        assert len(current)==767
        for k,r in ref.items():assert torch.equal(current[k],r.to(current[k])),k
        layers=[m for m in model.modules() if hasattr(m,"lora_A")]
        assert len(layers)==383
        assert all(list(m.lora_A)==["default"] and m.active_adapters==["default"] and not m.disable_adapters for m in layers)
        assert wrapper.unload() is model
        assert not any("lora_" in k for k in model.state_dict())
        install(model,sd)
        result.append(dict(task=i,config_present=stale,active_adapters_per_layer=1,layers=len(layers),matched_tensors=len(current),restored=True))
        print("PASS",result[-1])
        del current,ref,layers,wrapper
        if i==2 and hasattr(model,"peft_config"):delattr(model,"peft_config")
    (root/"results/private_check.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":run()
