"""Spot-check one modified matrix in each component against local FusionBench."""
from pathlib import Path
from contextlib import ExitStack
from collections import OrderedDict
import ast,json,torch
from merge16 import goal,experts,root,sha,dest,aq
from safetensors import safe_open

def native():
    fb=Path("/workspace/MergeVLA/fusion_bench/fusion_bench")
    paths=[fb/"utils/state_dict_arithmetic.py",fb/"method/tall_mask/utils.py"]
    funcs={"state_dict_sub","_validate_state_dict_same_keys","state_dict_mul","state_dict_diff_abs","state_dict_binary_mask","generate_task_masks"}
    scope=dict(torch=torch,tqdm=lambda x,**kwargs:x,OrderedDict=OrderedDict)
    for p in paths:
        nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in funcs]
        exec(compile("from __future__ import annotations\n"+"\n".join(map(ast.unparse,nodes)),str(p),"exec"),scope)
    assert funcs.issubset(scope)
    return scope["generate_task_masks"],{p.name:sha(p) for p in paths}

def main():
    fn,refs=native()
    summary={}
    with ExitStack() as stack:
        def state(p):
            return stack.enter_context(safe_open(str(p),framework="pt"))
        b,*es=[state(d/"model.safetensors") for d in [goal,*experts]]
        out={k:state(dest/f"{k}.safetensors") for k in ["C","D","E","F","G1","G2","G3","G4"]}
        for prefix in ["vision_backbone.","projector.","language_model.","action_queries."]:
            k=next(k for k in sorted(b.keys()) if k.startswith(prefix) and len(b.get_slice(k).get_shape())==2
                   and "embed_tokens" not in k and not torch.equal(b.get_tensor(k),es[0].get_tensor(k)))
            base=b.get_tensor(k).float()
            values=[e.get_tensor(k).float() for e in es]
            ds=[v-base for v in values]
            total=sum(ds)
            avg=sum(values)/4
            def equal(method,ref):
                x=out[method].get_tensor(k)
                assert torch.equal(x,ref.to(x)),(method,k,(x!=ref.to(x)).sum())
            equal("C",avg)
            equal("D",base+total)
            trimmed=[]
            for d in ds:
                a=d.abs()
                threshold=a.flatten().sort().values[max(1,int(a.numel()*0.8))-1]
                trimmed.append(d.masked_fill(a<threshold,0))
            vote=sum(trimmed).sign()
            keep=[(v.sign()==vote)&(v!=0) for v in trimmed]
            equal("E",base+sum(x*m for x,m in zip(trimmed,keep))/sum(keep).clamp_min(1))
            for i,d in enumerate(ds):
                mask=fn({k:total},{k:d},0.6)[k]
                equal(f"G{i+1}",avg if k==aq else base+total*mask)
            # Each DARE value must be attainable by some subset of the four deltas.
            f=out["F"].get_tensor(k)
            valid=torch.zeros_like(f,dtype=torch.bool)
            for bits in range(16):
                x=base+0.5*sum(d for j,d in enumerate(ds) if bits & (1<<j))
                valid|=f==x.to(f)
            assert valid.all()
            summary[k]=dict(numel=base.numel(),changed={n:int((v.get_tensor(k)!=base).sum()) for n,v in out.items()})
            print("PASS",k,base.numel())
    (root/"results/audit.json").write_text(json.dumps(dict(sources=refs,checks=summary),indent=2))

if __name__=="__main__":main()
