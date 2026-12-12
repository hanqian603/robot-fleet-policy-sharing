"""Pure checkpoint transform. No simulator, forward pass, gradients or dataset."""
import hashlib,json,time
from contextlib import ExitStack
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

root=Path(__file__).resolve().parent
prev=root.parent/"exp14-viewpoint-20261209"
goal=prev/"staged_base/goal"
experts=[prev/"models"/f"fullft_T{i}_V{i}" for i in range(1,5)]
dest=root/"weights"
aq="action_queries.weight"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**22),b""): h.update(block)
    return h.hexdigest()

def transforms(k,base,values,rng):
    b=base.float()
    delta=values.float()-b
    total=delta.sum(0)
    mean=values.float().mean(0)
    yield "C",mean
    yield "D",b+total
    # TIES, per tensor. A tie in sign election abstains.
    mag=delta.abs()
    cutoff=mag.flatten(1).kthvalue(max(1,int(0.8*b.numel())),dim=1).values
    trimmed=delta*(mag>=cutoff.reshape(4,*([1]*b.ndim)))
    sign=trimmed.sum(0).sign()
    agree=(trimmed*sign)>0
    yield "E",b+(trimmed*agree).sum(0)/agree.sum(0).clamp_min(1)
    del mag,trimmed,agree,sign
    keep=torch.rand(delta.shape,device=b.device,generator=rng)>=0.5
    yield "F",b+2*(delta*keep).mean(0)
    for i,d in enumerate(delta):
        mask=d.abs()>0.6*(total-d).abs()
        yield f"G{i+1}",mean if k==aq else b+total*mask

@torch.no_grad()
def main():
    t=time.monotonic()
    dest.mkdir(exist_ok=True)
    lock=root/"results/weights.json"
    assert not lock.exists()
    rng=torch.Generator(device="cuda").manual_seed(160016)
    out={m:{} for m in ("C","D","E","F","G1","G2","G3","G4")}
    sources=[d/"model.safetensors" for d in [goal,*experts]]
    other=[d/q for d in experts for q in ("action_queries.pt","selected-adapter/adapter_model.safetensors","selected-adapter/adapter_config.json","action_head--checkpoint.pt","proprio_projector--checkpoint.pt","dataset_statistics.json")]
    manifest={"sources":{},"outputs":{},"torch":torch.__version__,"gpu":torch.cuda.get_device_name(),"protocol":sha(root/"protocol.txt"),"code":sha(Path(__file__))}
    for p in sources+other:
        manifest["sources"][str(p.relative_to(prev))]=sha(p)
        print("HASH",p.name,round(time.monotonic()-t))
    counts={}
    with ExitStack() as stack:
        states=[stack.enter_context(safe_open(str(p),framework="pt")) for p in sources]
        keys=sorted(states[0].keys())
        assert all(sorted(st.keys())==keys for st in states) and aq in keys
        for n,k in enumerate(keys):
            ts=[st.get_tensor(k).cuda() for st in states]
            b=ts[0]
            assert all(v.shape==b.shape and v.dtype==b.dtype for v in ts)
            changed=[not torch.equal(v,b) for v in ts[1:]]
            group=k.split(".")[0]
            entry=counts.setdefault(group,[0]*5)
            for i,c in enumerate([True,*changed]):entry[i]+=int(c)
            if any(changed):
                assert b.is_floating_point()
                if k==aq:
                    for d,q in zip(experts,ts[1:]):
                        assert torch.equal(torch.load(d/"action_queries.pt",map_location="cpu",weights_only=True).to(q),q)
                for method,y in transforms(k,b,torch.stack(ts[1:]),rng):
                    new=y.to(b.dtype)
                    assert torch.isfinite(new).all()
                    out[method][k]=new.contiguous().cpu()
                del y,new
            else:
                cpu=b.cpu()
                for sd in out.values():sd[k]=cpu
            if n%100==0:print("MERGE",n,len(keys),round(time.monotonic()-t))
    manifest["total_and_changed_keys"]=counts
    print(counts)
    for name in list(out):
        p=dest/f"{name}.safetensors"
        save_file(out.pop(name),str(p))
        manifest["outputs"][name]=sha(p)
        print("SAVED",name,round(time.monotonic()-t))
    lock.write_text(json.dumps(manifest,indent=2))
    print("LOCKED",sha(lock))
if __name__=="__main__":main()
