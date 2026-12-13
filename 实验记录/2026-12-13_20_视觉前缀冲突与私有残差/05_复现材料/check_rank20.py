"""Sanity check on real prefix tensor shapes, external to the evaluation loop."""
import torch
from safetensors.torch import load_file
from merge16 import experts,root
import run20 as run


class Modules:
    def __init__(self,mean):
        self.layers = {}
        for k,v in mean.items():
            if not run.is_prefix(k) or not k.endswith('.weight') or v.ndim<2:
                continue
            layer = (torch.nn.Linear(v.shape[1],v.shape[0],bias=False) if v.ndim==2 else
                     torch.nn.Conv2d(v.shape[1],v.shape[0],v.shape[2:],stride=v.shape[2:],bias=False))
            self.layers[k[:-7]] = layer.cuda().bfloat16()
    def get_submodule(self,key):
        return self.layers[key]


def main():
    run.torch = torch
    mean = load_file(str(root.parent/'exp16-backbone-20261212/weights/C.safetensors'))
    states = [load_file(str(p/'model.safetensors')) for p in experts]
    model = Modules(mean)
    print(run.attach_rank8([(None,model)]*4,states,mean))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        n = 0
        for layer in model.layers.values():
            if not layer._forward_hooks:
                continue
            n += 1
            shape = (4,10,layer.in_features) if isinstance(layer,torch.nn.Linear) else (4,3,224,224)
            x = torch.randn(shape,device='cuda',dtype=torch.bfloat16)
            run.route[:] = [0,1,2,3]
            out = layer(x)
            assert out.isfinite().all()
            run.route[:] = [1,3]
            y = layer(x[1::2])
            assert y.shape==out[1::2].shape and y.isfinite().all()
            torch.testing.assert_close(y.float(),out[1::2].float(),atol=.025,rtol=.02)
        assert n==138
    print('PASS',n)


if __name__=='__main__':
    main()
