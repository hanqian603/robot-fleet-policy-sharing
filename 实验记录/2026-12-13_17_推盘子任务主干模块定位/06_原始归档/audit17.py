"""Independent CPU check of every Exp16 C element used by Exp17."""
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from merge16 import root, experts, prev, sha


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    old = root.parent/'exp16-backbone-20261212'
    design = json.loads((root/'results/design.json').read_text())
    weights = old/'results/weights.json'
    assert sha(weights) == design['weights16']
    sources = json.loads(weights.read_text())['sources']
    paths = [d/'model.safetensors' for d in experts]
    expected = [sources[str(p.relative_to(prev))] for p in paths]+[design['C']]
    paths.append(old/'weights/C.safetensors')
    assert [sha(p) for p in paths] == expected
    counts = {m:dict(keys=0,elements=0,mismatch=0,max_abs=0.) for m in design['modules']}
    with ExitStack() as stack:
        states = [stack.enter_context(safe_open(str(p),framework='pt',device='cpu')) for p in paths]
        keys = sorted(states[-1].keys())
        assert len(keys) == 982 and all(sorted(s.keys()) == keys for s in states)
        for k in keys:
            entry = counts[k.split('.')[0]]
            ts = [s.get_tensor(k).reshape(-1) for s in states]
            entry['keys'] += 1
            entry['elements'] += ts[-1].numel()
            for chunks in zip(*(t.split(1048576) for t in ts)):
                a,b,c,d,actual = chunks
                avg = ((a.float()+b.float()+c.float()+d.float())*.25).to(actual.dtype)
                if not torch.equal(avg,actual):
                    entry['mismatch'] += int((avg!=actual).sum())
                    entry['max_abs'] = max(entry['max_abs'],float((avg.float()-actual.float()).abs().max()))
    result = dict(hashes=expected,counts=counts,code=sha(Path(__file__)))
    (root/'results/mean_audit.json').write_text(json.dumps(result,indent=2))
    print(counts)
    assert all(row['mismatch']==0 for row in counts.values())


if __name__ == '__main__':
    main()
