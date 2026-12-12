"""Measure exact parameter sharing across four checkpoint backbones and action heads."""
import argparse
from contextlib import ExitStack
from itertools import combinations
import json
from pathlib import Path

from safetensors import safe_open
import torch


TASKS = ("T1", "T2", "T3", "T4")
PAIRS = list(combinations(TASKS, 2))


def measure(states, keys):
    total = 0
    shared = 0
    identical_tensors = 0
    pairwise = dict.fromkeys(PAIRS, 0)
    for name in keys:
        tensors = {task: read(name) for task, read in states.items()}
        first = tensors[TASKS[0]]
        if any(t.shape != first.shape or t.dtype != first.dtype for t in tensors.values()):
            raise ValueError(f"Checkpoints disagree on the representation of {name}")
        if not first.is_floating_point():
            continue
        total += first.numel()
        all_equal = torch.ones(first.shape, dtype=torch.bool)
        for one, two in PAIRS:
            equal = tensors[one].eq(tensors[two])
            pairwise[one, two] += int(equal.sum())
            if one == TASKS[0]:
                all_equal &= equal
        common = int(all_equal.sum())
        shared += common
        identical_tensors += int(common == first.numel())
    if not total:
        raise ValueError("No floating-point parameters found")
    return dict(parameters=total, equal_across_all=shared, shared_fraction=shared / total,
                entirely_equal_tensors=identical_tensors,
                equal_by_pair={"-".join(pair): count for pair, count in pairwise.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--qualified", type=Path, help="Frozen qualification manifest")
    sources.add_argument("--experts", type=Path, help="Directory of exported T1 through T4 checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.qualified:
        receipt = json.loads(args.qualified.read_text())
        folders = {task: Path(receipt[task]["checkpoint"]) for task in TASKS}
    else:
        folders = {task: args.experts / task for task in TASKS}
    with ExitStack() as stack:
        models = {task: stack.enter_context(safe_open(folder / "model.safetensors", framework="pt"))
                  for task, folder in folders.items()}
        keys = models[TASKS[0]].keys()
        if any(model.keys() != keys for model in models.values()):
            raise ValueError("Backbones do not have the same tensor keys")
        backbone = measure({task: model.get_tensor for task, model in models.items()}, keys)
    heads = {task: torch.load(folder / "action_head--checkpoint.pt", weights_only=True, map_location="cpu")
             for task, folder in folders.items()}
    keys = heads[TASKS[0]].keys()
    if any(head.keys() != keys for head in heads.values()):
        raise ValueError("Action heads do not have the same tensor keys")
    action_head = measure({task: head.__getitem__ for task, head in heads.items()}, keys)
    result = dict(checkpoints={task: str(folder.resolve()) for task, folder in folders.items()},
                  backbone=backbone, action_head=action_head)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
