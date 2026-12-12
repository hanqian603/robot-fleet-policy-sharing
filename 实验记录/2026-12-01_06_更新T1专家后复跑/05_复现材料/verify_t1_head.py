"""Check the task-specific tensors copied into the native MergeVLA action head."""

import argparse
import re
from pathlib import Path

import torch


HEAD = "action_head--checkpoint.pt"


def run(root, prior_root):
    fusion = next((root / "fusion" / "dual").glob("merged_*"))
    mapping = torch.load(fusion / "task2idx.pt", map_location="cpu", weights_only=True)
    assert set(mapping) == {"T1", "T2", "T3", "T4"}, mapping
    assert len(set(mapping.values())) == 4, mapping

    pattern = r"^([\w.]+) \[T1\] -> ([\w.]+)$"
    t1_index = mapping["T1"]
    logged = re.findall(pattern, (root / "merge-native.log").read_text(), re.MULTILINE)
    # Router projections are derived by SVD and have no exact source tensor.
    transfers = [(src, dst) for src, dst in logged if ".experts." in dst]
    assert transfers and len(set(transfers)) == len(transfers)
    assert all(f".experts.{t1_index}." in dst for _, dst in transfers)

    def load_head(path):
        return torch.load(str(path / HEAD), map_location="cpu", weights_only=True, mmap=True)

    updated = load_head(root / "experts" / "dual" / "T1")
    prior = load_head(prior_root / "experts" / "dual" / "T1")
    merged = load_head(fusion)
    old_differences = 0
    for src, dst in transfers:
        reference = updated[src].to(dtype=merged[dst].dtype)
        assert torch.equal(merged[dst], reference), (src, dst)
        old_differences += not torch.equal(prior[src].to(dtype=reference.dtype), reference)
    assert old_differences, "No differences from the previous T1 in the copied tensors"

    print(f"Task selector mapping: {mapping}")
    print(f"Native T1 copied action-head tensors matching updated T1: {len(transfers)}/{len(transfers)}")
    print(f"Copied tensors different from previous T1: {old_differences}/{len(transfers)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior_root", type=Path)
    args = parser.parse_args()
    run(args.root, args.prior_root)
