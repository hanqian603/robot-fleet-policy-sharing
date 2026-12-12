"""Validate the task-specific action tensors and statistics in the native merge."""
import json
import re
from pathlib import Path

import torch


root = Path(".")
fusion, = (root / "fusion" / "dual").glob("merged_*")
keys = {"T1", "T2", "T3", "T4"}
mapping = torch.load(fusion / "task2idx.pt", map_location="cpu", weights_only=True)
assert set(mapping) == keys and set(mapping.values()) == set(range(4)), mapping
merged_stats = json.loads((fusion / "dataset_statistics.json").read_text())
assert set(merged_stats) == keys
pattern = r"^([\w.]+) \[(T[1-4])\] -> ([\w.]+)$"
entries = re.findall(pattern, (root / "merge-native.log").read_text(), re.MULTILINE)


def load_head(path):
    return torch.load(str(path / "action_head--checkpoint.pt"),
                      map_location="cpu", weights_only=True, mmap=True)


merged = load_head(fusion)
for task in sorted(keys):
    independent_path = root / "experts" / "dual" / task
    reference = load_head(independent_path)
    stats = json.loads((independent_path / "dataset_statistics.json").read_text())
    assert merged_stats[task] == stats[task], task
    # Router tensors use an SVD transform. Action tensors are direct copies.
    copies = [(src, dst) for src, key, dst in entries if key == task and ".experts." in dst]
    assert copies and len(copies) == len(set(copies)), task
    assert all(f".experts.{mapping[task]}." in dst for _, dst in copies), task
    for src, dst in copies:
        assert torch.equal(reference[src].to(merged[dst].dtype), merged[dst]), (task, src, dst)
    print(task, "expert index", mapping[task], "copied action tensors", len(copies),
          "normalization matches")
