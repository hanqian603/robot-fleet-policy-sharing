"""Fuse the heads of specialists that share the same complete VLM checkpoint."""
import argparse
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
import sys

from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from merge_stations import native_merge, mergy


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_export(source, exported):
    with safe_open(source, framework="pt") as expected, safe_open(exported, framework="pt") as actual:
        if expected.keys() != actual.keys():
            raise ValueError("The fusion export has different backbone tensor keys")
        for key in expected.keys():
            if not torch.equal(expected.get_tensor(key), actual.get_tensor(key)):
                raise ValueError(f"The fusion export changed shared parameter {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=Path, required=True, help="Folder containing T1 to T4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [(args.experts / f"T{number}").resolve(strict=True) for number in range(1, 5)]
    backbones = [path / "model.safetensors" for path in sources]
    if len({digest(path) for path in backbones}) != 1:
        raise ValueError("Shared-backbone merging requires four identical VLM weights")
    original = mergy.merge_module

    def shared_module(model_dict, module_name, *positional, **named):
        if module_name in {"vlm_noAQ", "AQ"}:
            print(f"Retaining exact common weights for {module_name}", flush=True)
            return next(iter(model_dict.values())), None
        return original(model_dict, module_name, *positional, **named)

    output = args.output.resolve() / "dual"
    try:
        mergy.merge_module = shared_module
        native_merge(sources, output, "dual")
    finally:
        mergy.merge_module = original
    exported, = output.glob("merged_*")
    verify_export(backbones[0], exported / "model.safetensors")
    mapping = torch.load(exported / "task2idx.pt", weights_only=True, map_location="cpu")
    if not isinstance(mapping, Mapping) or dict(mapping) != {f"T{i}": i - 1 for i in range(1, 5)}:
        raise ValueError("The fusion export does not contain the four expected modules")
    if (exported / "tall_masks.pt").exists():
        raise ValueError("The fusion export unexpectedly contains backbone delta masks")
    print(f"Verified exact common backbone and four task modules in {exported}", flush=True)


if __name__ == "__main__":
    main()
