"""Freeze the qualified model selection and stage isolated checkpoint directories."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


TASKS = ("T1", "T2", "T3", "T4")
LAYOUTS = ("moving_table", "fixed_table")
PRIOR = Path("/workspace/outputs/four-stations-retrained-20261201")
VLM_DIR = Path("checkpoint-links/Pretrained-VLM")
HEADS = {"action_head--checkpoint.pt", "proprio_projector--checkpoint.pt"}
TOKENIZER = {"config.json", "generation_config.json", "preprocessor_config.json",
             "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json",
             "added_tokens.json", "vocab.json", "merges.txt"}
EXPERT_FILES = HEADS | {"model.safetensors", "config.json", "dataset_statistics.json"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def qualified_models(receipt):
    selection = read_json(receipt)
    if not isinstance(selection, dict) or set(selection) != set(TASKS):
        raise ValueError("Expected gate passes for T1 through T4")
    for task, row in selection.items():
        if not isinstance(row, dict) or any(type(row.get(layout)) is not int or
                                            not 18 <= row[layout] <= 20 for layout in LAYOUTS):
            raise ValueError(f"{task} must pass both layouts at 18/20 or better")
        if type(row.get("gate_seed_start")) is not int or row["gate_seed_start"] < 0:
            raise ValueError(f"{task} has no valid qualification seed batch")
        if not Path(row["checkpoint"]).is_absolute():
            raise ValueError(f"{task} has no absolute qualified checkpoint path")
    return selection


def checkpoint(source, task=None, mean_template=False):
    directory = source.resolve(strict=True)
    weights, copies = {}, {}
    for path in sorted(directory.iterdir()):
        if ".back." in path.name or ".failed" in path.name or path.is_dir():
            continue
        if path.name in HEADS or path.suffix in {".safetensors", ".bin"}:
            target = path.resolve(strict=True)
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"Missing weight data at {path}")
            weights[path.name] = {"path": str(target), "sha256": digest(target)}
        elif path.suffix in {".json", ".txt", ".py", ".model", ".tiktoken"}:
            copies[path.name] = digest(path)
    required = EXPERT_FILES if task else {"config.json"}
    if mean_template:
        required = required | TOKENIZER
    missing = required - (weights.keys() | copies.keys())
    if missing or not weights.keys() - HEADS:
        raise ValueError(f"Incomplete checkpoint {source}: missing {sorted(missing) or ['VLM weights']}")
    if task and task not in read_json(directory / "dataset_statistics.json"):
        raise ValueError(f"Missing normalization statistics for {task} in {source}")
    return dict(source=str(source.absolute()), resolved=str(directory), weights=weights, copied_sha256=copies)


def stage(folder, models, files):
    receipt = dict(checkpoints=models, files={path.name: digest(path) for path in files})
    receipt_name = "checkpoint-sources.json"
    if folder.exists() or folder.is_symlink():
        if folder.is_symlink() or read_json(folder / receipt_name) != receipt:
            raise ValueError(f"Checkpoint, gate, or seed inputs differ from the recorded run in {folder}")
        for path in files:
            if (folder / path.name).is_symlink() or digest(folder / path.name) != receipt["files"][path.name]:
                raise ValueError(f"Staged run file changed: {folder / path.name}")
        for relative, data in models.items():
            directory = folder / relative
            for name, weight in data["weights"].items():
                link = directory / name
                if not link.is_symlink() or link.resolve(strict=True) != Path(weight["path"]):
                    raise ValueError(f"Staged weight link changed: {link}")
            for name in data["copied_sha256"]:
                path = directory / name
                if path.is_symlink() or not path.is_file() or path.resolve() != path.absolute():
                    raise ValueError(f"Staged config or metadata is missing or linked: {path}")
        print(f"Verified existing checkpoint inputs in {folder}")
        return

    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{folder.name}-", dir=folder.parent) as scratch:
        pending = Path(scratch) / "complete"
        pending.mkdir()
        for relative, data in models.items():
            directory = pending / relative
            directory.mkdir(parents=True)
            for name, weight in data["weights"].items():
                (directory / name).symlink_to(weight["path"])
            for name, expected in data["copied_sha256"].items():
                copyfile(Path(data["resolved"]) / name, directory / name)
                if digest(directory / name) != expected:
                    raise ValueError(f"Source file changed while staging: {data['source']}/{name}")
        for path in files:
            copyfile(path, pending / path.name)
            if digest(pending / path.name) != receipt["files"][path.name]:
                raise ValueError(f"Run file changed while staging: {path}")
        (pending / receipt_name).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        pending.rename(folder)
    print(f"Staged checkpoint inputs in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualified", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-manifest", type=Path, default=Path("cross_station_seeds.json"))
    parser.add_argument("--goal-base", type=Path, default=PRIOR / "goal-base" / VLM_DIR)
    parser.add_argument("--original-base", type=Path, default=PRIOR / VLM_DIR)
    parser.add_argument("--multistation", type=Path, help="Explicit root of matching nine-station-trained T1–T4 exports")
    args = parser.parse_args()
    try:
        selection = qualified_models(args.qualified)
        experts = {task: checkpoint(Path(selection[task]["checkpoint"]), task, task == "T1") for task in TASKS}
        for task, model in experts.items():
            digests = {name: weight["sha256"] for name, weight in model["weights"].items()}
            digests.update(model["copied_sha256"])
            for name, expected in selection[task].get("sha256", {}).items():
                if digests.get(name) != expected:
                    raise ValueError(f"{task} {name} differs from its frozen qualification hash")
        models = {f"experts/dual/{task}": data for task, data in experts.items()}
        models[f"goal/{VLM_DIR}"] = checkpoint(args.goal_base)
        models[f"original/{VLM_DIR}"] = checkpoint(args.original_base)

        if args.multistation:
            multi = {task: checkpoint(args.multistation / task, task) for task in TASKS}
            source_hashes = {data["weights"]["model.safetensors"]["sha256"] for data in experts.values()}
            for task, data in multi.items():
                if data["weights"]["model.safetensors"]["sha256"] in source_hashes:
                    raise ValueError(f"Multistation {task} reuses a qualified specialist backbone")
        stage(args.output.absolute() / "inputs", models, (args.qualified, args.seed_manifest))
        if args.multistation:
            stage(args.output.absolute() / "multistation-inputs", multi, ())
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Staging failed: {exc}\n")


if __name__ == "__main__":
    main()
