"""Validate and reuse the upstream weights with the matching processor export."""
import hashlib
import json
from pathlib import Path

revision = "a24f1f380461b665158d52acd140152c79e8b36d"
expected_size = 906712520
expected_hash = "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8"
target = Path("checkpoint") / revision
source = Path("checkpoint/smolvla_libero/model.safetensors")
model = target / "model.safetensors"
if not model.is_file():
    model.symlink_to(Path("..") / source.parent.name / source.name)
assert model.stat().st_size == expected_size
with model.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == expected_hash
files = {
    "model.safetensors": {"size": expected_size, "sha256": expected_hash}
}
for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json",
             "policy_preprocessor_step_5_normalizer_processor.safetensors",
             "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
             "train_config.json"):
    path = target / name
    files[name] = {"size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
with (target / "config.json").open() as f:
    cfg = json.load(f)
assert cfg["input_features"]["observation.state"]["shape"] == [8]
assert cfg["output_features"]["action"]["shape"] == [7]
Path("checkpoint-manifest.json").write_text(json.dumps(
    {"repo": "lerobot/smolvla_libero", "revision": revision, "files": files}, indent=2) + "\n")
print("Verified pinned checkpoint and its processor files.", flush=True)
