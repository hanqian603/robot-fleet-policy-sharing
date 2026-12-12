"""Measure the last native T4 model on its failed fixed-table development seeds."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "home-acceptance-v6"))
from trace_adapted_bottle import get_task, openvla_utils, public_policy, trace


def main():
    openvla_utils.update_auto_map = lambda _: None
    openvla_utils.check_model_logic_mismatch = lambda _: None
    previous = ROOT / "home-acceptance-v6/T4/native-lora"
    report = json.loads((previous / "model/T4/training.json").read_text())
    policy = public_policy(Path(report["selected_checkpoint"]), "T4", 8)
    task, _ = get_task(3)
    output = Path(__file__).resolve().parent / "T4/development-failures"
    output.mkdir()
    with (previous / "development-65440/T4-fixed_table.csv").open(newline="") as source:
        failures = [r for r in csv.DictReader(source) if r["success"] == "0"]
    for row in failures:
        seed = int(row["reset_seed"])
        assert 65440 <= seed < 65460
        details = trace(policy, task, output / f"seed-{seed}.csv", seed=seed)
        assert details["initial_sha256"] == row["rendered_state_sha256"]
        print(json.dumps({"seed": seed, **details}), flush=True)


if __name__ == "__main__":
    main()
