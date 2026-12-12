"""Try native-style full demonstrations with the existing matched LoRA trainer."""
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(__file__).resolve().parent / "T4"
sys.path[:0] = [str(ROOT / "home-acceptance"), str(ROOT / "home-acceptance-v5")]

from run_home_acceptance import holdout, json_record
from train_t4_full import can_qualify


def main():
    output = STAGE / "native-lora"
    output.mkdir()
    source = ROOT / "home-acceptance-v5/T4/data"
    replays = sorted((STAGE / "native-replays/fixed_table/T4").glob("replay-*.h5"))
    if len(replays) < 12:
        raise RuntimeError(f"Only {len(replays)} full native-style replay demonstrations")
    moving = list((source / "moving_table/T4").glob("*.h5"))
    fixed = list((source / "fixed_table/T4").glob("goal-*.h5"))
    assert len(moving) == 40 and len(fixed) == 8
    for layout, selected in (("moving_table", moving), ("fixed_table", fixed + replays)):
        dest = output / f"data/{layout}/T4"
        dest.mkdir(parents=True)
        for path in sorted(selected):
            (dest / path.name).symlink_to(path.resolve())
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--train-child", "4", str(output / "model"),
               "--base", str(ROOT / "repaired-experts/T4"), "--base-key", "T4", "--data", str(output / "data"),
               "--updates", "480", "--interval", "120", "--lr-scale", ".55", "--match-vision-preprocess",
               "--dev-seeds", *map(str, range(65440, 65446))]
    subprocess.run(command, cwd=ROOT, check=True)
    trained = json.loads((output / "model/T4/training.json").read_text())
    receipt = {"task": 4, "status": "screen_below_gate", "selected": trained["selected"]["layout_counts"]}
    if can_qualify(trained["selected"]["details"]):
        checkpoint = Path(trained["selected_checkpoint"])
        development = output / "development-65440"
        subprocess.run(["bash", str(ROOT / "python-env.sh"), "qualify_experts.py", "specialist", str(development),
                        "--checkpoint", str(checkpoint.parent), "--tasks", "4", "--seeds",
                        *map(str, range(65440, 65460))], cwd=ROOT, check=True)
        result = subprocess.run(["bash", str(ROOT / "python-env.sh"), "check_specialist_gate.py", str(development),
                                 "--tasks", "4", "--seed-start", "65440", "--minimum-successes", "18"], cwd=ROOT)
        if result.returncode == 0:
            receipt["holdout"] = holdout(output, 4, checkpoint, 67340)
            receipt["status"] = receipt["holdout"]["status"]
        elif result.returncode == 2:
            receipt["status"] = "development_below_gate"
        else:
            result.check_returncode()
    json_record(output / "outcome.json", receipt)


if __name__ == "__main__":
    if "--train-child" in sys.argv:
        import adapt_home_expert as trainer

        sys.argv.remove("--train-child")
        trainer.DEVELOPMENT_SEEDS = {4: range(65440, 65446)}
        trainer.COLLECTION_SEEDS += (range(67000, 67048),)
        trainer.main()
    else:
        main()
