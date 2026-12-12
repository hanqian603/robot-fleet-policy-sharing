"""Exercise each task module of a new MergeVLA checkpoint on development scenes."""
import argparse
import csv
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import eval_stations as evaluator
from cross_station_eval import load_dual_policy
from qualify_experts import run
from stations import LAYOUTS, Station, Y_CM, get_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    base = args.base.resolve(strict=True)
    partial = args.out.with_suffix(".partial.csv")
    with partial.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "layout", "offset_cm", "reset_seed", "initial_state_sha256",
                         "success", "steps"))
        for idx, y in enumerate(Y_CM):
            key = f"T{idx + 1}"
            seed = 78100 + idx
            task, _ = get_task(idx)
            policy = load_dual_policy(evaluator.ev, torch, checkpoint, base, key, True)
            for layout in LAYOUTS:
                env = Station(task, layout, y, 224)
                states = []
                try:
                    evaluator.ev.set_seed_everywhere(seed)
                    success, steps, _ = run(env, idx, task, None, seed, policy, "specialist",
                                            False, record_initial=states)
                finally:
                    env.close()
                row = key, layout, y, seed, states[0], int(success), steps
                writer.writerow(row)
                stream.flush()
                print(*row, flush=True)
            del policy
            torch.cuda.empty_cache()
    partial.rename(args.out)


if __name__ == "__main__":
    main()
