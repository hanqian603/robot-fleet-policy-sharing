"""Check single-task qualification without counting reference or development runs."""
import argparse
import csv
from pathlib import Path

LAYOUTS = ("moving_table", "fixed_table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tasks", type=int, nargs="+", choices=range(1, 5), default=range(1, 5))
    parser.add_argument("--seed-start", type=int, default=61000)
    parser.add_argument("--minimum-successes", type=int, default=20, choices=range(1, 21))
    args = parser.parse_args()
    expected = set(range(args.seed_start, args.seed_start + 20))
    all_pass = True
    for task in args.tasks:
        for layout in LAYOUTS:
            path = args.directory / f"T{task}-{layout}.csv"
            with path.open(newline="") as source:
                rows = list(csv.DictReader(source))
            assert len(rows) == 20 and {int(r["reset_seed"]) for r in rows} == expected, path
            assert all(int(r["task"]) == task == int(r["station"]) and r["layout"] == layout
                       and r["mode"] == "specialist" and r["state_index"] == ""
                       and r["success"] in ("0", "1") and 1 <= int(r["steps"]) <= 300 for r in rows), path
            digests = {r["rendered_state_sha256"] for r in rows}
            assert len(digests) == 20 and all(len(value) == 64 for value in digests), path
            successes = sum(int(r["success"]) for r in rows)
            passed = successes >= args.minimum_successes
            print(f"T{task} {layout}: {successes}/20 {'PASS' if passed else 'FAIL'}")
            all_pass &= passed
    raise SystemExit(0 if all_pass else 2)


if __name__ == "__main__":
    main()
