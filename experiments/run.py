"""Run experiment sweeps (results are cached in results/experiments/).

Usage:
    uv run python experiments/run.py                     # all experiments
    uv run python experiments/run.py separation noise    # selected experiments
    uv run python experiments/run.py --force separation  # ignore the cache
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from neuroclust.experiments import Experiment, run_experiment

CONFIG_DIR = Path(__file__).parent / "configs"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="experiment names (default: all)")
    parser.add_argument("--force", action="store_true", help="rerun even if cached")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel jobs (default: all cores)")
    args = parser.parse_args()

    paths = sorted(CONFIG_DIR.glob("*.yaml"))
    if args.names:
        paths = [CONFIG_DIR / f"{n}.yaml" for n in args.names]
    for path in paths:
        exp = Experiment.from_yaml(path)
        t0 = time.perf_counter()
        df = run_experiment(exp, n_jobs=args.jobs, force=args.force)
        print(
            f"{exp.name:28s} {len(df):5d} rows  {time.perf_counter() - t0:7.1f} s  | {exp.question}"
        )


if __name__ == "__main__":
    main()
