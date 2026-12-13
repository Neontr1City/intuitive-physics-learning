"""Train and summarize a paired five-seed video comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from ..runs import snapshot_runtime, write_json
from . import history, train
from .report import SEEDS, summarize


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("switch", "history"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--models", nargs="+", choices=train.MODES)
    args = parser.parse_args(argv)
    switching = args.study == "switch"
    available = train.MODES if switching else history.HISTORY_MODES
    modes = args.models or available
    if not set(modes) <= set(available) or len(set(modes)) != len(modes):
        parser.error(f"Choose distinct models from {available}")
    if "gated_node" not in modes:
        parser.error("Include gated_node as the reference for paired comparisons")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    dest = root / "runs"
    dest.mkdir()
    write_json(
        root / "config.json",
        {
            **snapshot_runtime(root),
            "study": args.study,
            "models": modes,
            "seeds": list(SEEDS),
            "test_seed": 16001 if switching else 45101,
            "test_templates": 2400 if switching else 1400,
            "jobs": args.jobs,
        },
    )
    worker = train.worker if switching else history.worker
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(partial(worker, modes=modes, dest=dest), SEEDS))
    summarize(dest, root / "summary", args.study, modes)


if __name__ == "__main__":
    main()
