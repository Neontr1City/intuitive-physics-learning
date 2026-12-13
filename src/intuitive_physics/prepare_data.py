"""Prepare fixed validation/test data independently of training."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .data import prepare_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = prepare_dataset(load_config(args.config), args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
