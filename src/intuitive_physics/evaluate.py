"""Re-evaluate saved checkpoints on a fixed dataset without training."""

import argparse
import time
from pathlib import Path

import torch

from .data import data_fingerprint, load_dataset_bundle
from .experiment import evaluate, initialize_test_report, plot_results
from .models import MODEL_KINDS
from .runs import (
    load_checkpoint,
    load_training_run,
    parse_run_key,
    snapshot_runtime,
    write_json,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--models", nargs="+", choices=MODEL_KINDS)
    args = parser.parse_args(argv)
    source_config, runs, checkpoints = load_training_run(
        args.run_dir, models=args.models, seeds=args.seeds
    )
    identities = [parse_run_key(key) for key in runs]
    _, test, manifest = load_dataset_bundle(args.data_dir)
    purpose = source_config.get("purpose", "unspecified")
    if manifest["purpose"] == "engineering":
        purpose = "engineering"
    torch.set_num_threads(source_config.get("threads", 2))
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    config = (
        source_config
        | snapshot_runtime(args.output)
        | {
            "run_mode": "evaluation",
            "purpose": purpose,
            "output": str(args.output.resolve()),
            "data_dir": str(args.data_dir.resolve()),
            "models": sorted({m for m, _ in identities}),
            "seeds": sorted({s for _, s in identities}),
            "training_source": {
                "run_dir": str(args.run_dir.resolve()),
                "config": source_config,
            },
            "checkpoint_sources": checkpoints,
            "test_fingerprints": {c: data_fingerprint(d) for c, d in test.items()},
            **{
                k: manifest[k]
                for k in ("test_split", "episodes", "validation_episodes", "per_task")
            },
        }
    )
    write_json(args.output / "config.json", config)
    write_json(args.output / "data_manifest.json", manifest)
    report = initialize_test_report(test, args.output, purpose)
    write_json(args.output / "results.json", report)
    for key, provenance in checkpoints.items():
        model, _ = load_checkpoint(provenance["path"], expected_key=key)
        info = runs[key].copy()
        started = time.perf_counter()
        for condition, data in test.items():
            info[condition] = evaluate(model, data, f"{key}_{condition}", args.output)
        info["evaluation_seconds"] = time.perf_counter() - started
        report["runs"][key] = info
        write_json(args.output / "results.json", report)
        print(f"Evaluated {key} without training", flush=True)
    plot_results(report, args.output)


if __name__ == "__main__":
    main()
