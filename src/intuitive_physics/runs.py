"""Metadata and checkpoint I/O shared by training, evaluation, and diagnostics."""

import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from .models import MODEL_KINDS
from .models.learner import Learner


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def snapshot_runtime(output):
    """Record the code actually executing a training or evaluation run."""
    root = Path(__file__).resolve().parents[2]
    snapshot = output / "source"
    snapshot.mkdir()
    hashes = {}
    package = Path(__file__).parent
    for source in [*package.rglob("*.py"), root / "pyproject.toml", root / "uv.lock"]:
        relative = (
            source.relative_to(package)
            if source.is_relative_to(package)
            else Path(source.name)
        )
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[relative.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    return {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source_sha256": hashes,
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=root, text=True
        ),
    }


def parse_run_key(key):
    """Model names can contain underscores. Only the final suffix is the seed."""
    kind, _, seed = key.rpartition("_")
    if kind not in MODEL_KINDS or not seed.isdecimal():
        raise ValueError(f"Invalid model key: {key}")
    return kind, int(seed)


def select_runs(runs, *, models=None, seeds=None):
    """Filter completed runs without silently dropping explicitly requested pairs."""
    available = {key: parse_run_key(key) for key in runs}
    if models is not None and not set(models) <= {m for m, _ in available.values()}:
        raise ValueError("Requested models are missing from the source")
    if seeds is not None and not set(seeds) <= {s for _, s in available.values()}:
        raise ValueError("Requested training seeds are missing from the source")
    if models is not None and seeds is not None:
        for model in models:
            for seed in seeds:
                if f"{model}_{seed}" not in runs:
                    raise ValueError(f"Missing requested checkpoint: {model}_{seed}")
    return {
        key: runs[key]
        for key, (model, seed) in available.items()
        if (models is None or model in models) and (seeds is None or seed in seeds)
    }


def load_training_run(folder, *, models=None, seeds=None):
    """Resolve the selected checkpoints and record their hashes before scoring."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    if not report["runs"]:
        raise ValueError("Source run contains no completed models")
    runs = select_runs(report["runs"], models=models, seeds=seeds)
    checkpoints = {}
    for key in runs:
        path = (folder / f"{key}.pt").resolve()
        checkpoints[key] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return config, runs, checkpoints


def load_checkpoint(path, *, expected_key=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        expected_key is not None
        and expected_key != f"{checkpoint['kind']}_{checkpoint['seed']}"
    ):
        raise ValueError(f"Checkpoint identity mismatch: {expected_key}")
    model = Learner(checkpoint["kind"], **checkpoint.get("model_config", {}))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
