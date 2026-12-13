"""Run the first controlled experiment: uv run python -m intuitive_physics.experiment."""

import argparse
import copy
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from .config import load_config
from .data import (
    CONDITIONS,
    PREFIXES,
    TASKS,
    data_fingerprint,
    dataset,
    generate,
    load_dataset_bundle,
    oracle_predictions,
    save_episodes,
)
from .models import MODEL_KINDS
from .models.learner import Learner
from .models.node import NODEUpdate
from .runs import parse_run_key, snapshot_runtime, write_json

FEEDBACK_MODES = ("correct", "frozen", "shuffled")


def tensors(data):
    return (
        torch.from_numpy(data.context),
        torch.from_numpy(data.feedback),
        torch.from_numpy(data.query.reshape(len(data.mu), -1, 5)),
    )


def shuffle_feedback(y):
    # Each 64-environment group has exactly the same event template.
    return torch.cat([part.roll(1, 0) for part in y.split(64)])


@torch.no_grad()
def predict(model, data, mode="correct"):
    model.eval()
    x, y, q = tensors(data)
    if mode == "shuffled":
        y = shuffle_feedback(y)
    result = [
        model(x[i : i + 64], y[i : i + 64], q[i : i + 64], frozen=mode == "frozen")
        .sigmoid()
        .numpy()
        for i in range(0, len(y), 64)
    ]
    return np.concatenate(result).reshape(len(y), len(PREFIXES), 3, -1)


def episode_scores(p, labels):
    return ((p - labels[:, None]) ** 2).mean(-1)


def interval(values):
    """Bootstrap shared 64-episode templates, retaining shuffle dependencies."""
    rng = np.random.default_rng(4401)
    groups = values.reshape(-1, 64).mean(1)
    estimates = np.array(
        [rng.choice(groups, len(groups), replace=True).mean() for _ in range(1000)]
    )
    return [float(values.mean()), *np.quantile(estimates, [0.025, 0.975]).tolist()]


def initialize_test_report(test, output, purpose):
    """Save the actual test arrays and the physics-informed reference results."""
    report = {"oracle": {}, "runs": {}, "diagnostics": {}, "purpose": purpose}
    for condition, data in test.items():
        save_episodes(output / f"test_{condition}.npz", data)
        p = oracle_predictions(data)
        scores = episode_scores(p, data.labels)
        report["oracle"][condition] = {
            "brier": scores.mean(0).tolist(),
            "gain": {
                name: interval(scores[:, 0, t] - scores[:, -1, t])
                for t, name in enumerate(TASKS)
            },
        }
        report["diagnostics"][condition] = {
            "positive_fraction": data.labels.mean((0, 2)).tolist(),
            "mu_e_correlation": float(np.corrcoef(data.mu, data.restitution)[0, 1]),
        }
    return report


def train(kind, seed, args, validation, out):
    torch.manual_seed(seed)
    model_options = {
        "state_dim": args.state_dim,
        "node_substeps": args.node_substeps,
        "euler_substeps": args.euler_substeps,
    }
    model = Learner(kind, **model_options)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss = float("inf")
    best_state = None
    history = []
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        batch = generate([10, seed, step], args.batch_size, args.per_task, "mixed")
        logits = model(*tensors(batch))
        target = torch.from_numpy(batch.labels.reshape(args.batch_size, -1))[
            :, None
        ].expand_as(logits)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss: {kind}, seed {seed}, step {step}")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        optimizer.step()
        if step % args.validation_every == 0 or step == args.steps:
            scores = []
            for data in validation.values():
                p = np.clip(predict(model, data), 1e-7, 1 - 1e-7)
                y = data.labels[:, None]
                scores.append(float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()))
            validation_loss = float(np.mean(scores))
            history.append(
                {
                    "step": step,
                    "train_bce": loss.item(),
                    "validation_bce": validation_loss,
                }
            )
            if validation_loss < best_loss:
                best_loss, best_step = validation_loss, step
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"{kind} seed={seed} step={step} train={loss.item():.4f} val={validation_loss:.4f}",
                flush=True,
            )
    seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    torch.save(
        {
            "kind": kind,
            "model_config": model_options,
            "state_dict": best_state,
            "seed": seed,
            "best_step": best_step,
        },
        out / f"{kind}_{seed}.pt",
    )
    info = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": seconds,
        "best_step": best_step,
        "validation_bce": best_loss,
        "update_evaluations_per_event": model.update.evaluations_per_event,
        "gate_evaluations_per_event": getattr(
            model.update, "gate_evaluations_per_event", 0
        ),
        "additive_evaluations_per_event": getattr(
            model.update, "additive_evaluations_per_event", 0
        ),
        "history": history,
    }
    return model, info


def evaluate(model, data, stem, out):
    arrays, summary = {}, {}
    for mode in FEEDBACK_MODES:
        p = predict(model, data, mode)
        arrays[mode] = episode_scores(p, data.labels)
        summary[mode] = {
            "brier": arrays[mode].mean(0).tolist(),
            "accuracy": ((p >= 0.5) == data.labels[:, None]).mean((0, 3)).tolist(),
        }
    for task, name in enumerate(TASKS):
        summary[name] = {
            "gain_mean_ci": interval(
                arrays["correct"][:, 0, task] - arrays["correct"][:, -1, task]
            ),
            "over_shuffled_mean_ci": interval(
                arrays["shuffled"][:, -1, task] - arrays["correct"][:, -1, task]
            ),
        }
    if isinstance(model.update, NODEUpdate):
        original_substeps = model.substeps
        try:
            model.substeps = original_substeps * 2
            refined = predict(model, data)
        finally:
            model.substeps = original_substeps
        original = predict(model, data)
        summary["solver_refinement"] = {
            "mean_absolute_probability_change": float(abs(refined - original).mean()),
            "max_absolute_probability_change": float(abs(refined - original).max()),
        }
    np.savez_compressed(out / f"{stem}_scores.npz", **arrays)
    return summary


def plot_results(report, out):
    by_model = {}
    for key, run in report["runs"].items():
        kind, _ = parse_run_key(key)
        by_model.setdefault(kind, []).append(run)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, layout="constrained")
    for row, condition in enumerate(CONDITIONS):
        for task, name in enumerate(TASKS):
            ax = axes[row, task]
            oracle = np.array(report["oracle"][condition]["brier"])
            ax.plot(
                PREFIXES, oracle[:, task], "k--", label="physics-informed reference"
            )
            for kind, runs in sorted(by_model.items()):
                curves = [
                    np.array(run[condition]["correct"]["brier"])[:, task]
                    for run in runs
                ]
                curves = np.array(curves)
                ax.plot(PREFIXES, curves.mean(0), marker="o", label=kind)
                ax.fill_between(PREFIXES, curves.min(0), curves.max(0), alpha=0.12)
            ax.set(
                title=f"{condition} information: {name}",
                xlabel="Observations",
                ylabel="Brier score",
            )
            ax.set_xticks(PREFIXES)
            ax.set_ylim(bottom=0)
    purpose = report.get("purpose", "unspecified")
    fig.suptitle(
        f"Learning curves | {purpose}\n"
        "Shading: min-max across training seeds (not confidence intervals)",
        fontsize=12,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=4, fontsize=8, frameon=False
    )
    fig.savefig(out / "learning_curves.png", dpi=160)
    fig.savefig(out / "learning_curves.pdf")
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--purpose", choices=["research", "engineering"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved configuration without running",
    )
    parser.add_argument("--models", nargs="+", choices=MODEL_KINDS)
    parser.add_argument("--seeds", nargs="+", type=int)
    for name in (
        "steps",
        "episodes",
        "per-task",
        "threads",
        "test-split",
        "state-dim",
        "batch-size",
        "node-substeps",
        "euler-substeps",
        "validation-every",
        "validation-episodes",
    ):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--gradient-clip", type=float)
    supplied = vars(parser.parse_args(argv))
    path = supplied.pop("config", None)
    data_dir = supplied.pop("data_dir", None)
    output = supplied.pop("output")
    dry_run = supplied.pop("dry_run", False)
    try:
        resolved = load_config(path, supplied)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return argparse.Namespace(
        **asdict(resolved),
        output=output,
        config_path=str(path.resolve()) if path else None,
        data_dir=str(data_dir.resolve()) if data_dir else None,
        dry_run=dry_run,
    )


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps(vars(args) | {"output": str(args.output)}, indent=2))
        return
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    manifest = None
    if args.data_dir:
        validation, test, manifest = load_dataset_bundle(args.data_dir, expected=args)
        if manifest["purpose"] == "engineering":
            args.purpose = "engineering"
    else:
        validation = {
            c: dataset(20, args.validation_episodes, args.per_task, c)
            for c in CONDITIONS
        }
        test = {
            c: dataset(args.test_split, args.episodes, args.per_task, c)
            for c in CONDITIONS
        }
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = snapshot_runtime(args.output)
    if args.config_path:
        shutil.copy2(args.config_path, args.output / "requested_config.toml")
    config = vars(args) | {
        "output": str(args.output),
        **runtime,
        "run_mode": "training",
        "test_fingerprints": {c: data_fingerprint(d) for c, d in test.items()},
    }
    write_json(args.output / "config.json", config)
    if manifest is not None:
        write_json(args.output / "data_manifest.json", manifest)
    report = initialize_test_report(test, args.output, args.purpose)
    write_json(args.output / "results.json", report)
    for kind in args.models:
        for seed in args.seeds:
            model, info = train(kind, seed, args, validation, args.output)
            for condition, data in test.items():
                info[condition] = evaluate(
                    model, data, f"{kind}_{seed}_{condition}", args.output
                )
            report["runs"][f"{kind}_{seed}"] = info
            write_json(args.output / "results.json", report)
            plot_results(report, args.output)
            print(
                json.dumps({f"{kind}_{seed}": {t: info["high"][t] for t in TASKS}}),
                flush=True,
            )


if __name__ == "__main__":
    main()
