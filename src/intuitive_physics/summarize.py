"""Aggregate paired training seeds and context-template clusters across run directories."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import (
    CONDITIONS,
    PREFIXES,
    TASKS,
    data_fingerprint,
    load_episodes,
    validate_paired_conditions,
)
from .experiment import FEEDBACK_MODES, plot_results
from .models import MODEL_KINDS
from .runs import parse_run_key, select_runs, write_json


def uncertainty(values):
    """Resample training seeds and shared context groups; keep pairing intact."""
    values = np.asarray(values)
    if (
        values.ndim != 2
        or not values.shape[0]
        or not values.shape[1]
        or values.shape[1] % 64
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite seed x environment values in groups of 64")
    grouped = values.reshape(values.shape[0], -1, 64).mean(-1)
    rng = np.random.default_rng(9201)
    estimates = []
    for _ in range(2000):
        seeds = rng.integers(0, len(grouped), len(grouped))
        groups = rng.integers(0, grouped.shape[1], grouped.shape[1])
        estimates.append(grouped[np.ix_(seeds, groups)].mean())
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "seed_means": values.mean(1).tolist(),
        "n_seeds": len(grouped),
        "n_groups": grouped.shape[1],
    }


def assess(stats, tolerance=None):
    """Assess one exploratory interval, never an overall method-success claim."""
    if stats["n_seeds"] < 2 or stats["n_groups"] < 2:
        return "insufficient_repeats"
    lo, hi = stats["ci95"]
    if tolerance is not None:
        if lo >= -tolerance and hi <= tolerance:
            return "within_tolerance"
        if hi < -tolerance or lo > tolerance:
            return "outside_tolerance"
        return "inconclusive"
    if lo > 0:
        return "supported"
    if hi < 0:
        return "opposite"
    return "inconclusive"


def load_runs(folders, seeds=None):
    """Verify actual test arrays and score/JSON agreement before pooling runs."""
    merged = None
    scores = {}
    shared_fingerprints = None
    purposes = set()
    for folder in folders:
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        test = {c: load_episodes(folder / f"test_{c}.npz") for c in CONDITIONS}
        validate_paired_conditions(test)
        fingerprints = {c: data_fingerprint(d) for c, d in test.items()}
        if (
            "test_fingerprints" in config
            and config["test_fingerprints"] != fingerprints
        ):
            raise ValueError(f"Recorded test fingerprints do not match data: {folder}")
        if shared_fingerprints is not None and shared_fingerprints != fingerprints:
            raise ValueError("Cannot pair different test sets")
        shared_fingerprints = fingerprints
        for data in test.values():
            if (
                len(data.mu) != config["episodes"]
                or data.query.shape[2] != config["per_task"]
            ):
                raise ValueError(f"Test data/config size mismatch: {folder}")
        result = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        selected = select_runs(result["runs"], seeds=seeds)
        purposes.update(
            [config.get("purpose", "unspecified"), result.get("purpose", "unspecified")]
        )
        if merged is None:
            merged = {"oracle": result["oracle"], "runs": {}}
        elif any(
            not np.allclose(
                merged["oracle"][c]["brier"],
                result["oracle"][c]["brier"],
                atol=1e-7,
                rtol=0,
            )
            for c in CONDITIONS
        ):
            raise ValueError("Physics reference differs across runs")
        for key, run in selected.items():
            if key in merged["runs"]:
                raise ValueError(f"Duplicate run: {key}")
            merged["runs"][key] = run
            scores[key] = {}
            for condition in CONDITIONS:
                with np.load(
                    folder / f"{key}_{condition}_scores.npz", allow_pickle=False
                ) as arrays:
                    saved = dict(arrays)
                if set(saved) != set(FEEDBACK_MODES):
                    raise ValueError(f"Missing feedback modes: {key}/{condition}")
                for mode, values in saved.items():
                    if (
                        values.shape != (config["episodes"], len(PREFIXES), len(TASKS))
                        or not np.isfinite(values).all()
                        or (values < 0).any()
                        or (values > 1).any()
                    ):
                        raise ValueError(
                            f"Invalid Brier scores: {key}/{condition}/{mode}"
                        )
                    if not np.allclose(
                        values.mean(0), run[condition][mode]["brier"], atol=1e-7, rtol=0
                    ):
                        raise ValueError(
                            f"Score/JSON mismatch: {key}/{condition}/{mode}"
                        )
                scores[key][condition] = saved
    if merged is None or not scores:
        raise ValueError("No completed runs to summarize")
    merged["test_fingerprints"] = shared_fingerprints
    merged["selected_seeds"] = sorted({parse_run_key(k)[1] for k in scores})
    merged["purpose"] = (
        "engineering"
        if "engineering" in purposes
        else "research"
        if purposes == {"research"}
        else "unspecified"
    )
    return merged, scores


def comparison_row(model, task, effect, stats, purpose):
    tolerance = 0.005 if task == "rebound" and effect == "high_gain" else None
    return {
        "purpose": purpose,
        "model": model,
        "task": task,
        "comparison": effect,
        "mean": stats["mean"],
        "ci95_low": stats["ci95"][0],
        "ci95_high": stats["ci95"][1],
        "n_seeds": stats["n_seeds"],
        "n_groups": stats["n_groups"],
        "criterion": "within_tolerance"
        if tolerance is not None
        else "positive_difference",
        "tolerance": tolerance,
        "status": assess(stats, tolerance),
    }


def paired_seeds(scores, candidate, baseline):
    def seeds_for(kind):
        return {seed for model, seed in map(parse_run_key, scores) if model == kind}

    seeds = seeds_for(candidate)
    if not seeds or seeds != seeds_for(baseline):
        raise ValueError("Comparison requires matching training seeds")
    return sorted(seeds)


def paired_brier_differences(scores, candidate, baseline, seeds, condition):
    """Return baseline minus candidate for every seed, episode, prefix, and task."""
    return np.stack(
        [
            scores[f"{baseline}_{seed}"][condition]["correct"]
            - scores[f"{candidate}_{seed}"][condition]["correct"]
            for seed in seeds
        ]
    )


def decompose_brier(scores, candidate, baseline):
    """Separate the pre-feedback advantage from the extra gain on paired episodes."""
    if candidate == baseline:
        raise ValueError("Select two distinct models for decomposition")
    seeds = paired_seeds(scores, candidate, baseline)
    rows = []
    for condition in CONDITIONS:
        differences = paired_brier_differences(
            scores, candidate, baseline, seeds, condition
        )
        for t, task in enumerate(TASKS):
            initial = differences[:, :, 0, t]
            final = differences[:, :, -1, t]
            for effect, values in (
                ("initial_brier_advantage", initial),
                ("learning_gain_advantage", final - initial),
                ("final_brier_advantage", final),
            ):
                stats = uncertainty(values)
                rows.append(
                    {
                        "candidate": candidate,
                        "baseline": baseline,
                        "condition": condition,
                        "task": task,
                        "effect": effect,
                        "mean": stats["mean"],
                        "ci95_low": stats["ci95"][0],
                        "ci95_high": stats["ci95"][1],
                        "n_seeds": stats["n_seeds"],
                        "n_groups": stats["n_groups"],
                        "status": assess(stats),
                        **{
                            f"seed_{s}": v
                            for s, v in zip(seeds, stats["seed_means"], strict=True)
                        },
                    }
                )
    return rows


def build_summary(merged, scores):
    summary = {}
    comparisons = []
    metrics = []
    lines = [
        "Analytic feedback experiment",
        f"Purpose: {merged['purpose']}",
        f"Test fingerprints: {merged['test_fingerprints']}",
        "Brier gains: positive means improvement. CI resamples seeds and context groups.",
        "Intervals are exploratory, unadjusted for multiple comparisons.",
        "Engineering runs validate the pipeline, not research hypotheses.",
        "",
    ]
    by_model = {}
    for key in scores:
        kind, seed = parse_run_key(key)
        by_model.setdefault(kind, []).append((seed, key))
    for kind, entries in sorted(by_model.items()):
        keys = [key for _, key in sorted(entries)]
        summary[kind] = {}
        lines.append(f"{kind}: {len(keys)} training seeds")
        for task, name in enumerate(TASKS):
            high = np.stack([scores[k]["high"]["correct"][:, :, task] for k in keys])
            low = np.stack([scores[k]["low"]["correct"][:, :, task] for k in keys])
            shuffled = np.stack(
                [scores[k]["high"]["shuffled"][:, -1, task] for k in keys]
            )
            frozen = np.stack([scores[k]["high"]["frozen"][:, -1, task] for k in keys])
            high_gain = high[:, :, 0] - high[:, :, -1]
            low_gain = low[:, :, 0] - low[:, :, -1]
            effects = {
                "high_gain": uncertainty(high_gain),
                "low_gain": uncertainty(low_gain),
                "over_shuffled": uncertainty(shuffled - high[:, :, -1]),
                "over_frozen": uncertainty(frozen - high[:, :, -1]),
                "high_over_low_gain": uncertainty(high_gain - low_gain),
            }
            summary[kind][name] = effects
            lines.append(
                f"  {name}: Brier {high[:, :, 0].mean():.5f} -> {high[:, :, -1].mean():.5f}"
            )
            for effect, stats in effects.items():
                comparisons.append(
                    comparison_row(kind, name, effect, stats, merged["purpose"])
                )
                lines.append(
                    f"    {effect}: {stats['mean']:.5f} CI {stats['ci95']}; seeds {stats['seed_means']}"
                )
        runs = [merged["runs"][k] for k in keys]
        cost = {
            "parameters": runs[0]["parameters"],
            "mean_train_seconds": float(np.mean([r["train_seconds"] for r in runs])),
            "best_steps": [r["best_step"] for r in runs],
            "update_evaluations_per_event": runs[0]["update_evaluations_per_event"],
            "gate_evaluations_per_event": runs[0].get("gate_evaluations_per_event", 0),
            "additive_evaluations_per_event": runs[0].get(
                "additive_evaluations_per_event", 0
            ),
        }
        summary[kind]["cost"] = cost
        lines.append(f"  Cost: {cost}")
        metric_cost = {k: v for k, v in cost.items() if k != "best_steps"}
        for condition in CONDITIONS:
            for task, name in enumerate(TASKS):
                for mode in FEEDBACK_MODES:
                    values = np.stack(
                        [scores[k][condition][mode][:, :, task] for k in keys]
                    )
                    final = uncertainty(values[:, :, -1])
                    metrics.append(
                        {
                            "purpose": merged["purpose"],
                            "model": kind,
                            "task": name,
                            "condition": condition,
                            "feedback_mode": mode,
                            "initial_brier": float(values[:, :, 0].mean()),
                            "final_brier": final["mean"],
                            "ci95_low": final["ci95"][0],
                            "ci95_high": final["ci95"][1],
                            "n_seeds": final["n_seeds"],
                            "n_groups": final["n_groups"],
                            **metric_cost,
                        }
                    )
    pairs = (
        ("gated_node", "additive_node"),
        ("additive_node", "half_node"),
        ("additive_node", "node"),
        ("half_node", "node"),
        ("constant_node", "node"),
        ("constant_node", "half_node"),
        ("gated_node", "half_node"),
        ("gated_node", "constant_node"),
        ("node", "euler"),
        ("node", "gru"),
        ("gated_node", "node"),
        ("gated_euler", "euler"),
        ("gated_node", "gated_euler"),
        ("gated_node", "gru"),
        ("gated_euler", "gru"),
    )
    for candidate, baseline in pairs:
        if candidate not in summary or baseline not in summary:
            continue
        seeds = paired_seeds(scores, candidate, baseline)
        differences = paired_brier_differences(
            scores, candidate, baseline, seeds, "high"
        )
        comparison = {}
        for task, name in enumerate(TASKS):
            comparison[name] = uncertainty(differences[:, :, -1, task])
            comparisons.append(
                comparison_row(
                    candidate,
                    name,
                    f"{candidate}_advantage_over_{baseline}",
                    comparison[name],
                    merged["purpose"],
                )
            )
        summary[f"{candidate}_advantage_over_{baseline}"] = comparison
        lines.append(
            f"{candidate} advantage over {baseline} (positive favors {candidate}): {comparison}"
        )
    return summary, lines, metrics, comparisons


def plot_controls(metrics, purpose, output):
    kinds = sorted({row["model"] for row in metrics})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for row_index, condition in enumerate(CONDITIONS):
        for task_index, task in enumerate(TASKS):
            ax = axes[row_index, task_index]
            for mode_index, mode in enumerate(FEEDBACK_MODES):
                selected = [
                    next(
                        row
                        for row in metrics
                        if row["model"] == kind
                        and row["task"] == task
                        and row["condition"] == condition
                        and row["feedback_mode"] == mode
                    )
                    for kind in kinds
                ]
                x = np.arange(len(kinds)) + (mode_index - 1) * 0.2
                color = f"C{mode_index}"
                ax.vlines(
                    x,
                    [r["ci95_low"] for r in selected],
                    [r["ci95_high"] for r in selected],
                    color=color,
                )
                ax.scatter(
                    x,
                    [r["final_brier"] for r in selected],
                    color=color,
                    label=mode,
                    s=24,
                )
            ax.set(
                title=f"{condition} information: {task}",
                ylabel="Brier after 8 observations",
            )
            ax.set_xticks(
                np.arange(len(kinds)), [kind.replace("_", "\n") for kind in kinds]
            )
            ax.set_ylim(bottom=0)
    fig.suptitle(
        f"Feedback controls | {purpose}\nExploratory 95% intervals: training seeds and template groups",
        fontsize=12,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=3, fontsize=8, frameon=False
    )
    fig.savefig(output / "feedback_controls.png", dpi=160)
    fig.savefig(output / "feedback_controls.pdf")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--decompose",
        nargs=2,
        choices=MODEL_KINDS,
        metavar=("CANDIDATE", "BASELINE"),
        help="Export paired initial, learning-gain and final Brier advantages",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    merged, scores = load_runs(args.runs, seeds=args.seeds)
    decomposition = decompose_brier(scores, *args.decompose) if args.decompose else None
    summary, lines, metrics, comparisons = build_summary(merged, scores)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "combined_results.json", merged)
    write_json(
        args.output / "assessment.json",
        {
            "purpose": merged["purpose"],
            "exploratory": True,
            "multiple_comparisons_adjusted": False,
            "test_fingerprints": merged["test_fingerprints"],
            "selected_seeds": merged["selected_seeds"],
            "note": "Individual exploratory assessments only; engineering runs are not research evidence.",
            "assessments": comparisons,
        },
    )
    tables = {"metrics": metrics, "comparisons": comparisons}
    if decomposition is not None:
        tables["paired_decomposition"] = decomposition
        write_json(args.output / "paired_decomposition.json", decomposition)
    for name, rows in tables.items():
        with (args.output / f"{name}.csv").open(
            "x", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    plot_results(merged, args.output)
    plot_controls(metrics, merged["purpose"], args.output)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
