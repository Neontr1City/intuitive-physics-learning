"""Trace saved learners after every observation, without changing their weights."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from .data import MU, TASKS, data_fingerprint, load_dataset_bundle
from .experiment import FEEDBACK_MODES, shuffle_feedback, tensors
from .runs import load_checkpoint, load_training_run, snapshot_runtime, write_json


@torch.no_grad()
def trace_updates(model, data, mode="correct"):
    """Return per-environment traces; query labels never enter state updates."""
    if mode not in FEEDBACK_MODES:
        raise ValueError(f"Unknown feedback mode: {mode}")
    model.eval()
    context, feedback, query = tensors(data)
    if mode == "shuffled":
        feedback = shuffle_feedback(feedback)
    chunks = []
    for start in range(0, len(feedback), 64):
        x, y, q = (value[start : start + 64] for value in (context, feedback, query))
        state = x.new_zeros((len(x), model.state_dim))
        states, predictions, errors, gates = [], [], [], []

        def record_gate(module, inputs, recorded=gates):
            recorded.append(module.gate_values(torch.cat(inputs, -1)).numpy())

        hook = (
            model.update.register_forward_pre_hook(record_gate)
            if getattr(model.update, "has_modulation", False) and mode != "frozen"
            else None
        )
        try:
            for k in range(9):
                states.append(state.numpy().copy())
                predictions.append(model.predict(state, q).sigmoid().numpy())
                if k < 8:
                    event_p = model.predict(state, x[:, k, None]).sigmoid()[:, 0]
                    errors.append((y[:, k] - event_p).numpy())
                    if mode != "frozen":
                        state = model.absorb(state, x[:, k], y[:, k])
        finally:
            if hook is not None:
                hook.remove()
        states = np.stack(states, 1)
        probabilities = np.stack(predictions, 1).reshape(len(x), 9, 3, -1)
        step_change = np.diff(probabilities, axis=1, prepend=probabilities[:, :1])
        lower = np.full(len(x), MU[0])
        upper = np.full(len(x), MU[1])
        widths = [upper - lower]
        for k in range(8):
            threshold = data.context_q[start : start + len(x), k]
            observed = y[:, k].numpy().astype(bool)
            lower = np.where(observed, lower, np.maximum(lower, threshold))
            upper = np.where(observed, np.minimum(upper, threshold), upper)
            widths.append(upper - lower)
        widths = np.stack(widths, 1)
        information = np.zeros_like(widths)
        information[:, 1:] = np.log(widths[:, :-1] / widths[:, 1:])
        raw = {
            "states": states,
            "state_l2": np.linalg.norm(states, axis=-1),
            "state_step_l2": np.linalg.norm(
                np.diff(states, axis=1, prepend=states[:, :1]), axis=-1
            ),
            "brier": (
                (probabilities - data.labels[start : start + len(x), None]) ** 2
            ).mean(-1),
            "prediction_step_mae": np.abs(step_change).mean(-1),
            "prediction_drift_mae": np.abs(probabilities - probabilities[:, :1]).mean(
                -1
            ),
            "feedback_error": np.stack(errors, 1),
            "posterior_width": widths,
            "information_nats": information,
        }
        if gates:
            raw["event_start_gate"] = np.stack(gates, 1)
        chunks.append(raw)
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args(argv)
    source, _, provenance = load_training_run(args.run_dir, seeds=args.seeds)
    validation, test, manifest = load_dataset_bundle(args.data_dir)
    data = validation if args.split == "validation" else test
    torch.set_num_threads(source.get("threads", 2))
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        **snapshot_runtime(args.output),
        "run_mode": "diagnostics",
        "data_role": args.split,
        "data_split": 20 if args.split == "validation" else manifest["test_split"],
        "data_fingerprints": {c: data_fingerprint(d) for c, d in data.items()},
        "checkpoint_sources": provenance,
        "training_source": source,
        "note": "Descriptive traces, not evidence for causal mechanisms. State scales differ across models.",
    }
    write_json(args.output / "config.json", config)
    rows, report = [], {}
    for key, origin in provenance.items():
        model, checkpoint = load_checkpoint(origin["path"], expected_key=key)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        report[key] = {}
        for condition, episodes in data.items():
            report[key][condition] = {}
            for mode in FEEDBACK_MODES:
                raw = trace_updates(model, episodes, mode)
                if not all(np.isfinite(value).all() for value in raw.values()):
                    raise ValueError(f"Nonfinite diagnostic: {key}/{condition}/{mode}")
                np.savez_compressed(
                    args.output / f"{key}_{condition}_{mode}_trace.npz", **raw
                )
                report[key][condition][mode] = {
                    name: value.mean(0).tolist()
                    for name, value in raw.items()
                    if name != "states"
                }
                for k in range(9):
                    for task_index, task in enumerate(TASKS):
                        rows.append(
                            {
                                "model": checkpoint["kind"],
                                "seed": checkpoint["seed"],
                                "condition": condition,
                                "mode": mode,
                                "observation": k,
                                "task": task,
                                "brier": float(raw["brier"][:, k, task_index].mean()),
                                "state_l2": float(raw["state_l2"][:, k].mean()),
                                "state_step_l2": float(
                                    raw["state_step_l2"][:, k].mean()
                                ),
                                "prediction_step_mae": float(
                                    raw["prediction_step_mae"][:, k, task_index].mean()
                                ),
                                "prediction_drift_mae": float(
                                    raw["prediction_drift_mae"][:, k, task_index].mean()
                                ),
                                "information_nats": float(
                                    raw["information_nats"][:, k].mean()
                                ),
                                "event_start_gate_mean": float(
                                    raw["event_start_gate"][:, k - 1].mean()
                                )
                                if k and "event_start_gate" in raw
                                else "",
                            }
                        )
        if (
            any(
                not torch.equal(value, before[name])
                for name, value in model.state_dict().items()
            )
            or hashlib.sha256(Path(origin["path"]).read_bytes()).hexdigest()
            != origin["sha256"]
        ):
            raise RuntimeError(f"Diagnostic changed checkpoint weights: {key}")
        write_json(args.output / "traces.json", report)
        print(f"Diagnosed {key} on {args.split}", flush=True)
    with (args.output / "diagnostics.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
