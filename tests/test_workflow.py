import csv
import hashlib
import json
import shutil
from dataclasses import fields

import numpy as np
import pytest
import torch

from intuitive_physics import diagnose, experiment, prepare_data, summarize
from intuitive_physics import evaluate as evaluation_cli
from intuitive_physics.config import load_config
from intuitive_physics.data import (
    Episodes,
    data_fingerprint,
    dataset,
    load_dataset_bundle,
    load_episodes,
    prepare_dataset,
    save_episodes,
)
from intuitive_physics.models import MODEL_KINDS
from intuitive_physics.models.learner import Learner


def small_config(**overrides):
    return load_config(
        overrides={
            "purpose": "engineering",
            "episodes": 128,
            "validation_episodes": 64,
            "per_task": 2,
            **overrides,
        }
    )


def test_dataset_roundtrip_fingerprint_and_pairing(tmp_path):
    root = tmp_path / "data"
    manifest = prepare_dataset(small_config(), root)
    validation, test, loaded = load_dataset_bundle(root, expected=small_config())
    assert manifest == loaded
    for role, pair, split, n in (
        ("validation", validation, 20, 64),
        ("test", test, 30, 128),
    ):
        for condition, actual in pair.items():
            original = dataset(split, n, 2, condition)
            for field in fields(Episodes):
                np.testing.assert_array_equal(
                    getattr(actual, field.name), getattr(original, field.name)
                )
            assert (
                data_fingerprint(actual)
                == manifest["datasets"][f"{role}_{condition}"]["content_sha256"]
            )
    # Archive encoding is irrelevant to content identity.
    np.savez(
        tmp_path / "uncompressed.npz",
        **{f.name: getattr(test["high"], f.name) for f in fields(Episodes)},
    )
    assert data_fingerprint(
        load_episodes(tmp_path / "uncompressed.npz")
    ) == data_fingerprint(test["high"])
    with pytest.raises(FileExistsError):
        prepare_dataset(small_config(), root)


def test_dataset_tampering_and_config_mismatch_rejected(tmp_path):
    root = tmp_path / "data"
    prepare_dataset(small_config(), root)
    with pytest.raises(ValueError, match="Dataset/config mismatch: episodes"):
        load_dataset_bundle(root, expected=small_config(episodes=256))
    path = root / "test_high.npz"
    data = load_episodes(path)
    data.feedback[0, 0] = 1 - data.feedback[0, 0]
    path.unlink()
    save_episodes(path, data)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_dataset_bundle(root)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_legacy_checkpoint_and_evaluation_do_not_change_weights(kind, tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(11)
    original = Learner(kind)
    path = tmp_path / f"{kind}_0.pt"
    checkpoint = {
        "kind": kind,
        "state_dict": original.state_dict(),
        "seed": 0,
        "best_step": 2,
    }
    # The three original models were saved before dimensions were configurable.
    if kind not in ("gru", "node", "euler"):
        checkpoint["model_config"] = {
            "state_dim": 32,
            "node_substeps": 1,
            "euler_substeps": 4,
        }
    torch.save(checkpoint, path)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        evaluation_cli.load_checkpoint(path, expected_key=f"{kind}_1")
    model, _ = evaluation_cli.load_checkpoint(path)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    data = dataset(30, 64, 2, "high")
    expected = experiment.predict(original, data)
    np.testing.assert_allclose(
        experiment.predict(model, data), expected, atol=1e-7, rtol=0
    )
    experiment.evaluate(model, data, "reloaded", tmp_path)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])
    assert file_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    data.labels = 1 - data.labels
    np.testing.assert_array_equal(experiment.predict(model, data), expected)


@pytest.mark.parametrize(
    "interval,tolerance,status",
    [
        ([0.01, 0.03], None, "supported"),
        ([-0.03, -0.01], None, "opposite"),
        ([-0.01, 0.01], None, "inconclusive"),
        ([0, 0.02], None, "inconclusive"),
        ([-0.005, 0.005], 0.005, "within_tolerance"),
        ([-0.007, -0.006], 0.005, "outside_tolerance"),
        ([0.006, 0.007], 0.005, "outside_tolerance"),
        ([-0.006, -0.004], 0.005, "inconclusive"),
        ([-0.005, 0.006], 0.005, "inconclusive"),
    ],
)
def test_assessment_interval_and_tolerance_boundaries(interval, tolerance, status):
    assert (
        summarize.assess({"ci95": interval, "n_seeds": 2, "n_groups": 2}, tolerance)
        == status
    )


@pytest.mark.parametrize("shape", [(1, 128), (2, 64)])
def test_degenerate_intervals_are_not_evidence(shape):
    stats = summarize.uncertainty(np.full(shape, 0.02))
    assert summarize.assess(stats) == "insufficient_repeats"
    assert summarize.assess(stats, tolerance=0.005) == "insufficient_repeats"


@pytest.fixture(scope="module")
def completed_workflow(tmp_path_factory):
    root = tmp_path_factory.mktemp("workflow")
    config = root / "check.toml"
    config.write_text(
        """purpose = "engineering"
models = ["gru", "node", "euler"]
seeds = [0, 1]
threads = 2
[train]
steps = 2
batch_size = 4
validation_every = 1
[data]
queries_per_task = 2
[eval]
episodes = 128
validation_episodes = 64
test_split = 30
""",
        encoding="utf-8",
    )
    prepare_data.main(["--config", str(config), "--output", str(root / "data")])
    experiment.main(
        [
            "--config",
            str(config),
            "--data-dir",
            str(root / "data"),
            "--output",
            str(root / "run"),
        ]
    )
    evaluation_cli.main(
        [
            "--run-dir",
            str(root / "run"),
            "--data-dir",
            str(root / "data"),
            "--output",
            str(root / "reeval"),
        ]
    )
    summarize.main([str(root / "reeval"), "--output", str(root / "summary")])
    return root


def test_cli_workflow_reproduces_scores_and_preserves_cost(completed_workflow):
    root = completed_workflow
    old = json.loads((root / "run/results.json").read_text(encoding="utf-8"))
    new = json.loads((root / "reeval/results.json").read_text(encoding="utf-8"))
    assert len(new["runs"]) == 6
    for key, run in new["runs"].items():
        assert run["train_seconds"] == old["runs"][key]["train_seconds"]
        for condition in ("high", "low"):
            with (
                np.load(root / f"run/{key}_{condition}_scores.npz") as a,
                np.load(root / f"reeval/{key}_{condition}_scores.npz") as b,
            ):
                for mode in a.files:
                    assert np.isfinite(b[mode]).all()
                    np.testing.assert_allclose(a[mode], b[mode], atol=1e-7, rtol=0)
    config = json.loads((root / "reeval/config.json").read_text(encoding="utf-8"))
    assert config["run_mode"] == "evaluation"
    assert config["purpose"] == "engineering"
    assert len(config["checkpoint_sources"]) == 6


def test_explicit_pair_selection_rejects_partial_runs(tmp_path):
    # Both requested models and both seeds exist, but gated_node_1 is missing.
    report = {
        "runs": {"gated_node_0": {}, "additive_node_0": {}, "additive_node_1": {}}
    }
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "eval"
    with pytest.raises(ValueError, match="Missing requested checkpoint: gated_node_1"):
        evaluation_cli.main(
            [
                "--run-dir",
                str(tmp_path),
                "--data-dir",
                str(tmp_path / "data"),
                "--models",
                "gated_node",
                "additive_node",
                "--seeds",
                "0",
                "1",
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


def test_diagnostics_select_the_same_checkpoints_as_evaluation(
    completed_workflow, tmp_path
):
    root = completed_workflow
    args = [
        "--run-dir",
        str(root / "run"),
        "--data-dir",
        str(root / "data"),
        "--output",
        str(tmp_path / "traces"),
        "--seeds",
        "1",
    ]
    with pytest.raises(ValueError, match="Requested training seeds"):
        diagnose.main([*args, "99"])
    diagnose.main(args)
    actual = json.loads((tmp_path / "traces/config.json").read_text(encoding="utf-8"))
    expected = json.loads((root / "reeval/config.json").read_text(encoding="utf-8"))
    assert actual["data_role"] == "validation"
    assert actual["checkpoint_sources"] == {
        f"{kind}_1": expected["checkpoint_sources"][f"{kind}_1"]
        for kind in ("gru", "node", "euler")
    }


def test_exports_match_saved_scores_and_assessments(completed_workflow):
    root = completed_workflow
    with (root / "summary/metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 54
    for row in rows:
        values = []
        for seed in (0, 1):
            with np.load(
                root / f"reeval/{row['model']}_{seed}_{row['condition']}_scores.npz"
            ) as saved:
                task = ("slide", "collision_slide", "rebound").index(row["task"])
                values.append(saved[row["feedback_mode"]][:, -1, task])
        assert float(row["final_brier"]) == pytest.approx(
            np.stack(values).mean(), abs=1e-7
        )
    assessment = json.loads(
        (root / "summary/assessment.json").read_text(encoding="utf-8")
    )
    with (root / "summary/comparisons.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        comparisons = list(csv.DictReader(stream))
    assert len(comparisons) == len(assessment["assessments"]) == 51
    assert assessment["purpose"] == "engineering"
    assert assessment["exploratory"]
    assert {r["comparison"] for r in comparisons} >= {
        "over_frozen",
        "node_advantage_over_gru",
        "node_advantage_over_euler",
    }
    for csv_row, json_row in zip(comparisons, assessment["assessments"], strict=True):
        assert csv_row["status"] == json_row["status"]
        assert float(csv_row["mean"]) == json_row["mean"]
    for name in ("learning_curves", "feedback_controls"):
        for extension in ("png", "pdf"):
            assert (root / f"summary/{name}.{extension}").stat().st_size > 1000


def test_legacy_runs_and_same_split_different_data(completed_workflow, tmp_path):
    source = completed_workflow / "run"
    copied = tmp_path / "legacy"
    shutil.copytree(source, copied)
    config_path = copied / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("test_fingerprints")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _, scores = summarize.load_runs([copied])
    assert len(scores) == 6
    # Keep the same nominal split/size but replace the actual paired arrays.
    for condition in ("high", "low"):
        path = copied / f"test_{condition}.npz"
        path.unlink()
        save_episodes(path, dataset(99, 128, 2, condition))
    with pytest.raises(ValueError, match="Cannot pair different test sets"):
        summarize.load_runs([source, copied])


def test_score_json_mismatch_rejected(completed_workflow, tmp_path):
    copied = tmp_path / "tampered"
    shutil.copytree(completed_workflow / "run", copied)
    path = copied / "gru_0_high_scores.npz"
    with np.load(path) as saved:
        arrays = dict(saved)
    arrays["correct"][0, 0, 0] += 0.1
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="Score/JSON mismatch"):
        summarize.load_runs([copied])


def test_existing_outputs_and_duplicate_runs_rejected(completed_workflow):
    root = completed_workflow
    with pytest.raises(FileExistsError):
        summarize.main([str(root / "run"), "--output", str(root / "summary")])
    with pytest.raises(FileExistsError):
        evaluation_cli.main(
            [
                "--run-dir",
                str(root / "run"),
                "--data-dir",
                str(root / "data"),
                "--output",
                str(root / "reeval"),
            ]
        )
    with pytest.raises(ValueError, match="Duplicate run"):
        summarize.load_runs([root / "run", root / "reeval"])


def test_gated_checkpoint_workflow_and_paired_seed_selection(
    completed_workflow, tmp_path
):
    root = completed_workflow
    train = tmp_path / "gated"
    reeval = tmp_path / "reeval"
    summary = tmp_path / "summary"
    experiment.main(
        [
            "--models",
            "gated_node",
            "gated_euler",
            "--seeds",
            "0",
            "1",
            "--steps",
            "2",
            "--batch-size",
            "4",
            "--validation-every",
            "1",
            "--episodes",
            "128",
            "--validation-episodes",
            "64",
            "--per-task",
            "2",
            "--data-dir",
            str(root / "data"),
            "--output",
            str(train),
        ]
    )
    evaluation_cli.main(
        [
            "--run-dir",
            str(train),
            "--data-dir",
            str(root / "data"),
            "--output",
            str(reeval),
            "--seeds",
            "0",
            "1",
        ]
    )
    summarize.main(
        [
            str(root / "reeval"),
            str(reeval),
            "--output",
            str(summary),
            "--seeds",
            "0",
            "1",
        ]
    )
    merged, scores = summarize.load_runs([root / "reeval", reeval], seeds=[0, 1])
    assert len(scores) == 10
    result = json.loads((summary / "summary.json").read_text(encoding="utf-8"))
    for kind in ("gated_node", "gated_euler"):
        assert result[kind]["cost"]["gate_evaluations_per_event"] == 4
        assert result[kind]["cost"]["parameters"] == 17569
        for seed in (0, 1):
            for condition in ("high", "low"):
                with np.load(train / f"{kind}_{seed}_{condition}_scores.npz") as saved:
                    for mode in saved.files:
                        np.testing.assert_array_equal(
                            saved[mode], scores[f"{kind}_{seed}"][condition][mode]
                        )
    with (summary / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 90
    assessment = json.loads((summary / "assessment.json").read_text(encoding="utf-8"))
    assert len(assessment["assessments"]) == 96
    assert assessment["selected_seeds"] == [0, 1]
    for candidate, baseline in (
        ("gated_node", "node"),
        ("gated_euler", "euler"),
        ("gated_node", "gated_euler"),
    ):
        expected = np.stack(
            [
                scores[f"{baseline}_{seed}"]["high"]["correct"][:, -1, 0]
                - scores[f"{candidate}_{seed}"]["high"]["correct"][:, -1, 0]
                for seed in (0, 1)
            ]
        ).mean()
        actual = result[f"{candidate}_advantage_over_{baseline}"]["slide"]["mean"]
        assert actual == pytest.approx(expected, abs=1e-7)
    filtered, selected = summarize.load_runs([root / "reeval", reeval], seeds=[0])
    assert len(selected) == 5 and filtered["selected_seeds"] == [0]
    _, _, _, assessments = summarize.build_summary(filtered, selected)
    assert all(row["status"] == "insufficient_repeats" for row in assessments)
    with pytest.raises(ValueError, match="Requested training seeds"):
        summarize.load_runs([root / "reeval", reeval], seeds=[9])
    scores.pop("gated_node_1")
    merged["runs"].pop("gated_node_1")
    with pytest.raises(ValueError, match="matching training seeds"):
        summarize.build_summary(merged, scores)


def test_node_controls_workflow_and_model_selection(completed_workflow, tmp_path):
    root = completed_workflow
    train, reeval, original = (tmp_path / p for p in ("train", "reeval", "original"))
    experiment.main(
        [
            "--models",
            "half_node",
            "constant_node",
            "gated_node",
            "additive_node",
            "--seeds",
            "0",
            "1",
            "--steps",
            "2",
            "--batch-size",
            "4",
            "--validation-every",
            "1",
            "--episodes",
            "128",
            "--validation-episodes",
            "64",
            "--per-task",
            "2",
            "--data-dir",
            str(root / "data"),
            "--output",
            str(train),
        ]
    )
    for source, output, models in (
        (train, reeval, ["half_node", "constant_node", "gated_node", "additive_node"]),
        (root / "run", original, ["node"]),
    ):
        evaluation_cli.main(
            [
                "--run-dir",
                str(source),
                "--data-dir",
                str(root / "data"),
                "--output",
                str(output),
                "--models",
                *models,
                "--seeds",
                "0",
                "1",
            ]
        )
    merged, scores = summarize.load_runs([original, reeval])
    result, _, metrics, comparisons = summarize.build_summary(merged, scores)
    assert len(scores) == 10 and len(metrics) == 90 and len(comparisons) == 102
    assert result["additive_node"]["cost"]["additive_evaluations_per_event"] == 4
    assert result["gated_node"]["cost"]["additive_evaluations_per_event"] == 0
    for kind, parameters, gate_calls in (
        ("half_node", 15489, 0),
        ("constant_node", 15521, 4),
        ("additive_node", 17569, 0),
    ):
        assert result[kind]["cost"]["parameters"] == parameters
        assert result[kind]["cost"]["gate_evaluations_per_event"] == gate_calls
        for seed in (0, 1):
            for condition in ("high", "low"):
                with np.load(train / f"{kind}_{seed}_{condition}_scores.npz") as saved:
                    for mode in saved.files:
                        np.testing.assert_array_equal(
                            saved[mode], scores[f"{kind}_{seed}"][condition][mode]
                        )
    for candidate, baseline in (
        ("half_node", "node"),
        ("constant_node", "half_node"),
        ("gated_node", "constant_node"),
        ("gated_node", "additive_node"),
    ):
        actual = result[f"{candidate}_advantage_over_{baseline}"]["slide"]["mean"]
        expected = np.stack(
            [
                scores[f"{baseline}_{s}"]["high"]["correct"][:, -1, 0]
                - scores[f"{candidate}_{s}"]["high"]["correct"][:, -1, 0]
                for s in (0, 1)
            ]
        ).mean()
        assert actual == pytest.approx(expected, abs=1e-7)
    assert "solver_refinement" in merged["runs"]["additive_node_0"]["high"]
    with pytest.raises(ValueError, match="Requested models"):
        evaluation_cli.main(
            [
                "--run-dir",
                str(root / "run"),
                "--data-dir",
                str(root / "data"),
                "--output",
                str(tmp_path / "missing"),
                "--models",
                "half_node",
            ]
        )


def test_paired_decomposition_distinguishes_initial_and_acquired_advantages():
    scores = {}
    for seed in (1, 0):
        for kind in ("gated_node", "additive_node"):
            a = np.full((128, 5, 3), 0.2)
            if kind == "gated_node":
                a[:, 0, 0] += 0.01
                a[:, -1, 0] -= 0.01 * (seed + 1)
            scores[f"{kind}_{seed}"] = {
                "high": {"correct": a},
                "low": {"correct": np.full_like(a, 0.2)},
            }
    rows = summarize.decompose_brier(scores, "gated_node", "additive_node")
    assert len(rows) == 18
    high = {
        r["effect"]: r
        for r in rows
        if r["condition"] == "high" and r["task"] == "slide"
    }
    assert high["initial_brier_advantage"]["mean"] == pytest.approx(-0.01)
    assert high["learning_gain_advantage"]["mean"] == pytest.approx(0.025)
    assert high["final_brier_advantage"]["seed_0"] == pytest.approx(0.01)
    assert high["final_brier_advantage"]["seed_1"] == pytest.approx(0.02)
    assert all(r["mean"] == 0 for r in rows if r["condition"] == "low")
    scores.pop("additive_node_1")
    with pytest.raises(ValueError, match="matching training seeds"):
        summarize.decompose_brier(scores, "gated_node", "additive_node")
