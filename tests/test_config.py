from dataclasses import asdict
from pathlib import Path

import pytest

from intuitive_physics.config import RunConfig, load_config
from intuitive_physics.experiment import parse_args

ROOT = Path(__file__).resolve().parents[1]


def test_original_defaults_and_explicit_overrides():
    assert asdict(load_config()) == asdict(RunConfig())
    assert RunConfig(["node"]).models == ["node"]
    args = parse_args(
        [
            "--config",
            str(ROOT / "configs/first_version.toml"),
            "--output",
            "unused",
            "--models",
            "node",
            "--steps",
            "7",
            "--node-substeps",
            "2",
        ]
    )
    assert args.models == ["node"]
    assert args.steps == 7
    assert args.node_substeps == 2
    assert args.seeds == [0, 1, 2, 3, 4]
    assert args.test_split == 31
    assert args.batch_size == 64


def test_typo_rejected_instead_of_silently_using_default(tmp_path):
    path = tmp_path / "invalid.toml"
    path.write_text("[train]\nlearning_rae = 0.1\n")
    with pytest.raises(ValueError, match="learning_rae"):
        load_config(path)


@pytest.mark.parametrize(
    "overrides",
    [
        {"test_split": 20},
        {"episodes": 65},
        {"validation_episodes": 1},
        {"node_substeps": 0},
        {"lr": float("nan")},
        {"steps": True},
        {"models": ["gru", "gru"]},
        {"seeds": [0, 0]},
    ],
)
def test_invalid_protocol_or_overwriting_runs_rejected(overrides):
    with pytest.raises(ValueError):
        load_config(overrides=overrides)


def test_local_check_configuration():
    config = load_config(ROOT / "configs/local_check.toml")
    assert config.purpose == "engineering"
    assert config.models == ["gru", "node", "euler"]
    assert config.seeds == [0, 1]
    assert (config.steps, config.batch_size, config.per_task) == (100, 64, 24)
    assert (config.validation_episodes, config.episodes, config.test_split) == (
        128,
        256,
        30,
    )


def test_smoke_and_comparison_select_baseline_models():
    smoke = load_config(ROOT / "configs/smoke.toml")
    comparison = load_config(ROOT / "configs/first_version.toml")
    assert smoke.models == comparison.models == ["gru", "node", "euler"]
    assert smoke.steps == 2
    assert comparison.steps == 3000


@pytest.mark.parametrize(
    "filename, models",
    [
        ("gated_pilot.toml", ["gated_node", "gated_euler"]),
        ("node_controls.toml", ["half_node", "constant_node"]),
        ("node_capacity.toml", ["additive_node"]),
    ],
)
def test_development_pilots_keep_the_formal_protocol(filename, models):
    pilot = load_config(ROOT / "configs" / filename)
    formal = load_config(ROOT / "configs/first_version.toml")
    assert asdict(pilot) == {**asdict(formal), "models": models, "seeds": [0, 1]}


def test_node_confirmation_adds_only_missing_seeds_and_changes_test_split():
    confirmation = load_config(ROOT / "configs/node_confirmation.toml")
    formal = load_config(ROOT / "configs/first_version.toml")
    assert asdict(confirmation) == {
        **asdict(formal),
        "models": ["gated_node", "additive_node"],
        "seeds": [2, 3, 4],
        "test_split": 32,
    }
