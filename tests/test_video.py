"""Sanity checks for paired histories and matched initialization."""

import numpy as np
import pytest
import torch

from intuitive_physics.video.history import matched, schedule
from intuitive_physics.video.report import history_scores, scores, summarize
from intuitive_physics.video.scenes import tests as make_cases
from intuitive_physics.video.train import VideoMemory, evaluate


def test_matched_initial_function():
    models = []
    for mode in ("half_node", "constant_node", "additive_node", "gated_node"):
        torch.manual_seed(7)
        models.append(VideoMemory(mode))
    assert sum(p.numel() for p in models[-1].parameters()) == sum(
        p.numel() for p in models[-2].parameters()
    )
    h, q = torch.randn(4, 8, 160), torch.randn(4, 160)
    expected = models[0](h, q)[0]
    for model in models[1:]:
        torch.testing.assert_close(model(h, q)[0], expected)


@pytest.mark.parametrize("mode", ["gated_node", "gated_euler"])
def test_same_prefix_same_response(mode):
    model = VideoMemory(mode)
    data = evaluate(model, *make_cases(48, 123))
    assert data["diagnostic"].any()
    assert np.all(scores(data)["gate_delta"] == 0)
    assert np.array_equal(data["fake_label"], data["stable_label"])


def test_history_pairs():
    a, b = matched(80, 121)
    assert not torch.equal(a[0][:, :2], b[0][:, :2])
    labels = a[2][:, 5:].numpy().reshape(-1, 6, 3)
    result = history_scores({"label": labels, "back": labels, "new": 1 - labels})
    assert np.all(result["gap"] == 1)
    old, new = (schedule(105, 102, arm) for arm in ("return", "novel"))
    np.testing.assert_array_equal(np.diff(old) != 0, np.diff(new) != 0)
    assert np.sum(old[:, -1] != new[:, -1]) == 42


def test_paired_switch_report_rejects_misaligned_templates(tmp_path):
    cases = make_cases(48, 123)
    data = evaluate(VideoMemory("gated_node"), *cases)
    # Perfect predictions except after a switch, for which all answers are inverted.
    for name in ("stable", "switch"):
        data[name] = data[name + "_label"].astype(float)
    data["switch"] = 1 - data["switch"]
    np.testing.assert_array_equal(scores(data)["switch_cost"], np.ones(48))
    np.savez(tmp_path / "gated_node_1.npz", **data)
    data["cuts"] = np.roll(data["cuts"], 1)
    np.savez(tmp_path / "gated_node_2.npz", **data)
    with pytest.raises(ValueError, match="Unpaired cuts"):
        summarize(tmp_path, tmp_path / "summary", "switch", ["gated_node"])


def test_matched_history_effect_uses_paired_training_arms(tmp_path):
    import csv

    back, _ = matched(24, 121)
    labels = back[2][:, 5:].numpy().reshape(-1, 6, 3)
    for seed in range(1, 6):
        for arm in ("return", "novel"):
            np.savez(
                tmp_path / f"gated_node_{arm}_{seed}.npz",
                label=labels,
                back=labels,
                new=1 - labels if arm == "return" else labels,
            )
    summarize(tmp_path, tmp_path / "summary", "history", ["gated_node"])
    with (tmp_path / "summary/return_minus_novel.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {row["metric"]: float(row["delta"]) for row in rows} == {
        "gap": 1,
        "history_brier_gain": 1,
    }
