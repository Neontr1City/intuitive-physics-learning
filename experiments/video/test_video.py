"""Sanity checks for paired histories and matched initialization."""

import numpy as np
import pytest
import torch
from history import matched, schedule
from report import history_scores, scores
from scenes import tests as make_cases
from train import VideoMemory, evaluate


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
