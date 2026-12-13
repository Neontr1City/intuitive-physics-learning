"""Invariants for test-time gate interventions."""

import numpy as np
import pytest
import torch
from intervene import METHODS, calibrate, donors, mixed_donors, predict
from scenes import tests as make_cases
from train import VideoMemory


def test_shuffle_preserves_schedule_and_template():
    group = np.repeat(np.arange(3), 6)
    idx = donors(group, 2, 57).numpy()
    np.testing.assert_array_equal(np.sort(idx), np.arange(len(idx)))
    np.testing.assert_array_equal(idx[::2] + 1, idx[1::2])
    np.testing.assert_array_equal(group[idx[::2] // 2], group)
    assert (idx != np.arange(len(idx))).all()


@pytest.mark.parametrize("kind", ["gated_node", "gated_euler"])
def test_interventions(kind):
    torch.set_num_threads(1)
    torch.manual_seed(2)
    model = VideoMemory(kind).eval().requires_grad_(False)
    cases, cuts, _ = make_cases(64, 23)
    fixed, means = calibrate(model, cases["stable"])
    torch.testing.assert_close(fixed, torch.zeros_like(fixed))
    assert len(means) == 32
    donors_idx = donors(cuts, 2, 123)
    for learned in (False, True):
        if learned:
            model.cell.gate.weight.normal_(0, 0.25)
        baseline = model(*cases["switch"][:2])[0].sigmoid().numpy()
        backup = {k: v.clone() for k, v in model.state_dict().items()}
        cal = calibrate(model, cases["stable"])
        trace = []
        for method in METHODS:
            pred = predict(model, cases["switch"], method, cal, trace, donors_idx)
            if not learned or method == "intact":
                np.testing.assert_allclose(pred, baseline, atol=1e-6)
            else:
                assert np.max(np.abs(pred - baseline)) > 1e-6
            assert not model.cell.gate._forward_hooks
        for key, value in model.state_dict().items():
            assert torch.equal(value, backup[key])


def test_cross_surface_permutation():
    groups = np.repeat(np.arange(3), 12)
    idx = mixed_donors(groups, 6, 81200).numpy()
    np.testing.assert_array_equal(np.sort(idx), np.arange(len(idx)))
    np.testing.assert_array_equal(groups[idx // 6], np.repeat(groups, 6))
    assert (idx // 6 != np.arange(len(idx)) // 6).all()
    assert (idx % 6 != np.arange(len(idx)) % 6).any()
