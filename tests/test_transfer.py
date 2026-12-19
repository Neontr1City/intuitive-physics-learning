import numpy as np
import pytest
import torch

from intuitive_physics.surprise.data import bank, clips
from intuitive_physics.surprise.evaluate import matching
from intuitive_physics.transfer.audit import episodes
from intuitive_physics.transfer.data import crossed, label, natural
from intuitive_physics.transfer.evaluate import reference, summarize
from intuitive_physics.transfer.order import schedules
from intuitive_physics.transfer.revision import sham
from intuitive_physics.transfer.train import build
from intuitive_physics.volatile.world import GRID


@pytest.fixture(scope="module")
def pool():
    return bank(125, 54)


def test_sensor_endpoints_are_independent_of_the_surface():
    x = clips(np.array([[9.0]]), np.array([[35.0]]), np.zeros((1, 1, 5)), GRID)
    assert (x[:, [0, 4]] == x[:1, [0, 4]]).all()
    assert not np.array_equal(x[0, 2], x[-1, 2])


def test_paired_history_and_pulse_controls():
    cfg = {"pairs": 24, "bank_size": 60, "delays": [6], "pulses": [5], "queries": 5}
    _, _, x, _ = next(matching(102, cfg))
    np.testing.assert_array_equal(x[0, :, :, :-1], x[1, :, :, :-1])
    np.testing.assert_array_equal(x[:, 0, :, 15:], x[:, 1, :, 15:])
    np.testing.assert_array_equal(
        np.sort(x[:, 0, :, :16], axis=2), np.sort(x[:, 1, :, :16], axis=2)
    )


def test_training_prior_changes_only_identity_assignments(pool):
    def batch(prior):
        return natural(np.random.default_rng(123), 120, 9, 6, pool, prior=prior)

    a, b = batch(0.1), batch(0.9)
    for x, y in zip(a[:2], b[:2], strict=True):
        np.testing.assert_array_equal(x[..., 6:], y[..., 6:])
        assert np.any(x[..., :6] != y[..., :6])
    np.testing.assert_array_equal(a[2], b[2])


def test_unseen_combinations_have_opposite_generalization(pool):
    x, q, y = crossed(np.random.default_rng(91), pool, 32, 8)
    np.testing.assert_array_equal(x[0, ..., 6:], x[1, ..., 6:])
    np.testing.assert_array_equal(x[0, :, :, -1], x[1, :, :, -1])
    np.testing.assert_array_equal(x[:, 0, :, :-1], x[:, 1, :, :-1])
    assert (x[..., :6].sum(-1) == 2).all()
    for j in [0, 1]:
        for v in [0, 1]:
            for r in [0, 1]:
                pair = q[:, j, r, 0, :6]
                overlap = (x[v, 0, :, :, :6] * pair[:, None]).sum(-1)
                assert np.max(overlap) == 1
    actual = summarize(y[None], y)
    assert actual["related"].mean() > 0.4
    assert not actual["wrong_axis"].any() and not actual["unrelated"].any()
    assert not actual["unseen_brier"].any()
    # Faster post-impact speed with a heavier projectile.
    assert label(np.array([0.0, 0.0, 0.5]), 0) > label(np.array([0.0, 0.0, -0.25]), 0)


def test_delayed_clues_cannot_change_prefix_or_target_identities(pool):
    x, q, _ = crossed(np.random.default_rng(90), pool, 30, 4, delayed=True)
    np.testing.assert_array_equal(x[0, :, :, :5], x[1, :, :, :5])
    assert not (x[:, :, :, 1:, :6] * x[:, :, :, :1, :6]).any()
    ctrl = sham(x)
    np.testing.assert_array_equal(ctrl[0], ctrl[1])
    np.testing.assert_array_equal(ctrl[..., 6:], x[..., 6:])
    np.testing.assert_array_equal(ctrl[..., :6].sum(3), x[..., :6].sum(3))
    for name, v in schedules(x).items():
        np.testing.assert_array_equal(np.sort(v, axis=3), np.sort(x, axis=3))
        if name in ("late", "balanced"):
            np.testing.assert_array_equal(v[:, :, :, 4], x[:, :, :, 0])
    base = reference(x[0, 0, :, :5], q[:, 0, 0])
    np.testing.assert_allclose(base["adaptive"], base["fixed"], atol=1e-6)


def test_novel_pairs_recombine_seen_identities_without_repeating_a_pair(pool):
    x, q, y, groups = episodes(pool, 67, 80, 4, 0.1)
    assert np.all(sum(groups.values()) == 1)
    pairs = q[:, ::4, :6]
    np.testing.assert_array_equal(
        groups["repeat"], ((x[:, :, None, :6] == pairs[:, None]).all(-1)).any(1)
    )
    for i, j in zip(*np.where(groups["new"]), strict=True):
        assert (x[i, :, :3] @ pairs[i, j, :3]).any()
        assert (x[i, :, 3:6] @ pairs[i, j, 3:6]).any()
    assert y.shape == (80, 9, 4)


@pytest.mark.parametrize("kind", ["grouped", "static", "entity_node"])
def test_renaming_both_axes_preserves_grouped_predictions(kind, pool):
    torch.manual_seed(12)
    net = build(kind)
    x, q, _ = natural(np.random.default_rng(4), 8, 9, 4, pool)
    x, q = torch.from_numpy(x), torch.from_numpy(q)
    perm = [2, 0, 1, 4, 3, 5, 6, 7, 8]
    h = net.encode(x)
    y = net.predict(h, q)
    torch.testing.assert_close(y, net.predict(net.encode(x[..., perm]), q[..., perm]))
    torch.testing.assert_close(y[:, :1], net.predict(h, q[:, :1]))
    if kind == "entity_node":
        assert h[0].shape == (8, 2, 3, 4)
    y.square().mean().backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()
    )
