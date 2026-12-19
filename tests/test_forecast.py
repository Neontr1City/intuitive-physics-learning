import numpy as np
import pytest
import torch

from intuitive_physics.forecast.evaluate import observer
from intuitive_physics.forecast.online import infer, weights
from intuitive_physics.forecast.residual import base, features
from intuitive_physics.forecast.streams import stream
from intuitive_physics.forecast.train import Predictor
from intuitive_physics.volatile.filters import bayes

CFG = {"turn": 0.025, "hazard": 0.14, "drift": 0.72}


def test_online_mixture_never_uses_current_target():
    advantage = np.array([[0.0, 1.0, -1.0, 0.0]])
    w = weights(advantage, 0.5, 1.0)[0]
    assert w[0] == w[1] == 0.5
    assert w[2] > 0.5 and w[3] < 0.5
    x = np.array([[1.0, 3.0, -4.0, 4.0, 2.0, 2.0, 4.0, 2.0]])
    np.testing.assert_allclose(infer(x, CFG, CFG), 0.5)
    fast = {**CFG, "turn": 0.12}
    p = infer(x, CFG, fast)
    np.testing.assert_allclose(p[:, :4], infer(x[:, :4], CFG, fast))
    np.testing.assert_allclose(p, 1 - infer(x, fast, CFG))


def test_switches_change_law_without_resetting_surface():
    rng = np.random.default_rng
    slow, fast = [
        stream(rng(14), 9, 20, {"turn": v, "hazard": 0, "drift": 0}) for v in (0, 1)
    ]
    assert np.all(slow.cp[:9]) and not slow.cp[9:].any()
    assert np.all(fast.cp[:, 1:] != fast.cp[:, :-1])
    assert np.all(slow.z == slow.z[:, :1])
    np.testing.assert_array_equal(fast.x, slow.x)
    a, b = [stream(rng(35), 12, 15, {**CFG, "turn": v}) for v in (0.025, 0.12)]
    np.testing.assert_array_equal(a.rare, b.rare)
    np.testing.assert_array_equal(a.x[a.rare], b.x[b.rare])


def test_observer_matches_static_mixture_and_enumerated_next_mean():
    x = np.random.default_rng(13).normal(size=(5, 9))
    estimate, _ = observer(x, {**CFG, "turn": 0.0})
    np.testing.assert_allclose(estimate, bayes(x, CFG["hazard"], CFG["drift"])[2])
    # First observed value is informative in both regimes. Before the second
    # observation, integrate over the two transition laws including saturation.
    grid = np.arange(-6, 7)
    mass = np.exp(-0.5 * (x[:, :1] - grid) ** 2)
    mass /= mass.sum(1, keepdims=True)
    step = (np.minimum(6, grid + 1) + np.maximum(-6, grid - 1)) / 2
    expected = (1 - CFG["hazard"]) * (
        mass @ (grid + 0.5 * CFG["drift"] * (step - grid))
    )
    _, f = observer(x, CFG)
    np.testing.assert_allclose(f[:, 0], expected)


@pytest.mark.parametrize("kind", ["instant", "window", "gru", "node"])
def test_predictor_causal_reflected_updates(kind):
    torch.manual_seed(23)
    net = Predictor(kind)
    x = torch.randn(8, 9)
    u, g = net(x)
    neg, w = net(-x)
    torch.testing.assert_close(-u, neg)
    torch.testing.assert_close(g, w)
    torch.testing.assert_close(net(x[:, :3])[0], u[:, :3])
    torch.testing.assert_close(net(x, retention=0)[0], net(x, reset=True)[0])
    x[4:, 4:] = x[:4, 4:]
    _, gain = net(x, reset=True, clamp_from=4)
    torch.testing.assert_close(gain[:4, 6:], gain[4:, 6:])


def test_human_features_use_only_available_actions_and_disjoint_calibration():
    rng = np.random.default_rng(6234)
    e, u = rng.normal(size=(2, 3, 2, 4, 12)) * 60
    hit = abs(e) < 20
    initial = base(e, u)
    f = features(e, u, hit, initial)
    changed = u.copy()
    changed[:, :, 2:, 5:] += 45
    alt = base(e, changed)
    np.testing.assert_allclose(initial, alt)
    new = features(e, changed, hit, alt)
    for k in f:
        np.testing.assert_allclose(f[k][:, :, 2, :6], new[k][:, :, 2, :6])
    assert not np.allclose(f["past"][:, :, 2, 6], new["past"][:, :, 2, 6])
    assert not np.allclose(f["substitute"][:, :, 3, 6], new["substitute"][:, :, 3, 6])
    np.testing.assert_allclose(f["past"][:, :, 3, 0], new["past"][:, :, 3, 0])
    changed[:, :, 0] += 15
    np.testing.assert_allclose(base(e, changed)[:, :, 0], initial[:, :, 0])
