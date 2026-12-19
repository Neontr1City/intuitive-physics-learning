import numpy as np
import torch

from intuitive_physics.volatile.calibration import blend, replay
from intuitive_physics.volatile.discount import decay
from intuitive_physics.volatile.evaluate import collision
from intuitive_physics.volatile.filters import bayes, matrices
from intuitive_physics.volatile.human import DEG, fitted_rules, wrap
from intuitive_physics.volatile.learn import Gain
from intuitive_physics.volatile.mixture import Evidence
from intuitive_physics.volatile.revision import continue_streams, revise
from intuitive_physics.volatile.scoring import run
from intuitive_physics.volatile.shift import noisy_bayes
from intuitive_physics.volatile.world import GRID, TIMES, WEIGHTS, sample, slides


def test_motion_units_and_surface_changes():
    r = np.random.default_rng(3)
    np.testing.assert_allclose(slides(r, GRID, 0), GRID, atol=1e-8)
    np.testing.assert_allclose(WEIGHTS @ (10 + TIMES * 5), 0, atol=1e-8)
    b = sample(r, 32, 9, 1.0, 0.0, sigma=0.0)
    np.testing.assert_allclose(b.x[:32], b.z[:32], atol=1e-7)
    np.testing.assert_allclose(b.x[:32], b.x[32:], atol=1e-7)
    np.testing.assert_array_equal(np.diff(b.z[32:]), 0)
    assert b.rare[:, 1:].all() and not b.rare[:, 0].any()


def test_collision_uses_all_queries_on_each_surface():
    v = np.linspace(23, 34, 12)
    d = v**2 / (2 * (18 + 2 * (GRID[:-1] + 0.5)))
    answers = v**2 / (2 * (18 + 2 * GRID[:, None])) >= d
    exact = (answers[:, None] == answers[None, :]).mean(-1)
    np.testing.assert_allclose(collision(GRID[:, None], GRID[None, :]), exact)


def test_mixed_filter_matches_two_step_enumeration():
    x = np.array([[0.3, -1.2], [5.0, -3.0]])
    cp, ob, q, w = bayes(x, 0.14, 0.72)
    t = matrices(0.14, 0.72)
    np.testing.assert_allclose(t.sum(-1), 1)
    l = np.exp(-0.5 * (x[..., None] - GRID) ** 2)
    a = l[:, 0, :, None] * t[0] * l[:, 1, None, :]
    b = (
        l[:, 0, :, None]
        * t[1]
        * (0.86 * l[:, 1, None, :] + 0.14 * l[:, 1, None, :].mean(-1, keepdims=True))
    )
    expected = (a + b).sum(1)
    np.testing.assert_allclose(q[:, 1], expected @ GRID / expected.sum(1))
    np.testing.assert_allclose(w[:, 1], a.sum((1, 2)) / expected.sum(1))
    np.testing.assert_allclose(noisy_bayes(cp, ob, w, np.array([-1.0, 1.0]), 0.5), q)
    np.testing.assert_allclose(w[:, 0], 0.5)


def test_causal_updates_and_clamp():
    x = torch.randn(4, 10)
    c = torch.ones(4)
    x[1:, 5:] = x[0, 5:]
    for name in ["blind_gru", "blind_gated_node", "blind_mlp"]:
        m = Gain(name)
        y = m(x, c)[0]
        torch.testing.assert_close(m(x, -c)[0], y)
        torch.testing.assert_close(m(x[:, :4], c)[0], y[:, :4])
        errors = x - torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
        torch.testing.assert_close(m(errors, c, errors=True)[1], m(x, c)[1])
        if name == "blind_mlp":
            v = m(x, c, clamp_from=5)[0]
            torch.testing.assert_close(v[:, 5:], v[:1, 5:].expand(4, 5))


def test_personal_rates_and_no_holdout_leakage():
    e = np.full((3, 2, 4, 12), 40.0)
    u = e * np.array([0.1, 0.5, 0.85])[:, None, None, None]
    np.testing.assert_allclose(fitted_rules(e, u)["fixed"], u)
    changed = u.copy()
    changed[:, :, 2:] = 150
    for k, v in fitted_rules(e, changed).items():
        np.testing.assert_array_equal(v, fitted_rules(e, u)[k])
    np.testing.assert_array_equal(blend(e, u, e)[0], blend(e, changed, e)[0])
    np.testing.assert_array_equal(wrap(np.array([-350.0, 359.0, 361.0])), [10, -1, 1])


def test_donor_receives_only_past_errors():
    m = Gain("gru")
    e = np.random.default_rng(234).normal(size=(3, 2, 4, 9)) * 31
    a = replay(m, e, (0, 1))
    ctx = np.tile([1.0] * 4 + [-1.0] * 4, 3)

    full = run([m], e.reshape(-1, 9) / DEG, ctx, errors=True) * DEG
    np.testing.assert_allclose(a[0], full.reshape(e.shape), atol=0.0001)
    np.testing.assert_allclose(a[0, ..., 0], a[1, ..., 0], atol=1e-5)
    e[0, ..., 4:] += 20
    b = replay(m, e, (0, 1))
    np.testing.assert_array_equal(a[1, 1, ..., :5], b[1, 1, ..., :5])


def test_revision_does_not_look_ahead_or_repeat_the_prior():
    net = Evidence()
    x = torch.randn(4, 16)
    torch.testing.assert_close(net(x)[:, :8], net(x[:, :8]))
    torch.testing.assert_close(net(x, 1).cumsum(-1), net(x))
    score = np.zeros((1, 2, 4))
    p = revise(score, np.array([1.0, -1.0]), 0.15, 0.03)
    discounted = decay(score, np.array([1.0, -1.0]), 0.15, 1.0)
    np.testing.assert_allclose(discounted[0, 0], 0.85)
    np.testing.assert_allclose(discounted[0, 1], 0.15)
    np.testing.assert_allclose(
        decay(score, np.array([1.0, -1.0]), 0.15, 0.94)[..., 0], p[..., 0]
    )
    np.testing.assert_allclose(p[0, :, 0], [0.85, 0.15])
    np.testing.assert_allclose(p[..., 1:], 0.03 + 0.94 * p[..., :-1])
    score[..., 3] = 1
    np.testing.assert_array_equal(
        revise(score, np.array([1.0, -1.0]), 0.15, 0.03)[..., :3], p[..., :3]
    )


def test_continuation_has_no_forced_jump_or_observation_leak():
    flows = continue_streams({"pairs": 48, "hazard": 1.0, "drift": 0.0}, 32456)
    _, first = next(flows)
    prefix = first.z[:, :36].copy()
    x = first.x.copy()
    _, second = next(flows)
    np.testing.assert_array_equal(second.z[:, :36], prefix)
    np.testing.assert_array_equal(x, second.x)
    np.testing.assert_array_equal(np.diff(second.z[:48, 35:], axis=1), 0)
