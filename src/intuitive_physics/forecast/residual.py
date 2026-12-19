"""Correct individual binned predictions using only information available at response time."""

import argparse
from pathlib import Path

import numpy as np

from ..volatile.human import fitted_rules, read, wrap
from ..volatile.scoring import interval, save
from .behavior import feedback, fields


def base(e, u):
    # Cross-fit training targets at block level; build test features only on blocks 1-2.
    a = fitted_rules(e, u)["bins_cued"]
    for i in range(2):
        j = 1 - i
        ix = [j, j, i]
        a[:, :, i] = fitted_rules(e[:, :, ix], u[:, :, ix])["bins_cued"][:, :, 2]
    return a


def features(e, u, hit, baseline):
    sign = np.where(e < 0, -1.0, 1.0)
    now, past, act = fields(e, u, hit)
    aligned = sign * baseline
    gain = aligned / np.maximum(abs(e), 1e-4)
    current = np.stack([*now, aligned, gain], -1)
    history = np.stack(past + act, -1)
    full = np.concatenate([current, hit[..., None]], -1)
    # Substitute the same participant's previous block at the same trial index.
    # Evaluate on blocks 3 and 4 only. Keep directions aligned within source block.
    previous = np.zeros_like(history)
    previous[:, :, 1:] = history[:, :, :-1]
    actions = [v for i, v in enumerate(act) if i % 4 < 2]
    return {
        "current": current,
        "outcome": full,
        "errors": np.concatenate([full, np.stack(past, -1)], -1),
        "actions": np.concatenate([full, np.stack(actions, -1)], -1),
        "last": np.concatenate([full, np.stack(past[:2] + act[:4], -1)], -1),
        "hits": np.concatenate([full, np.stack(act[3::4], -1)], -1),
        "past": np.concatenate([full, history], -1),
        "substitute": np.concatenate([full, previous], -1),
    }


def predict(e, u, hit):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    initial = base(e, u)
    sign = np.where(e < 0, -1.0, 1.0)
    x = features(e, u, hit, initial)
    output = {k: initial.copy() for k in x}
    output["bins"] = initial
    training = np.broadcast_to(np.arange(e.shape[2])[None, None, :, None] < 2, e.shape)
    fold = np.broadcast_to((np.arange(len(e)) % 5)[:, None, None, None], e.shape)
    with threadpool_limits(limits=1):
        for g in range(5):
            fit = training & (fold != g)
            test = ~training & (fold == g)
            target = wrap(u - initial) * sign
            for name in x:
                if name == "substitute":
                    continue
                m = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    learning_rate=0.07,
                    max_iter=120,
                    max_leaf_nodes=10,
                    early_stopping=False,
                    min_samples_leaf=50,
                    l2_regularization=0.1,
                    random_state=157,
                )
                m.fit(x[name][fit], target[fit])
                for key in ["past", "substitute"] if name == "past" else [name]:
                    correction = m.predict(x[key][test]) * sign[test]
                    output[key][test] += correction
    return output


def main(root, path):
    e, u = read(path)
    h, _ = feedback(path, e)
    dest = root / "behavior"
    out = predict(e, u, h)
    summary, tests = [], []
    errors = {}
    for name, p in out.items():
        a = abs(wrap((p - u)[:, :, 2:]))
        errors[name] = a.mean((1, 2, 3))
        summary.append(
            {
                "model": name,
                "mae": a.mean(),
                "cp": a[:, 0].mean(),
                "ob": a[:, 1].mean(),
                "third": a[:, :, 0].mean(),
                "fourth": a[:, :, 1].mean(),
            }
        )
    for a, b in [
        ("bins", "current"),
        ("bins", "outcome"),
        ("bins", "past"),
        ("current", "outcome"),
        ("current", "past"),
        ("outcome", "past"),
        *(
            (a, b)
            for model in ("hits", "actions", "errors", "last")
            for a, b in [("outcome", model), (model, "past")]
        ),
        ("substitute", "past"),
    ]:
        d = errors[a] - errors[b]
        tests.append(
            dict(
                first=a,
                second=b,
                wins=int((d > 0).sum()),
                **interval(d[None], {"bootstrap": 4000}),
            )
        )
    save(dest / "residual.csv", summary)
    save(dest / "residual_contrasts.csv", tests)
    np.savez_compressed(dest / "residual.npz", **errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default="data/volatile/cannon.zip")
    args = parser.parse_args()
    main(args.root, args.data)
