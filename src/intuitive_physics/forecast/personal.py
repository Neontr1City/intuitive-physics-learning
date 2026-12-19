"""Cross-fitted individual response profiles and a same-person history substitution."""

import argparse
from pathlib import Path

import numpy as np

from ..volatile.human import fitted_rules, read, wrap
from ..volatile.scoring import interval, save
from .behavior import feedback, fields


def profiles(e, u):
    # Block 1 predicts block 2 and vice versa for training people only.
    # The two evaluation blocks share the same frozen profile from 1 and 2.
    output = []
    for train in [[1], [0], [0, 1], [0, 1]]:
        err = e[:, :, train].reshape(len(e), 2, -1)
        move = u[:, :, train].reshape(err.shape)
        g = np.divide(move, err, out=np.zeros_like(move), where=abs(err) > 1)
        ok = abs(err) > 5
        summary = []
        for low, high in [
            (0, 180.01),
            (0, 15),
            (15, 30),
            (30, 45),
            (45, 60),
            (60, 90),
            (90, 180.01),
        ]:
            use = ok & (abs(err) >= low) & (abs(err) < high)
            total = use.sum(-1)
            for quantity in [
                np.clip(g, 0, 1),
                (abs(move) < 0.1),
                (abs(wrap(move - err)) <= 3),
            ]:
                summary.append((quantity * use).sum(-1) / (total + 0.01))
            summary.append(total)
        output.append(np.stack(summary, -1))
    return np.stack(output, 2)


def design(e, u, hit):
    now, past, acts = fields(e, u, hit)
    person = profiles(e, u)
    traits = np.broadcast_to(person[..., None, :], (*e.shape, person.shape[-1]))
    # Distinguish recent evidence, past actions, and unrelated previous-block states.
    current = np.concatenate([np.stack(now + [hit], -1), traits], -1)
    history = np.stack(past + acts, -1)
    old = np.zeros_like(history)
    old[:, :, 1:] = history[:, :, :-1]
    return {
        "profile": current,
        "prior_errors": np.concatenate([current, np.stack(past, -1)], -1),
        "actual": np.concatenate([current, history], -1),
        "substitute": np.concatenate([current, old], -1),
    }


def predictions(e, u, hit):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    sign = np.where(e < 0, -1.0, 1.0)
    feat = design(e, u, hit)
    output = {name: np.zeros_like(e) for name in feat}
    train = np.broadcast_to(np.arange(4)[None, None, :, None] < 2, e.shape)
    fold = np.broadcast_to((np.arange(len(e)) % 5)[:, None, None, None], e.shape)
    with threadpool_limits(limits=1):
        for group in range(5):
            use = (fold != group) & train
            test = (fold == group) & ~train
            for name in ["profile", "prior_errors", "actual"]:
                reg = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=135,
                    max_leaf_nodes=12,
                    learning_rate=0.08,
                    min_samples_leaf=35,
                    l2_regularization=0.1,
                    early_stopping=False,
                    random_state=157,
                )
                reg.fit(feat[name][use], (sign * u)[use])
                for k in [name, "substitute"] if name == "actual" else [name]:
                    output[k][test] = reg.predict(feat[k][test]) * sign[test]
    return output


def main(root, path):
    e, u = read(path)
    h, _ = feedback(path, e)
    dest = root / "behavior"
    people = predictions(e, u, h)
    people["bins"] = fitted_rules(e, u)["bins_cued"]
    rows, tests = [], []
    errors = {}
    for name, p in people.items():
        a = abs(wrap((p - u)[:, :, 2:]))
        errors[name] = a.mean((1, 2, 3))
        rows.append(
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
        ("bins", "profile"),
        ("bins", "actual"),
        ("profile", "actual"),
        ("profile", "prior_errors"),
        ("prior_errors", "actual"),
        ("substitute", "actual"),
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
    save(dest / "personal.csv", rows)
    save(dest / "personal_contrasts.csv", tests)
    np.savez_compressed(dest / "personal.npz", **errors)
    print(rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default="data/volatile/cannon.zip")
    args = parser.parse_args()
    main(args.root, args.data)
