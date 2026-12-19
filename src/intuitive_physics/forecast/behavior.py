"""Predict the next recorded adjustment in the public Nassar et al. cannon data.

10.5061/dryad.570pf8n. Never use next-trial feedback or labels as predictors.
"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..volatile.human import fitted_rules, read, wrap
from ..volatile.scoring import interval, save


def feedback(path, e):
    from scipy.io import loadmat

    people = []
    with ZipFile(path) as archive:
        for key in sorted(archive.namelist()):
            if not key.startswith("cannonBehavData_forDryad/ADL_") or not key.endswith(
                ".mat"
            ):
                continue
            data = loadmat(archive.open(key), simplify_cells=True)
            pair = []
            for stem in ["DataCP_", "DataOddball_"]:
                (d,) = [v for k, v in data.items() if k.startswith(stem)]
                pair.append(
                    [
                        np.asarray(d[k], float).reshape(4, 60)[:, :-1]
                        for k in ("hit", "allASS")
                    ]
                )
            people.append(pair)
    hit, width = np.moveaxis(np.array(people), 2, 0)
    np.testing.assert_array_equal(hit, abs(e) < width / 2)
    return hit, width


def shift(x, k):
    y = np.zeros_like(x)
    y[..., k:] = x[..., :-k]
    return y


def fields(e, u, hit):
    direction = np.where(e < 0, -1.0, 1.0)
    now = [
        abs(e),
        np.broadcast_to(np.arange(2)[None, :, None, None], e.shape),
        np.broadcast_to(np.arange(e.shape[-1])[None, None, None, :], e.shape),
    ]
    past = []
    actions = []
    for k in (1, 2, 3):
        prev = shift(e, k)
        last = shift(u, k)
        past.extend([abs(prev), prev * direction])
        actions.extend(
            [last * direction, abs(last), abs(wrap(prev - last)), shift(hit, k)]
        )
    return now, past, actions


def fit_predict(e, u, hit, groups, seed=157):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    now, past, acts = fields(e, u, hit)
    sign = np.where(e < 0, -1.0, 1.0)
    people = np.broadcast_to(np.arange(len(e))[:, None, None, None], e.shape)
    train = np.broadcast_to(np.arange(e.shape[2])[None, None, :, None] < 2, e.shape)
    test = ~train
    # Match all features and learner capacity outside the tested input family.
    sets = {
        "current": now,
        "feedback": now + [hit],
        "errors": now + past,
        "feedback_errors": now + [hit] + past,
        "history": now + [hit] + past + acts,
    }
    result = {}
    for name, features in sets.items():
        with threadpool_limits(limits=1):
            arr = np.stack(features + ([people] if groups == 1 else []), axis=-1)
            out = np.zeros_like(e)
            for group in range(groups):
                held = people % groups == group
                use = train if groups == 1 else train & ~held
                reg = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=135,
                    max_leaf_nodes=12,
                    learning_rate=0.08,
                    min_samples_leaf=35,
                    l2_regularization=0.1,
                    early_stopping=False,
                    categorical_features=[arr.shape[-1] - 1] if groups == 1 else None,
                    random_state=seed,
                )
                reg.fit(arr[use], (sign * u)[use])
                out[test & held] = reg.predict(arr[test & held]) * sign[test & held]
            result[name] = out
    return result


def assess(e, u, h, dest, cfg):
    tests = []
    summary = []
    raw = {}
    bins = fitted_rules(e, u)["bins_cued"]
    for groups in (1, 5):
        estimators = fit_predict(e, u, h, groups)
        label = "personal" if groups == 1 else "new_people"
        if groups == 1:
            estimators["bins"] = bins
        losses = {}
        for name, pred in estimators.items():
            loss = abs(wrap((pred - u)[:, :, 2:]))
            raw[label + "_" + name] = loss
            losses[name] = loss.mean((1, 2, 3))
            summary.append(
                {
                    "split": label,
                    "model": name,
                    "mae": loss.mean(),
                    "cp": loss[:, 0].mean(),
                    "ob": loss[:, 1].mean(),
                    "third": loss[:, :, 0].mean(),
                    "fourth": loss[:, :, 1].mean(),
                }
            )
        comparisons = [
            ("current", "feedback"),
            ("current", "errors"),
            ("feedback", "feedback_errors"),
            ("feedback_errors", "history"),
            ("feedback", "history"),
            ("current", "history"),
        ]
        if groups == 1:
            comparisons.extend(
                [
                    ("bins", k)
                    for k in (
                        "current",
                        "feedback",
                        "errors",
                        "feedback_errors",
                        "history",
                    )
                ]
            )
        for a, b in comparisons:
            diff = losses[a] - losses[b]
            tests.append(
                dict(
                    split=label,
                    first=a,
                    second=b,
                    wins=int((diff > 0).sum()),
                    **interval(diff[None], cfg),
                )
            )
        print(label, {k: round(v.mean(), 4) for k, v in losses.items()}, flush=True)
    save(dest / "mae.csv", summary)
    save(dest / "contrasts.csv", tests)
    np.savez_compressed(dest / "errors.npz", **raw)


def main(root, path):
    e, u = read(path)
    h, _ = feedback(path, e)
    dest = root / "behavior"
    dest.mkdir(exist_ok=False)
    assess(e, u, h, dest, {"bootstrap": 4000})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default="data/volatile/cannon.zip")
    args = parser.parse_args()
    main(args.root, args.data)
