"""Replay public cannon-task errors, predicting the next individual placement.

Nassar, Bruckner & Frank (2019), doi:10.5061/dryad.570pf8n. Behavioral file only.
Optional dependency: uv run --with scipy==1.18.1 python -m intuitive_physics.volatile.human ...
"""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

from .scoring import interval, run, save, setup

URL = "https://zenodo.org/records/5034463/files/cannonBehavData_forDryad.zip?download=1"
MD5 = "235fad11706c1b93c7a12b55fcde5757"
# Ten is von Mises concentration. Use the small-angle Gaussian approximation.
DEG = 180 / (np.pi * np.sqrt(10))


def wrap(angle):
    return (angle + 180) % 360 - 180


def read(path):
    from scipy.io import loadmat

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, path)
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != MD5:
        raise ValueError("Wrong behavioral archive")
    people = []
    with ZipFile(path) as z:
        for k in sorted(z.namelist()):
            if not k.startswith("cannonBehavData_forDryad/ADL_") or not k.endswith(
                ".mat"
            ):
                continue
            raw = loadmat(z.open(k), simplify_cells=True)
            conditions = []
            for name in ["DataCP_", "DataOddball_"]:
                (data,) = [v for key, v in raw.items() if key.startswith(name)]
                np.testing.assert_array_equal(
                    data["block"], np.repeat(np.arange(1, 5), 60)
                )
                np.testing.assert_array_equal(data["trial"], np.arange(1, 241))
                p, y = [
                    np.asarray(data[key], float).reshape(4, 60)
                    for key in ("pred", "outcome")
                ]
                error = wrap(y - p)
                update = wrap(np.diff(p, axis=-1))
                np.testing.assert_allclose(
                    abs(error), data["predErr"].reshape(4, 60), atol=1e-7
                )
                np.testing.assert_allclose(
                    abs(update), data["UP"].reshape(4, 60)[:, 1:], atol=1e-7
                )
                conditions.append([error[:, :-1], update])
            people.append(conditions)
    e, u = np.moveaxis(np.array(people), 2, 0)
    if e.shape != (39, 2, 4, 59) or not np.isfinite(e + u).all():
        raise ValueError("Unexpected trial layout")
    return e, u


def fitted_rules(e, u):
    # Each participant, condition and rule uses the same first two blocks.
    def choose(values, pooled=False):
        losses = np.stack(
            [abs(wrap(y[:, :, :2] - u[:, :, :2])).mean((2, 3)) for y in values]
        )
        if pooled:
            losses = np.broadcast_to(losses.mean(axis=2, keepdims=True), losses.shape)
        i, j = np.indices(losses.shape[1:])
        return np.stack(values)[losses.argmin(0), i, j]

    grid = np.linspace(0, 1, 21)
    fixed = [a * e for a in grid]
    rules = {
        "stay": np.zeros_like(e),
        "copy": e,
        "fixed": choose(fixed, True),
        "fixed_cued": choose(fixed),
    }
    # Context-specific rate and correction cap; includes the non-clipped model.
    rules["clipped_cued"] = choose(
        [
            a * np.clip(e, -cap, cap)
            for a in grid
            for cap in [15, 30, 45, 60, 90, 120, 180]
        ]
    )
    # Six-bin error response curve learned from the participant's training blocks.
    b = np.digitize(abs(e), [15, 30, 45, 60, 90])
    q = np.zeros_like(e)
    for i in range(6):
        train = (b == i)[:, :, :2]
        losses = np.stack(
            [(train * abs(wrap((pred - u)[:, :, :2]))).sum((2, 3)) for pred in fixed]
        )
        rate = grid[losses.argmin(0)]
        fallback = np.where(
            train.any((2, 3))[:, :, None, None],
            rate[:, :, None, None] * e,
            rules["fixed_cued"],
        )
        q += np.where(b == i, fallback, 0)
    rules["bins_cued"] = q
    return rules


def gain_slope(e, u, low, high):
    # Least-squares signed slope through origin per individual, excluding near-antipodes.
    use = (abs(e) >= low) & (abs(e) < high)
    den = (use * e**2).sum((2, 3))
    return np.divide(
        (use * e * u).sum((2, 3)), den, out=np.full_like(den, np.nan), where=den > 0
    )


def main(root, path):
    cfg, models = setup(root)
    e, u = read(path)
    dest = root / "human"
    dest.mkdir(exist_ok=False)
    c = np.broadcast_to(np.array([1.0, -1.0])[None, :, None], e.shape[:-1]).reshape(-1)
    rows, slopes, tests = [], [], []
    err = e.reshape(-1, 59) / DEG
    allpred = {k: y[None] for k, y in fitted_rules(e, u).items()}
    for name, nets in models.items():
        for k, labels in [(name, c), ("wrong_" + name, -c)][
            : 1 if name.startswith("blind_") else 2
        ]:
            pred = run(nets, err, labels, errors=True).reshape(len(nets), *e.shape)
            allpred[k] = pred * DEG
    scores = {}
    for name, values in {**allpred, "human": u[None]}.items():
        if name != "human":
            diff = abs(wrap(values - u))[:, :, :, 2:]
            scores[name] = diff.mean((2, 3, 4))
            rows.append(
                {
                    "model": name,
                    "mae": diff.mean(),
                    "cp": diff[:, :, 0].mean(),
                    "ob": diff[:, :, 1].mean(),
                    "after5": diff[..., 5:].mean(),
                }
            )
        # Same observed errors for human and model. Descriptive, not causal.
        small, big = [
            np.stack([gain_slope(e[:, :, 2:], v[:, :, 2:], l, h) for v in values])
            for l, h in [(10, 40), (60, 150)]
        ]
        d = big - small
        valid = np.isfinite(d).all((0, 2))
        slopes.append(
            dict(
                model=name,
                n=int(valid.sum()),
                cp_small=np.nanmean(small[:, :, 0]),
                cp_large=np.nanmean(big[:, :, 0]),
                ob_small=np.nanmean(small[:, :, 1]),
                ob_large=np.nanmean(big[:, :, 1]),
                **interval(d[:, valid, 0] - d[:, valid, 1], cfg),
            )
        )
    for a, b in [
        ("fixed", "fixed_cued"),
        ("fixed_cued", "bins_cued"),
        ("fixed_cued", "gated_node"),
        ("clipped_cued", "gated_node"),
        ("bins_cued", "gated_node"),
        ("mlp", "gated_node"),
        ("gru", "gated_node"),
        ("wrong_gated_node", "gated_node"),
        ("blind_gated_node", "gated_node"),
        ("blind_mlp", "blind_gated_node"),
        ("fixed", "blind_gated_node"),
        ("fixed", "blind_gru"),
    ]:
        delta = scores[a] - scores[b]
        tests.append(
            dict(
                first=a,
                second=b,
                wins_second=int((delta.mean(0) > 0).sum()),
                **interval(delta, cfg),
            )
        )
    save(dest / "mae.csv", rows)
    save(dest / "slopes.csv", slopes)
    save(dest / "contrasts.csv", tests)
    np.savez_compressed(dest / "individual_mae.npz", **scores)
    print("Trial pairs per split:", e[:, :, :2].size)
    print(*rows, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default="data/volatile/cannon.zip")
    args = parser.parse_args()
    main(args.root, args.data)
