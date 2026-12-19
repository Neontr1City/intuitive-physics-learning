"""Hold motion fixed, change which entity its variation tracks, then test transfer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..surprise.data import bank, sensor
from ..volatile.scoring import interval, save
from ..volatile.world import GRID
from .data import crossed, label, natural
from .train import build


def load(root, cfg, prior=None):
    models = {}
    for kind in cfg["models"]:
        models[kind] = []
        for seed in cfg["seeds"]:
            name = kind if prior is None else f"{kind}_{prior}"
            obj = torch.load(
                root / "runs" / f"{name}_{seed}.pt",
                weights_only=True,
                map_location="cpu",
            )
            m = build(kind)
            m.load_state_dict(obj["model"])
            models[kind].append(m.eval())
    return models


def softmax(x):
    v = np.exp(x - x.max(-1, keepdims=True))
    return v / v.sum(-1, keepdims=True)


def reference(x, q, prior=0.5):
    # Two candidate explanations. Approximate Gaussian sensor
    # likelihood ignores raster quantization. The observer knows the laws.
    a = sensor(x[..., 6:] + 2)
    ll = -0.5 * ((a[..., None] - GRID) / 1.1) ** 2
    potentials = label(q[:, :, None, 6:], GRID)
    probs, logp = [], []
    for s in [slice(0, 3), slice(3, 6)]:
        v = x[:, :, s].transpose(0, 2, 1) @ ll
        logp.append(np.logaddexp.reduce(v, axis=-1).sum(1))
        probs.append(((q[:, :, s] @ softmax(v)) * potentials).sum(-1))
    post = softmax(np.stack(logp, -1) + np.log([prior, 1 - prior]))[:, 0:1]
    table, obj = probs
    uniform = potentials.mean(-1)
    return {
        "prior": uniform,
        "surface": table,
        "object": obj,
        "fixed": prior * table + (1 - prior) * obj,
        "adaptive": post * table + (1 - post) * obj,
        "pooled": (softmax(ll.sum(1))[:, None] * potentials).sum(-1),
    }


@torch.no_grad()
def predict(nets, x, q):
    x, q = torch.from_numpy(x), torch.from_numpy(q)
    out = []
    for m in nets:
        h = m.encode(x)
        out.append(m.predict(h, q).sigmoid().numpy())
    return np.stack(out)


def panel(models, x, q):
    # Flatten arbitrary question shapes, avoiding materializing a huge state tensor.
    n = len(x)
    q = q.reshape(n, -1, 9)
    out = {}
    for j in range(0, n, 256):
        a, b = x[j : j + 256], q[j : j + 256]
        result = {k: v[None] for k, v in reference(a, b).items()}
        result.update({k: predict(nets, a, b) for k, nets in models.items()})
        for k, v in result.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v, 1) for k, v in out.items()}


def summarize(p, y):
    # Predictions and labels have shape [seed, context, anchor, template,
    # query family, other identity, question]. Keep template as the unit.
    shift = (p[:, :, 0] - p[:, :, 1]).mean((-1, -2))
    s, o = shift[:, 0], shift[:, 1]
    gain = s[..., 0] - s[..., 1]
    reverse = o[..., 1] - o[..., 0]
    loss = (p - y[None]) ** 2
    # Counterfactual assignment of the same two anchor outcomes to the two
    # contexts. Reversal through background only, leaving anchor and queries.
    mismatch = (p[:, ::-1] - y[None]) ** 2

    def unseen(v):
        return v[:, :, :, :, :2].mean((1, 2, 4, 5, 6))

    shuffled = (p[:, :, ::-1] - y[None]) ** 2
    relevant = (loss[:, 0, :, :, 0] + loss[:, 1, :, :, 1]) / 2
    other = (loss[:, 0, :, :, 1] + loss[:, 1, :, :, 0]) / 2
    return {
        "table_table": s[..., 0],
        "table_object": s[..., 1],
        "object_table": o[..., 0],
        "object_object": o[..., 1],
        "table_preference": gain,
        "object_preference": reverse,
        "interaction": gain + reverse,
        "related": (s[..., 0] + o[..., 1]) / 2,
        "wrong_axis": (s[..., 1] + o[..., 0]) / 2,
        "unrelated": (s[..., 2] + o[..., 2]) / 2,
        "anchor": (s[..., 3] + o[..., 3]) / 2,
        "unrelated_absolute": np.abs(p[:, :, 0, :, 2] - p[:, :, 1, :, 2]).mean(
            (1, 3, 4)
        ),
        "wrong_absolute": (
            np.abs(p[:, 0, 0, :, 1] - p[:, 0, 1, :, 1])
            + np.abs(p[:, 1, 0, :, 0] - p[:, 1, 1, :, 0])
        ).mean((-1, -2))
        / 2,
        "unseen_brier": unseen(loss),
        "background_cost": unseen(mismatch) - unseen(loss),
        "anchor_cost": unseen(shuffled) - unseen(loss),
        "relevant_brier": relevant.mean((1, 3, 4)),
        "other_brier": other.mean((1, 3, 4)),
    }


def main(root):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    models = load(root, cfg)
    dest = root / "results"
    dest.mkdir(exist_ok=False)
    rows, details, tests = [], [], []
    for seed in cfg["test"]:
        pool = bank(seed + 100, cfg["bank_size"])
        for case, kw in [
            ("standard", {}),
            ("order", {"unordered": True}),
            ("mass", {"mass": 1.5}),
            ("noise", {"noise": 0.6}),
        ]:
            x, q, y = crossed(
                np.random.default_rng(seed), pool, cfg["pairs"], cfg["queries"], **kw
            )
            n = len(q)
            pred = panel(models, x.reshape(4 * n, 9, 9), np.tile(q, (4, 1, 1, 1, 1)))
            scores = {}
            for name, p in pred.items():
                val = summarize(p.reshape(-1, *y.shape), y)
                scores[name] = val["unseen_brier"]
                for key, v in val.items():
                    if case != "standard" and key not in (
                        "interaction",
                        "related",
                        "wrong_axis",
                        "unrelated",
                        "unseen_brier",
                    ):
                        continue
                    rows.append(
                        dict(
                            sample=seed,
                            case=case,
                            model=name,
                            metric=key,
                            **interval(v, cfg),
                        )
                    )
                    if name in models and case == "standard":
                        for s, r in zip(cfg["seeds"], v, strict=True):
                            details.append(
                                {
                                    "sample": seed,
                                    "seed": s,
                                    "model": name,
                                    "metric": key,
                                    "mean": r.mean(),
                                }
                            )
                print(
                    seed,
                    case,
                    name,
                    *(
                        round(float(val[k].mean()), 4)
                        for k in ("related", "wrong_axis", "unrelated", "unseen_brier")
                    ),
                    flush=True,
                )
            for k in ("fixed", "adaptive", "pooled", "gru", "euler"):
                tests.append(
                    dict(
                        sample=seed,
                        case=case,
                        first=k,
                        second="node",
                        **interval(scores[k] - scores["node"], cfg),
                    )
                )
    for seed in cfg["natural"]:
        pool = bank(seed + 100, cfg["bank_size"])
        for mixed in [False, True]:
            case = "mixed" if mixed else "natural"
            x, q, y = natural(
                np.random.default_rng(seed),
                2 * cfg["pairs"],
                cfg["length"],
                cfg["queries"],
                pool,
                mixed,
            )
            pred = panel(models, x, q)
            for name, nets in models.items():
                pred[name + "_swapped"] = predict(nets, np.roll(x, 1, axis=0), q)
            scores = {}
            for name, p in pred.items():
                loss = ((p - y) ** 2).mean(-1)
                scores[name] = loss
                rows.append(
                    dict(
                        sample=seed,
                        case=case,
                        model=name,
                        metric="brier",
                        **interval(loss, cfg),
                    )
                )
            for k in (
                "fixed",
                "adaptive",
                "pooled",
                "prior",
                "node_swapped",
                "gru",
                "euler",
            ):
                tests.append(
                    dict(
                        sample=seed,
                        case=case,
                        first=k,
                        second="node",
                        **interval(scores[k] - scores["node"], cfg),
                    )
                )
            print(
                seed,
                case,
                {k: round(float(v.mean()), 4) for k, v in scores.items()},
                flush=True,
            )
    save(dest / "scores.csv", rows)
    save(dest / "seeds.csv", details)
    save(dest / "comparisons.csv", tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
