"""No clamping. Compare four matched continuations and ordinary test streams."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..forecast.evaluate import load, observer
from ..forecast.streams import stream
from ..volatile.scoring import interval, save
from ..volatile.shift import mean_pairs
from .data import answers, bank, observe, queries, sensor
from .train import Collision


def models(root, cfg, kind, arm):
    group = []
    for seed in cfg["seeds"]:
        obj = torch.load(
            root / "runs" / f"{arm}_{kind}_{seed}.pt",
            map_location="cpu",
            weights_only=True,
        )
        net = Collision(kind)
        net.load_state_dict(obj["model"])
        group.append(net.eval())
    return group


def matching(seed, cfg):
    n = cfg["pairs"]
    rng = np.random.default_rng(seed)
    pool = bank(seed + 100, cfg["bank_size"])
    # The last prefix clip is identical as well. Counterbalance orientation.
    z = np.repeat([-4, 0, 4], [4, 8, 4]) * rng.choice([-1, 1], size=(n, 1))
    order = [4, 0, 5, 12, 6, 1, 7, 13, 8, 2, 9, 14, 10, 3, 11, 15]
    idx = rng.integers(len(pool), size=(n, 17 + max(cfg["delays"])))
    v = observe(pool, idx[:, :16], z)
    prefix = np.stack([v, v[:, order]])
    tail = observe(pool, idx[:, 16:-1], np.zeros_like(idx[:, 16:-1]))
    q = queries(rng, (n, cfg["queries"]))
    for delay in cfg["delays"]:
        for pulse in cfg["pulses"]:
            pair = []
            for sign in [-1, 1]:
                final = observe(pool, idx[:, -1:], np.full((n, 1), sign * pulse))
                end = np.concatenate([tail[:, :delay], final], 1)
                pair.append(np.concatenate([prefix, np.stack([end, end])], 2))
            yield delay, pulse, np.stack(pair), q


def response(r, q, group, task, cfg):
    # [pulse sign, order, template, time, 3]. Subtract predictions for opposite
    # pulses after identical histories to remove pre-existing level differences.
    n = len(q)
    clips = torch.from_numpy(r.reshape(4 * n, -1, 3))
    if task == "collision":
        question = torch.from_numpy(np.tile(q, (4, 1, 1)))
        pred = []
        for m in group:
            h = m.states(clips)[:, -1]
            h = h[:, None].expand(-1, question.shape[1], -1)
            pred.append(m.predict(h, question).sigmoid().mean(1).numpy())
        values = np.stack(pred)
        low, high = values.reshape(-1, 2, 2, n).transpose(1, 0, 2, 3)
        return low - high
    x = sensor(clips.numpy())
    if task == "bayes":
        values = observer(x, cfg)[1][None, :, -1]
    else:
        values = np.stack(
            [m(torch.tensor(x, dtype=torch.float32))[0][:, -1].numpy() for m in group]
        ) * (1 - cfg["hazard"])
    low, high = values.reshape(-1, 2, 2, n).transpose(1, 0, 2, 3)
    return high - low


@torch.no_grad()
def main(root, forecast):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    arms = ["slow", "fast"]
    groups = {}
    for arm, p in zip(arms, [forecast, forecast / "fast"], strict=True):
        old = json.loads((p / "config.json").read_text(encoding="utf8"))
        nets = load(p, old)
        groups[arm] = {("forecast", k): v for k, v in nets.items() if k != "instant"}
        groups[arm]["bayes", "observer"] = None
        for k in cfg["models"]:
            groups[arm]["collision", k] = models(root, cfg, k, arm)
    dest = root / "paired"
    dest.mkdir(exist_ok=False)
    probes, results, checks = [], [], []
    for seed in cfg["probe"]:
        for delay, pulse, r, q in matching(seed, cfg):
            for task, kind in groups["slow"]:
                gaps = []
                for arm, rate in zip(arms, cfg["rates"], strict=True):
                    g = response(
                        r, q, groups[arm][task, kind], task, {**cfg, "turn": rate}
                    )
                    d = g[:, 0] - g[:, 1]
                    gaps.append(d)
                    probes.append(
                        dict(
                            sample=seed,
                            task=task,
                            model=kind,
                            delay=delay,
                            pulse=pulse,
                            arm=arm,
                            cluster=g[:, 0].mean(),
                            scattered=g[:, 1].mean(),
                            **interval(d, cfg),
                        )
                    )
                probes.append(
                    dict(
                        sample=seed,
                        task=task,
                        model=kind,
                        delay=delay,
                        pulse=pulse,
                        arm="interaction",
                        cluster="",
                        scattered="",
                        **interval(gaps[0] - gaps[1], cfg),
                    )
                )
                if delay == 6 and pulse == 5:
                    print(seed, task, kind, probes[-1], flush=True)
        save(dest / "probe.csv", probes)
    for seed in cfg["test"]:
        costs = {}
        pool = bank(seed + 100, cfg["bank_size"])
        for rate in cfg["rates"]:
            rng = np.random.default_rng(seed)
            s = stream(
                rng, cfg["pairs"], cfg["length"], {**cfg, "turn": rate}, fast=True
            )
            clips = observe(pool, rng.integers(len(pool), size=s.shown.shape), s.shown)
            q = queries(rng, (*s.z.shape, 3))
            y = answers(q, s.z[..., None])
            for kind in cfg["models"]:
                for arm in arms:
                    predictions = []
                    for net in groups[arm]["collision", kind]:
                        h = net.states(torch.from_numpy(clips))
                        v = net.predict(
                            h[:, :, None].expand(-1, -1, 3, -1), torch.from_numpy(q)
                        )
                        predictions.append(v.sigmoid().numpy())
                    p = np.stack(predictions)
                    loss = ((p - y) ** 2).mean(-1)
                    costs[rate, arm, kind] = mean_pairs(loss.mean(-1))
                    row = {
                        "sample": seed,
                        "turn": rate,
                        "model": kind,
                        "training": arm,
                        "brier": loss.mean(),
                        "accuracy": ((p > 0.5) == y).mean(),
                    }
                    for tag, mask in [
                        ("persistent", s.rare & s.cp),
                        ("exception", s.rare & ~s.cp),
                    ]:
                        row[tag] = loss[:, mask].mean()
                    results.append(row)
        for kind in cfg["models"]:
            d = [costs[r, "slow", kind] - costs[r, "fast", kind] for r in cfg["rates"]]
            for tag, diff in [
                ("slow", d[0]),
                ("fast", d[1]),
                ("interaction", d[1] - d[0]),
            ]:
                checks.append(
                    dict(sample=seed, model=kind, test=tag, **interval(diff, cfg))
                )
    save(dest / "natural.csv", results)
    save(dest / "contrasts.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--forecast", type=Path, default="outputs/forecast")
    args = parser.parse_args()
    main(args.root, args.forecast)
