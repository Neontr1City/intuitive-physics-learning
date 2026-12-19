"""Learn local evidence for two parallel hypotheses. Test persistence and reversals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .filters import bayes
from .scoring import interval, run, save, setup
from .shift import mean_pairs, noisy_bayes
from .world import sample


class Evidence(nn.Module):
    """Accumulate evidence from local patterns, not the supplied cue."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x, window=None):
        # Three displacements tell a persistent step from a transient spike.
        d = torch.diff(x, dim=1, prepend=x[:, :1])
        triple = nn.functional.pad(d, (2, 0)).unfold(1, 3, 1)
        features = torch.cat([abs(triple), abs(triple.sum(-1, keepdim=True))], -1) / 3
        scores = self.score(features).squeeze(-1)
        history = scores.cumsum(-1)
        if window is not None:
            history = history - nn.functional.pad(history, (window, 0))[:, : x.shape[1]]
        return history


def train_router(seed, cfg, dest):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 60000)
    net = Evidence()
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(800):
        b = sample(rng, 96, 24, cfg["hazard"], cfg["drift"], fast=True)
        y = torch.tensor(b.context > 0, dtype=torch.float32)
        logits = net(torch.tensor(b.x, dtype=torch.float32))
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y[:, None].expand_as(logits)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.save(net.state_dict(), dest / f"router_{seed}.pt")
    return net.eval()


def streams(cfg):
    for label, seed, noise in [
        ("steady", 321007, 1.0),
        ("reversal", 321008, 1.0),
        ("noise", 321009, 2.0),
    ]:
        b = sample(
            np.random.default_rng(seed),
            cfg["pairs"],
            72,
            cfg["hazard"],
            cfg["drift"],
            sigma=noise,
        )
        if label == "reversal":
            # The two matched environments exchange streams. Same initial cue throughout.
            for v in [b.x, b.z, b.rare]:
                v[:, 36:] = np.roll(v[:, 36:], cfg["pairs"], axis=0)
        yield label, b


@torch.no_grad()
def router_output(routers, x, window):
    t = torch.as_tensor(x, dtype=torch.float32)
    return np.stack([net(t, window).numpy() for net in routers])


def main(root):
    cfg, models = setup(root)
    cfg2, uncertain = setup(root / "unreliable")
    p = cfg2["mislabel"]
    dest = root / "mixture"
    dest.mkdir(exist_ok=False)
    routers = [train_router(seed, cfg, dest) for seed in cfg["seeds"]]
    rows, checks = [], []
    for case, b in streams(cfg):
        print(case, flush=True)
        cp, ob, _, w = bayes(b.x, cfg["hazard"], cfg["drift"])
        logits = {
            k: router_output(routers, b.x, window)
            for k, window in [("sum", None), ("recent", 12)]
        }
        nets = models["gated_node"]
        pos = run(nets, b.x, np.ones(len(b.x)))
        neg = run(nets, b.x, -np.ones(len(b.x)))
        scores = {}
        prob = {}
        for sign in [1, -1]:
            c = sign * b.context
            predictions = {
                "joint": run(uncertain["gated_node"], b.x, c),
                "joint_gru": run(uncertain["gru"], b.x, c),
                "bayes": noisy_bayes(cp, ob, w, c, p)[None],
                "static": np.where(c[None, :, None] > 0, 1 - p, p) * pos
                + np.where(c[None, :, None] > 0, p, 1 - p) * neg,
            }
            for name, ls in logits.items():
                weights = 1 / (
                    1
                    + np.exp(
                        -np.clip(ls + np.log((1 - p) / p) * c[None, :, None], -60, 60)
                    )
                )
                predictions[name] = weights * pos + (1 - weights) * neg
                prob[name, sign] = weights
            for name, pred in predictions.items():
                for i, j in [(0, 24), (24, 36), (36, 48), (48, 72)]:
                    cost = mean_pairs(((pred - b.z) ** 2)[..., i:j].mean(-1))
                    scores[name, sign, i] = cost
                    hit = None
                    if name in logits:
                        truth = (
                            -1 if case == "reversal" and i >= 36 else 1
                        ) * b.context
                        hit = (
                            (prob[name, sign][..., i:j] > 0.5)
                            == (truth[None, :, None] > 0)
                        ).mean()
                    rows.append(
                        {
                            "case": case,
                            "cue": sign,
                            "model": name,
                            "start": i + 1,
                            "end": j,
                            "mse": cost.mean(),
                            "regime_accuracy": hit,
                        }
                    )
        for i in [0, 36, 48]:
            for a, k in [
                ("static", "sum"),
                ("joint", "sum"),
                ("joint_gru", "sum"),
                ("sum", "recent"),
                ("sum", "bayes"),
            ]:
                diff = sum(
                    rate * (scores[a, s, i] - scores[k, s, i])
                    for s, rate in [(1, 1 - p), (-1, p)]
                )
                checks.append(
                    dict(
                        case=case, start=i + 1, first=a, second=k, **interval(diff, cfg)
                    )
                )
        np.savez_compressed(dest / f"{case}.npz", **logits)
    save(dest / "scores.csv", rows)
    save(dest / "contrasts.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
