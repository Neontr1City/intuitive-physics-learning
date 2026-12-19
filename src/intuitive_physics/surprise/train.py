"""Train from measured paths and crossing labels. No latent-state targets."""

import argparse
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..forecast.streams import stream
from ..models.gru import GRUUpdate
from ..models.node import NODEUpdate
from ..runs import snapshot_runtime, write_json
from .data import answers, bank, observe, queries


class Collision(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh()
        )
        self.cell = {"node": NODEUpdate(16, 1, gated=True), "gru": GRUUpdate(16)}[kind]
        self.readout = nn.Sequential(nn.Linear(18, 32), nn.Tanh(), nn.Linear(32, 1))

    def states(self, r):
        h = r.new_zeros(len(r), 16)
        history = []
        for v in self.encoder(r - 2).unbind(1):
            h = self.cell(h, v)
            history.append(h)
        return torch.stack(history, 1)

    def predict(self, h, q):
        return self.readout(torch.cat([h, q], -1)).squeeze(-1)


def worker(seed, root, cfg):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pool = np.load(root / "bank.npy")
    for kind in cfg["models"]:
        for arm, rate in zip(["slow", "fast"], cfg["rates"], strict=True):
            rng = np.random.default_rng(690000 + seed)
            torch.manual_seed(seed)
            model = Collision(kind)
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
            losses = []
            for i in range(cfg["steps"]):
                s = stream(
                    rng,
                    cfg["batch"] // 2,
                    cfg["length"],
                    {**cfg, "turn": rate},
                    fast=True,
                )
                r = observe(pool, rng.integers(len(pool), size=s.shown.shape), s.shown)
                q = queries(rng, s.z.shape)
                y = answers(q, s.z)
                h = model.states(torch.from_numpy(r))
                logits = model.predict(h, torch.from_numpy(q))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.from_numpy(y)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 2.0, error_if_nonfinite=True
                )
                opt.step()
                losses.append(loss.item())
                if i + 1 == int(0.8 * cfg["steps"]):
                    opt.param_groups[0]["lr"] *= 0.25
            torch.save(
                {
                    "model": model.state_dict(),
                    "seed": seed,
                    "arm": arm,
                    "kind": kind,
                    "loss": losses,
                },
                root / "runs" / f"{arm}_{kind}_{seed}.pt",
            )
            print(arm, kind, seed, round(float(np.mean(losses[-100:])), 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/surprise.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf8"))
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "runs").mkdir()
    write_json(root / "config.json", {**cfg, **snapshot_runtime(root)})
    np.save(root / "bank.npy", bank(cfg["bank"], cfg["bank_size"]))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(partial(worker, root=root, cfg=cfg), cfg["seeds"]))
