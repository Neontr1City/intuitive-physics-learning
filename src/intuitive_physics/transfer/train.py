"""Fit a shared recurrent state and an unrestricted collision readout."""

import argparse
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..models.learner import Learner
from ..runs import snapshot_runtime, write_json
from ..surprise.data import bank
from .data import natural
from .grouped import EntityNODE, Grouped


class Transfer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(9, 48), nn.Tanh(), nn.Linear(48, 24), nn.Tanh()
        )
        self.cell = Learner(
            "gru" if kind == "gru" else "gated_" + kind, state_dim=24
        ).update
        self.readout = nn.Sequential(
            nn.Linear(33, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def encode(self, x):
        h = x.new_zeros(len(x), 24)
        for v in self.encoder(x).unbind(1):
            h = self.cell(h, v)
        return h

    def predict(self, h, q):
        return self.readout(
            torch.cat([h[:, None].expand(-1, q.shape[1], -1), q], -1)
        ).squeeze(-1)


def build(kind):
    if kind == "entity_node":
        return EntityNODE()
    if kind in ("grouped", "static"):
        return Grouped(adaptive=kind == "grouped")
    return Transfer(kind)


def worker(job, root, cfg):
    seed, prior = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pool = np.load(root / "bank.npy")
    for kind in cfg["models"]:
        torch.manual_seed(seed)
        model = build(kind)
        rng = np.random.default_rng(710000 + seed)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        losses = []
        for i in range(cfg["steps"]):
            x, q, y = map(
                torch.from_numpy,
                natural(rng, cfg["batch"], cfg["length"], 6, pool, prior=prior),
            )
            logits = model.predict(model.encode(x), q)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            if i + 1 == int(0.8 * cfg["steps"]):
                opt.param_groups[0]["lr"] *= 0.25
        name = kind if prior is None else f"{kind}_{prior}"
        torch.save(
            {
                "model": model.state_dict(),
                "kind": kind,
                "seed": seed,
                "loss": losses,
                "prior": prior,
            },
            root / "runs" / f"{name}_{seed}.pt",
        )
        print(name, seed, round(float(np.mean(losses[-100:])), 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/transfer.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf8"))
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "runs").mkdir()
    write_json(root / "config.json", {**cfg, **snapshot_runtime(root)})
    np.save(root / "bank.npy", bank(cfg["bank"], cfg["bank_size"]))
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        jobs = [(s, p) for p in cfg.get("priors", [None]) for s in cfg["seeds"]]
        list(executor.map(partial(worker, root=root, cfg=cfg), jobs))
