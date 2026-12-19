"""Train on x[t+1] only. Neither latent surface nor regime is a training label."""

import argparse
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..models.gru import GRUUpdate
from ..models.node import NODEUpdate
from ..runs import snapshot_runtime, write_json
from .streams import stream


class Predictor(nn.Module):
    def __init__(self, kind, size=16):
        super().__init__()
        self.kind = kind
        self.enc = nn.Sequential(
            nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, size), nn.Tanh()
        )
        if kind == "gru":
            self.cell = GRUUpdate(size)
        elif kind == "node":
            self.cell = NODEUpdate(size, 1, gated=True)
        elif kind in ("instant", "window"):
            self.cell = None
        else:
            raise ValueError(kind)
        self.out = nn.Linear(size, 1)

    def forward(self, x, reset=False, *, clamp_from=None, retention=1.0):
        # Location readout is a convex update. Gain has reflection symmetry.
        u = x.new_zeros(len(x))
        h = x.new_zeros(len(x), self.out.in_features)
        last = older = u
        values = []
        gains = []
        for i, obs in enumerate(x.unbind(1)):
            # Probe only. Keep memory, but force the public estimate to zero.
            if clamp_from is not None and i >= clamp_from:
                u = torch.zeros_like(u)
            e = obs - u
            seen = torch.full_like(e, float(i == 0))
            base = [e.abs(), seen * 3]
            prev = [last.abs(), (last + e).abs(), (older + last + e).abs()]
            if self.kind == "instant":
                prev = [torch.zeros_like(e)] * 3
            v = self.enc(torch.stack(base + prev, 1) / 3)
            if self.cell is not None:
                h = self.cell(torch.zeros_like(h) if reset else h * retention, v)
                v = h
            gain = self.out(v).squeeze(-1).sigmoid()
            u = u + gain * e
            older, last = last, e
            values.append(u)
            gains.append(gain)
        return torch.stack(values, 1), torch.stack(gains, 1)


def fit(seed, cfg, root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in cfg["models"]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(130000 + seed)
        model = Predictor(name)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        losses = []
        for i in range(cfg["steps"]):
            s = stream(rng, cfg["batch"] // 2, cfg["length"] + 1, cfg, fast=True)
            x = torch.as_tensor(s.x, dtype=torch.float32)
            u, _ = model(x[:, :-1])
            # Both regimes resample the observed slide from a zero-mean distribution
            # with the same probability. Away from boundaries E[x_next|z] = (1-h)*z.
            loss = ((1 - cfg["hazard"]) * u - x[:, 1:]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            if i + 1 == int(0.8 * cfg["steps"]):
                opt.param_groups[0]["lr"] *= 0.25
        torch.save(
            {"model": model.state_dict(), "seed": seed, "name": name, "loss": losses},
            root / f"{name}_{seed}.pt",
        )
        print(name, seed, round(np.mean(losses[-100:]), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/forecast.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf8"))
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "config.json", {**cfg, **snapshot_runtime(root)})
    (root / "runs").mkdir()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(partial(fit, cfg=cfg, root=root / "runs"), cfg["seeds"]))
