"""Learn an interpretable scalar gain. Only past evidence enters the state."""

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
from .world import sample


class Gain(nn.Module):
    def __init__(self, name, size=16):
        super().__init__()
        self.blind = name.startswith("blind_")
        kind = name.removeprefix("blind_")
        self.encoder = nn.Sequential(
            nn.Linear(2, size), nn.Tanh(), nn.Linear(size, size), nn.Tanh()
        )
        if kind == "gru":
            self.cell = GRUUpdate(size)
        elif kind == "gated_node":
            self.cell = NODEUpdate(size, 1, gated=True)
        elif kind == "mlp":
            self.cell = None
        else:
            raise ValueError(kind)
        self.readout = nn.Linear(size, 1)

    def forward(self, x, context, *, errors=False, clamp_from=None):
        # errors=True replays *observed* prediction errors for one-step behavioral forecasts.
        u = torch.zeros_like(context)
        state = x.new_zeros((len(x), self.readout.in_features))
        if self.blind:
            context = torch.zeros_like(context)
        estimates, gains = [], []
        for t, obs in enumerate(x.unbind(1)):
            if clamp_from is not None and t >= clamp_from:
                u = torch.zeros_like(context)
            error = obs if errors else obs - u
            feature = self.encoder(torch.stack([error.abs() / 3, context], 1))
            state = feature if self.cell is None else self.cell(state, feature)
            gain = self.readout(state).squeeze(1).sigmoid()
            u = gain * error if errors else u + gain * error
            estimates.append(u)
            gains.append(gain)
        return torch.stack(estimates, 1), torch.stack(gains, 1)


def train(seed, cfg, root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in cfg["models"]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed + 10000)
        cues = np.random.default_rng(seed + 50000)
        model = Gain(name)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        losses = []
        for i in range(cfg["steps"]):
            batch = sample(
                rng,
                cfg["batch"] // 2,
                cfg["length"],
                cfg["hazard"],
                cfg["drift"],
                fast=True,
            )
            x, z, c = [
                torch.as_tensor(a, dtype=torch.float32)
                for a in (batch.x, batch.z, batch.context)
            ]
            if "mislabel" in cfg:
                c[cues.random(len(c)) < cfg["mislabel"]] *= -1
            pred, _ = model(x, c)
            loss = (pred - z).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            if i + 1 == int(0.8 * cfg["steps"]):
                opt.param_groups[0]["lr"] *= 0.25
        torch.save(
            {"weights": model.state_dict(), "loss": losses, "seed": seed, "name": name},
            root / f"{name}_{seed}.pt",
        )
        print(name, seed, round(np.mean(losses[-100:]), 4), flush=True)


def load(root, name, seed):
    record = torch.load(
        root / "runs" / f"{name}_{seed}.pt", map_location="cpu", weights_only=True
    )
    if (name, seed) != (record["name"], record["seed"]):
        raise ValueError("Unexpected checkpoint")
    model = Gain(name)
    model.load_state_dict(record["weights"])
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/volatile.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf8"))
    if cfg["batch"] % 2:
        parser.error("Batch size must be even")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    dest = root / "runs"
    dest.mkdir()
    write_json(root / "config.json", {**snapshot_runtime(root), **cfg})
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(partial(train, cfg=cfg, root=dest), cfg["seeds"]))
