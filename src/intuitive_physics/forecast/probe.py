"""For identical final observations, how much does the order of earlier ones matter?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..volatile.memory import sequences
from ..volatile.scoring import interval, save
from .evaluate import load


@torch.no_grad()
def effect(nets, prefix, tail, delay, pulse, retention=1.0):
    n = len(tail)
    x = np.c_[
        prefix.reshape(2 * n, -1),
        np.tile(tail[:, :delay], (2, 1)),
        np.full(2 * n, pulse),
    ]
    x = torch.tensor(x, dtype=torch.float32)
    g = np.stack(
        [
            net(x, clamp_from=prefix.shape[-1], retention=retention)[1][:, -1].numpy()
            for net in nets
        ]
    )
    return g[:, :n], g[:, n:]


def main(root):
    torch.set_num_threads(1)
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    models = {"slow": load(root, cfg), "fast": load(root / "fast", cfg)}
    cases, tail = sequences({**cfg, "probe": 678012})
    prefix = cases["paired"]
    # Three identical observations already equate both previous errors and
    # the estimate. Both conditions end the 16-item prefix on the same item.
    rows = []
    for name in cfg["models"]:
        if name == "instant":
            continue
        for delay in [3, 6, 12, 24, 48]:
            for pulse in [1.0, 5.0]:
                meta = {"model": name, "delay": delay, "pulse": pulse}
                gaps = {}
                for key, group in models.items():
                    first, second = effect(group[name], prefix, tail, delay, pulse)
                    d = gaps[key] = first - second
                    rows.append(
                        dict(
                            **meta,
                            training=key,
                            cluster=first.mean(),
                            scattered=second.mean(),
                            **interval(d, cfg),
                        )
                    )
                rows.append(
                    dict(
                        **meta,
                        training="slow_minus_fast",
                        cluster="",
                        scattered="",
                        **interval(gaps["slow"] - gaps["fast"], cfg),
                    )
                )
        print(name, "complete", flush=True)
    save(root / "history" / "probe.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
