"""Summaries and paired intervals for memory_trace and memory_transfer."""

import csv
import json
from pathlib import Path

import numpy as np
from memory_trace import ARMS, GAPS, MODES, OUT, PHASES

DEST = Path("docs/video/memory")


def save(name, rows):
    with (DEST / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def interval(v):
    # Crossed bootstrap. Sample seeds and whole paired templates, not individual clips.
    rng = np.random.default_rng(64000)
    means = []
    for _ in range(10):
        values = v[rng.integers(len(v), size=(100, len(v)))].mean(1)
        means.extend(
            np.take_along_axis(
                values, rng.integers(v.shape[1], size=values.shape), 1
            ).mean(1)
        )
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "delta": v.mean(),
        "lo": lo,
        "hi": hi,
        "positive": int((v.mean(1) > 0).sum()),
    }


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    table = {}
    rows = []
    for mode in MODES:
        for arm in ARMS:
            phases = PHASES if mode.startswith("gated") else ("intact",)
            for phase in (*phases, "cross"):
                seeds = []
                for seed in range(1, 6):
                    with np.load(OUT / f"{mode}_{arm}_{seed}_{phase}.npz") as f:
                        seeds.append(dict(f))
                for step in ["count", "-1", "0", *map(str, GAPS)]:
                    metrics = {
                        k.split("__")[1]: np.stack([d[k] for d in seeds])
                        for k in seeds[0]
                        if k.startswith(step + "__")
                    }
                    if not metrics:
                        continue
                    table[mode, arm, phase, step] = metrics
                    for s in range(6):
                        row = {
                            "model": mode,
                            "training": arm,
                            "phase": phase,
                            "step": step,
                            "seed": s + 1 if s < 5 else "mean",
                        }
                        row.update(
                            {
                                m: (v[s].mean() if s < 5 else v.mean())
                                for m, v in metrics.items()
                            }
                        )
                        rows.append(row)
    save("means.csv", [r for r in rows if r["seed"] == "mean"])
    save("seeds.csv", [r for r in rows if r["seed"] != "mean"])
    pairs = []

    def contrast(left, right, metric, other=None):
        a = table[left][metric]
        b = table[right][other or metric] if right else 1 / 3
        pairs.append(
            {
                "left": "/".join(left),
                "right": "/".join(right) if right else "chance",
                "metric": metric,
                "other": other or metric,
                **interval(a - b),
            }
        )

    for m in MODES:
        for gap in ("3", "12"):
            for phase in ("intact", "cross"):
                for metric in (
                    "old" if phase == "intact" else "refit",
                    "gap",
                    "shift",
                    "back",
                    "new",
                ):
                    contrast(
                        (m, "return", phase, gap), (m, "novel", phase, gap), metric
                    )
            for a in ARMS:
                key = (m, a, "intact", gap)
                cross = (m, a, "cross", gap)
                contrast(key, None, "old")
                contrast(cross, cross, "refit", "fixed")
                if m in ("gated_node", "gated_euler"):
                    for phase in PHASES[1:]:
                        for metric in ("old", "gap", "back", "new", "shift"):
                            contrast((m, a, phase, gap), key, metric)
                if m == "slots":
                    for metric in (
                        "old",
                        "gap",
                        "back",
                        "new",
                        "back_brier",
                        "new_brier",
                    ):
                        contrast(key, ("gru", a, "intact", gap), metric)
        for a in ARMS:
            contrast((m, a, "intact", "0"), (m, a, "intact", "-1"), "old")
            contrast((m, a, "intact", "12"), (m, a, "intact", "0"), "old")
            contrast((m, a, "intact", "count"), None, "change")
    save("contrasts.csv", pairs)
    dashboard = [
        {k: float(v) if isinstance(v, np.generic) else v for k, v in r.items()}
        for r in rows
        if r["seed"] == "mean"
    ]
    html = (DEST / "template.html").read_text(encoding="utf8")
    (DEST / "index.html").write_text(
        html.replace("__DATA__", json.dumps(dashboard, allow_nan=False)),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
