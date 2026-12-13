"""Plot the paired effects exported by summarize --decompose."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from intuitive_physics.data import CONDITIONS, TASKS

LABELS = {
    "initial_brier_advantage": "Before feedback",
    "learning_gain_advantage": "Learning gain",
    "final_brier_advantage": "After 8 events",
}
COLORS = ("#748197", "#11816D", "#2654A1")


def display(name):
    return name.replace("_", " ").replace("node", "NODE").replace("gru", "GRU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    source = args.summary / "paired_decomposition.json"
    rows = json.loads(source.read_text(encoding="utf-8"))
    ((candidate, baseline),) = {(r["candidate"], r["baseline"]) for r in rows}
    lookup = {(r["condition"], r["task"], r["effect"]): r for r in rows}
    outputs = [source.with_suffix(ext) for ext in (".pdf", ".png")]
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    fig.subplots_adjust(
        left=0.135, right=0.98, top=0.77, bottom=0.16, wspace=0.20, hspace=0.62
    )
    fig.text(
        0.03,
        0.925,
        f"{display(candidate)} vs. {display(baseline)}",
        fontsize=18,
        weight="bold",
        color="#182D48",
    )
    fig.text(
        0.03,
        0.865,
        f"Brier advantage × 1,000    |    Positive values favor {display(candidate)}.    "
        "Final advantage = initial advantage + difference in learning gain.",
        fontsize=10,
        color="#42536B",
    )
    for i, condition in enumerate(CONDITIONS):
        for j, task in enumerate(TASKS):
            ax = axes[i, j]
            current = [lookup[condition, task, effect] for effect in LABELS]
            lo = min([0] + [row["ci95_low"] * 1000 for row in current])
            hi = max([0] + [row["ci95_high"] * 1000 for row in current])
            span = max(hi - lo, 1e-5)
            ax.set_xlim(lo - 0.08 * span, hi + 0.40 * span)
            ax.set_ylim(2.55, -0.55)
            ax.axvline(0, color="#9AA8BA", lw=1, ls="--")
            for k, (row, color) in enumerate(zip(current, COLORS, strict=True)):
                low, mean, high = (
                    row[f] * 1000 for f in ("ci95_low", "mean", "ci95_high")
                )
                ax.plot(
                    [low, high], [k, k], lw=2.4, color=color, solid_capstyle="round"
                )
                ax.scatter(mean, k, color=color, s=40, zorder=3)
                ax.text(
                    hi + 0.37 * span,
                    k,
                    f"{mean:+.2f}",
                    color=color,
                    ha="right",
                    va="center",
                    fontsize=10,
                    weight="bold",
                )
            title = task.replace("collision_slide", "collision + slide")
            ax.set_title(
                f"{condition.capitalize()} information  /  {title}",
                loc="left",
                fontsize=10,
                color="#182D48",
                weight="bold",
                pad=8,
            )
            ax.set_yticks(range(3), list(LABELS.values()) if j == 0 else [""] * 3)
            ax.spines[["left", "right", "top"]].set_visible(False)
            ax.spines["bottom"].set_color("#CBD5E0")
            ax.tick_params(length=0, labelsize=9, pad=6, colors="#42536B")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#ECF0F4")
    fig.text(
        0.03,
        0.042,
        f"Correct feedback    |    {rows[0]['n_seeds']} paired seeds, "
        f"{rows[0]['n_groups']} template groups    |    Points show means. Lines show exploratory "
        "95% bootstrap intervals. Axis scales vary by panel.",
        fontsize=9,
        color="#42536B",
    )
    for path in outputs:
        fig.savefig(path, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
