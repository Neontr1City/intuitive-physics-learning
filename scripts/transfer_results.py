"""Export only summary statistics and draw the three linked transfer contrasts."""

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def mean(records, **where):
    vals = [
        float(r["delta"]) for r in records if all(r[k] == v for k, v in where.items())
    ]
    if not vals:
        raise ValueError(where)
    return np.mean(vals)


def draw(dest):
    ink, muted, teal, orange = "#17334B", "#4D6677", "#007D7E", "#BD5029"
    mpl.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "PingFang SC",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.color": muted,
            "ytick.color": muted,
            "text.color": ink,
            "axes.labelcolor": muted,
            "axes.titlecolor": ink,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "font.size": 10,
            "axes.unicode_minus": False,
            "legend.frameon": False,
        }
    )
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(13.4, 6.2), gridspec_kw={"width_ratios": [1, 1.1, 1.04]}
    )
    fig.subplots_adjust(left=0.069, right=0.965, bottom=0.26, top=0.70, wspace=0.40)
    fig.text(0.04, 0.91, "一次滑动，应该改变哪些物理判断？", size=21, weight="bold")
    fig.text(
        0.04,
        0.835,
        "同一物体在同一桌面上的滑动，既可能反映桌面阻力，也可能反映物体底面材质。让模型预测新组合中被撞物体能否越线。",
        size=11,
        color=muted,
    )
    for ax in [a, b, c]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE6E8")
        ax.tick_params(length=0, pad=6)
    a.set_title("1   经验会迁移给谁？", loc="left", pad=16)
    data = rows(dest / "transfer" / "scores.csv")
    for i, (target, text, col) in enumerate(
        [("table", "同桌换物", teal), ("object", "同物换桌", orange)]
    ):
        h = [
            100 * mean(data, case="standard", model="node", metric=k + "_" + target)
            for k in ["table", "object"]
        ]
        bars = a.bar(
            np.arange(2) + 0.17 * (2 * i - 1), h, width=0.31, color=col, label=text
        )
        a.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
    a.set(
        xticks=[0, 1],
        xticklabels=["桌面主导", "物体主导"],
        ylim=(0, 67),
        ylabel="改变一次滑动引起的越线概率差（百分点）",
    )
    a.legend(loc="upper center", ncol=2, fontsize=9, handlelength=1.1)
    b.set_title("2   后来的证据能纠正偏好吗？", loc="left", pad=16)
    pref = rows(dest / "entity" / "preferences.csv")
    b.axhline(0, color=muted, lw=1)
    for k, name, col, dy in [
        ("node", "共享 NODE", orange, -12),
        ("entity_node", "分组 NODE", teal, 6),
    ]:
        h = [
            100 * mean(pref, condition="minority", model=k, stage=stage)
            for stage in ["sham", "cross"]
        ]
        b.plot([0, 1], h, "o-", color=col, lw=2.7, label=name, ms=7)
        for j, v in enumerate(h):
            b.text(
                j + (-0.07 if j == 0 else 0.05),
                v + dy,
                f"{v:+.1f}",
                ha="center",
                color=col,
                weight="bold",
            )
    b.set(
        xlim=(-0.2, 1.2),
        ylim=(-94, 98),
        xticks=[0, 1],
        xticklabels=["重复原配对", "交叉配对"],
        ylabel="正确方向减错误方向的迁移量（百分点）",
    )
    b.legend(loc="upper left", fontsize=9)
    c.set_title("3   新组合的预测有多准？", loc="left", pad=16)
    scores = rows(dest / "entity" / "brier.csv")
    kinds = ["static", "node", "equal", "entity_node", "bayes"]
    h = [mean(scores, condition="minority", stage="cross", model=k) for k in kinds]
    bars = c.barh(
        np.arange(5),
        h,
        color=["#B5C6CD", orange, "#B5C6CD", teal, "#496783"],
        height=0.55,
    )
    c.invert_yaxis()
    c.bar_label(bars, fmt="%.3f", padding=4)
    c.grid(False)
    c.set(
        xlim=(0, 0.39),
        xticks=[],
        yticks=np.arange(5),
        yticklabels=["固定权重", "共享 NODE", "强制等权", "分组 NODE", "贝叶斯参照"],
    )
    c.set_xlabel("Brier 误差，越低越好", labelpad=9)
    fig.text(
        0.04,
        0.135,
        "左图在两种规律等频训练后测试。中、右图专测训练中仅占 10% 的规律。目标滑动只出现一次，后续只展示其他物体和桌面。",
        color=ink,
    )
    fig.text(
        0.04,
        0.078,
        "每个模型 5 个训练种子，每批 1,536 个场景模板，共 2 批。柱、点为均值。共享与分组 NODE 均存 24 个数，分组方式预先给定。",
        color=muted,
        fontsize=9.5,
    )
    fig.text(
        0.04,
        0.028,
        "训练中每轮由一个因素主导。两种因素共同作用时，强制等权的误差更低。",
        color=muted,
        fontsize=9.5,
    )
    fig.savefig(dest / "results.png", dpi=106)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    for group in ["transfer", "revision", "grouped", "entity", "history"]:
        src = args.root / group
        if group == "transfer":
            src = src / "results"
        if group == "history":
            src = src / "paired" if src.is_dir() else args.root / "paired"
            if not src.is_dir():
                continue
        target = args.dest / group
        target.mkdir(parents=True, exist_ok=True)
        for path in src.glob("*.csv"):
            shutil.copyfile(path, target / path.name)
    draw(args.dest)
