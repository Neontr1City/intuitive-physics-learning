"""Export aggregate CSVs and a result figure. No participant records or weights."""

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


def draw(dest):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "PingFang SC",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c9cfcd",
            "text.color": "#163947",
            "xtick.color": "#36515e",
            "ytick.color": "#36515e",
            "axes.titlecolor": "#163947",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.7))
    fig.subplots_adjust(
        top=0.875, bottom=0.1, left=0.09, right=0.975, wspace=0.32, hspace=0.57
    )
    fig.text(0.05, 0.944, "旧经验怎样改变下一次判断？", size=19, weight="bold")
    fig.text(
        0.97,
        0.949,
        "探索性结果    /    5 个训练种子    ·    39 人公开行为数据",
        ha="right",
        size=10,
    )
    colors = ["#b65631", "#4262a7", "#00806f"]
    curves = rows(dest / "mixture/matched_curves.csv")
    pars = rows(dest / "mixture/balanced.csv")[0]
    keys = ["1.0", pars["factor"], "s" + pars["rate"]]
    for ax, case, title in zip(
        axes[0],
        ["same", "reversal"],
        ["A    环境规律不变", "B    第 37 次起，异常的生成规律互换"],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=12)
        ax.grid(axis="y", alpha=0.22)
        ax.axvline(36.5, color="#798990", linestyle=":", linewidth=1.2)
        ax.set_xticks([1, 12, 24, 36, 48, 60, 72])
        ax.set_xlim(1, 72)
        ax.set_ylim(0, 5.6)
        ax.set_xlabel("观察次数", color="#435d69")
        ax.set_ylabel("桌面估计均方误差", color="#435d69")
        for i, key in enumerate(keys):
            y = [
                float(r["mse"])
                for r in curves
                if r["case"] == case and r["factor"] == key
            ]
            ax.plot(
                np.arange(1, 73),
                y,
                color=colors[i],
                lw=2,
                label=[
                    "全部累积",
                    f"每步保留 {float(keys[1]):.0%}",
                    f"假设每步切换概率 {float(keys[2][1:]):.1%}",
                ][i],
            )
        if case == "same":
            ax.legend(frameon=False, loc="upper left", ncol=1)
        else:
            ax.text(2, 4.7, "前 36 次观测完全一致", color="#496571")
    ax = axes[1, 0]
    ax.set_title("C    没有提示，先前的排列仍影响更新", loc="left", pad=12)
    data = rows(dest / "evaluation/clamp.csv")
    groups = [
        r
        for r in data
        if r["case"] == "paired"
        and r["model"] == "blind_gated_node"
        and r["delay"] == "6"
    ]
    for j, k in enumerate(["first", "second"]):
        v = [float(r[k]) for r in groups]
        bars = ax.bar(
            np.arange(2) + (j - 0.5) * 0.33,
            v,
            width=0.31,
            color=colors[j + 1],
            label=["成串出现", "零散出现"][j],
        )
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks([0, 1], ["小偏差", "大偏差"])
    ax.set_ylim(0, 0.93)
    ax.set_ylabel("采纳新证据的比例", color="#435d69")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_xlabel("门控 NODE   ·   末 6 次观测与当前估计对齐", color="#435d69")
    ax = axes[1, 1]
    ax.set_title("D    预测真实参与者下一次选择", loc="left", pad=12)
    s = {r["model"]: float(r["mae"]) for r in rows(dest / "human/calibrated.csv")}
    keys = ["gated_node", "fixed_cued", "gated_node_fit", "gru_fit", "bins_cued"]
    bars = ax.barh(
        range(5),
        [s[k] for k in keys],
        height=0.63,
        color=[colors[0], "#8697a4", colors[1], colors[1], colors[2]],
    )
    ax.bar_label(bars, fmt="%.2f°", padding=4)
    ax.set_yticks(
        range(5),
        ["直接迁移 NODE", "分环境固定比例", "校准 NODE", "校准 GRU", "按误差分段"],
    )
    ax.set_xlim(0, 15.5)
    ax.invert_yaxis()
    ax.set_xlabel("后两组的平均绝对角误差（度）", color="#435d69")
    fig.text(
        0.05,
        0.016,
        "A–C   合成滑动任务，每批 2,048 对序列。    D   Nassar 等（2019）落点预测任务，按本人当前预测及误差作单步预测。",
        size=9,
        color="#435d69",
    )
    fig.savefig(dest / "results.png", dpi=154)
    plt.close(fig)


def main(root, dest):
    for folder in ["evaluation", "human", "unreliable", "mixture"]:
        directory = dest / folder
        directory.mkdir(exist_ok=True, parents=True)
        for src in (root / folder).glob("*.csv"):
            if folder == "mixture" and src.name in ("curves.csv", "discount.csv"):
                continue
            shutil.copyfile(src, directory / src.name)
    draw(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dest", type=Path, default="experiments/volatile")
    args = parser.parse_args()
    main(args.root, args.dest)
