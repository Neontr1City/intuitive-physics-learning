"""Share aggregate CSVs and plot them without checkpoints or individual records."""

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def rows(path, **where):
    with path.open(encoding="utf8") as f:
        return [
            r
            for r in csv.DictReader(f)
            if all(r[k] == str(v) for k, v in where.items())
        ]


def draw(dest):
    ink, blue, orange, muted = "#173049", "#006B80", "#C65325", "#577080"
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
            "axes.edgecolor": "#CED8DC",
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
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(
        left=0.1, bottom=0.135, top=0.80, right=0.966, wspace=0.31, hspace=0.64
    )
    fig.text(
        0.05, 0.927, "环境变化的快慢，改变了模型对旧经验的依赖", size=19, weight="bold"
    )
    fig.text(
        0.05,
        0.874,
        "滑动预测  /  仅用下一次带噪观测训练，模型看不到环境类别、切换时间和真实减速度",
        color=muted,
        size=11,
    )

    def line(ax, data, x, label, c, scale=1.0, marker="o"):
        t, avg, lo, hi = np.array(
            [[r[k] for k in (x, "delta", "lo", "hi")] for r in data], float
        ).T
        ax.plot(t * scale, avg, marker + "-", color=c, label=label, lw=2, ms=5)
        ax.fill_between(t * scale, lo, hi, color=c, alpha=0.13)

    for ax in axes.flat:
        ax.grid(axis="y", color="#E5EAEE", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.axhline(0, color="#8B9EAA", lw=0.9)
    h = dest / "history"
    a, b, c, d = axes.flat
    a.set_title("A   两种训练环境下，谁预测得更准？", loc="left", pad=14)
    for sample, label, col, m in [
        (678010, "第一批", blue, "o"),
        (678011, "第二批", orange, "."),
    ]:
        data = rows(
            h / "contrasts.csv", first="slow_node", second="fast_node", sample=sample
        )
        line(a, data, "turn", label, col, 100, m)
    a.text(0.4, 0.082, "快切换训练更准", color=ink)
    a.text(15, -0.105, "慢切换训练更准", color=ink)
    a.set(
        xlabel="测试时每步切换规律的概率（%）",
        ylabel="预测 MSE 差（2.5% 训练 − 12% 训练）",
        xticks=[0, 2.5, 5, 8, 12, 18, 25],
        xticklabels=["0", "2.5", "5", "8", "12", "18", "25"],
    )
    a.legend(loc="lower right", ncols=2, fontsize=9)
    b.set_title("B   只改变早期顺序，旧经验能影响多久？", loc="left", pad=14)
    for key, label, col in [
        ("slow", "训练时  2.5% 切换", blue),
        ("fast", "训练时  12% 切换", orange),
    ]:
        data = rows(h / "probe.csv", model="node", pulse=5.0, training=key)
        line(b, data, "delay", label, col)
    b.set(
        xlabel="重排后，两组连续相同的观测次数",
        ylabel="大偏差采纳比例差（成串 − 零散）",
        xticks=[3, 6, 12, 24, 48],
        ylim=(-0.04, 0.47),
    )
    b.legend(loc="upper right", fontsize=9)
    c.set_title("C   减弱旧记忆，快变时获益，慢变时受损", loc="left", pad=14)
    for i, (sample, label, col) in enumerate(
        [(678015, "第一批", blue), (678016, "第二批", orange)]
    ):
        data = rows(
            h / "retention.csv", model="node", baseline="original", sample=sample
        )
        avg, lo, hi = np.array(
            [[r[k] for k in ("delta", "lo", "hi")] for r in data], float
        ).T
        c.errorbar(
            np.arange(2) + (i - 0.5) * 0.15,
            avg,
            yerr=[avg - lo, hi - avg],
            fmt="o",
            capsize=5,
            color=col,
            label=label,
            ms=7,
        )
    c.set(
        xlim=(-0.5, 1.5),
        xticks=[0, 1],
        xticklabels=["慢变测试  2.5%", "快变测试  12%"],
        ylabel="预测 MSE 降幅（原模型 − 减弱后）",
        xlabel="在 2.5% 切换下训练，每步传入的隐状态乘以 0.85",
    )
    c.legend(loc="upper left", fontsize=9)
    d.set_title("D   人的下一步调整，哪些历史有用？", loc="left", pad=14)
    data = {
        r["second"]: r
        for r in rows(dest / "behavior" / "residual_contrasts.csv", first="outcome")
    }
    for i, k in enumerate(["hits", "errors", "actions", "last", "past"]):
        avg, lo, hi = [float(data[k][s]) for s in ("delta", "lo", "hi")]
        col = blue if lo > 0 else muted
        d.errorbar(
            i, avg, yerr=[[avg - lo], [hi - avg]], fmt="o", capsize=5, ms=7, color=col
        )
    d.set(
        xticks=np.arange(5),
        xticklabels=["仅命中", "仅误差", "仅动作", "上次全部", "三次全部"],
        xlim=(-0.5, 4.5),
        ylabel="平均绝对误差降幅（度）",
        xlabel="在个人校准和当前反馈之外加入历史信息",
    )
    fig.text(
        0.048,
        0.042,
        "A–C   模拟滑动，NODE，5 个训练种子。B 固定当前估计。    D   公开落点任务，39 人，回归模型，探索性分析。",
        size=9,
        color=muted,
    )
    fig.text(
        0.048,
        0.015,
        "阴影和误差线为配对自助法 95% 区间。人类数据来自 Nassar 等（2019），doi:10.5061/dryad.570pf8n。",
        size=9,
        color=muted,
    )
    fig.savefig(dest / "results.png", dpi=112)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    for group in ["prediction", "history", "behavior"]:
        target = args.dest / group
        target.mkdir(parents=True, exist_ok=True)
        for path in (args.root / group).glob("*.csv"):
            shutil.copyfile(path, target / path.name)
    draw(args.dest)
