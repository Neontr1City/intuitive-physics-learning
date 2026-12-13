# 复现实验

在仓库根目录运行 `uv sync --locked`。以下命令都使用新目录。已有的划分与场景用于复核，不能再作独立确认集。

## 解析反馈

[复验配置](../configs/node_confirmation.toml)原本只补训种子 2–4。下列命令从头训练五对模型并加入 GRU，三者都在划分 32 评分。阶段复核复用了第一版 GRU 权重，训练协议相同。

```bash
uv run python -m intuitive_physics.prepare_data --config configs/node_confirmation.toml --output data/split32
uv run python -m intuitive_physics.experiment --config configs/node_confirmation.toml --models gated_node additive_node gru --seeds 0 1 2 3 4 --data-dir data/split32 --output outputs/gating/runs/all
uv run python -m intuitive_physics.summarize outputs/gating/runs/all --decompose gated_node additive_node --output outputs/gating/summary
```

在 `comparisons.csv` 查看门控相对两个对照的优势，`paired_decomposition.csv` 区分反馈前差异和反馈带来的增益。可用 `uv run python scripts/plot_paired_decomposition.py outputs/gating/summary` 绘图。

如已有训练目录，可独立重测或查看验证集上的状态变化。

```bash
uv run python -m intuitive_physics.evaluate --run-dir outputs/gating/runs/all --data-dir data/split32 --output outputs/gating/reeval
uv run python -m intuitive_physics.diagnose --run-dir outputs/gating/runs/all --data-dir data/split32 --output outputs/gating/diagnostics
```

[初始基线](first-experiment.md)使用划分 31。复跑该划分的开发对照时，使用 `configs/first_version.toml`，加上 `--seeds 0 1 --models gru node euler gated_node gated_euler half_node constant_node additive_node`，省略 `--data-dir`，另选输出目录。

## 合成视频

下列命令复核[阶段报告](progress.md)中的模型，每项固定五个种子，自动汇总。省略 `--models` 可复跑原报告中的全部模型。默认串行，可加 `--jobs 2`。

```bash
uv run python -m intuitive_physics.video switch --models gated_node additive_node gru node --output outputs/video_switch
uv run python -m intuitive_physics.video history --models gated_node --output outputs/video_history
```

`runs/` 保存逐场景预测与标签，`summary/` 保存 CSV。视频原表用门控减对照，Brier 差为负时门控更好。阶段报告统一换算为对照减门控。`switch_cost` 是换桌减稳定的 Brier，`return_minus_novel.csv` 给出两种训练规律下历史效应的配对差。

## 阶段结果表

完成上述解析与视频实验后，在仓库根目录生成[逐种子结果表](stage-results.csv)。

```bash
uv run python scripts/stage_results.py --analytic outputs/gating/runs/all --switch outputs/video_switch/runs --history outputs/video_history/runs --output outputs/stage-results.csv
```

`pair_1` 到 `pair_5` 在解析实验中对应种子 0–4，在视频实验中对应 1–5。两类实验分开配对。历史实验的 `gap` 以准确率比例表示，`history_brier_gain` 为先见 C 的误差减先见 B 的误差，两项均比较回原桌训练减换新桌训练。
