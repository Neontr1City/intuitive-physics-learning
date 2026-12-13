# Intuitive Physics Learning

认知推理课程小组项目，研究经验如何改变物理预期，以及不同状态更新方式对学习与迁移的影响。我们用解析生成的滑动与碰撞事件比较 GRU、Neural ODE 和多步 Euler，并通过固定缩放、常数门控和等参数量加性分支检验动态门控的作用。

[视频实验与复现方法](docs/video/README.md)比较了八种记忆更新方式在换桌后的适应速度，并用三桌实验检验早期经验的影响。

## 快速上手

先[安装 uv](https://docs.astral.sh/uv/getting-started/installation/)，然后在仓库根目录运行：

```bash
uv sync --locked
uv run python -m intuitive_physics.experiment --config configs/smoke.toml --output outputs/_scratch/smoke
```

uv 会准备 Python 3.12 和虚拟环境，无需手动激活。当前实验使用 CPU，无需物理引擎。
以上命令只做两步试跑。输出目录必须是新目录，再次运行时请更换名称。要快速检查本分支的门控与加性模型，可运行以下命令。

```bash
uv run python -m intuitive_physics.experiment --config configs/smoke.toml --models gated_node additive_node --output outputs/_scratch/gating_smoke
```

## 复现五种子比较

[五种子配对实验](docs/node-confirmation-experiment.md)中，动态门控 NODE 和加性 NODE 都有 17,569 个参数。8 次高信息反馈后，门控版的平均滑动 Brier 比加性版低 15.3%。本结果针对这组模型和任务，反弹负对照仍有个别种子超出容差。

仓库不分发训练权重。[复验配置](configs/node_confirmation.toml)默认只补训种子 2、3、4。首次克隆后，可用 `--seeds 0 1 2 3 4` 从头训练全部十个模型实例，每次 3000 步。下面的命令使用已经评估过的划分 32，复现既有比较。

```bash
uv run python -m intuitive_physics.prepare_data --config configs/node_confirmation.toml --output data/node_confirmation
uv run python -m intuitive_physics.experiment --config configs/node_confirmation.toml --seeds 0 1 2 3 4 --data-dir data/node_confirmation --output outputs/node_confirmation/runs/all
uv run python -m intuitive_physics.summarize outputs/node_confirmation/runs/all --decompose gated_node additive_node --output outputs/node_confirmation/summary
uv run python scripts/plot_paired_decomposition.py outputs/node_confirmation/summary
```

若只复核新增种子，可对同一个训练目录执行 `summarize`，加上 `--seeds 2 3 4` 并改用新的输出目录。

## 固定数据与独立评估

以下流程用 [local_check.toml](configs/local_check.toml) 检验工程流程。三个基线模型各用两个种子训练 100 步，batch 64，验证集 128 个环境，测试集 256 个环境，每类 24 题。运行标记为 `engineering`，使用已观察的测试划分 30。

```bash
uv run python -m intuitive_physics.prepare_data --config configs/local_check.toml --output data/local_check
uv run python -m intuitive_physics.experiment --config configs/local_check.toml --data-dir data/local_check --output outputs/_scratch/local_check/train
uv run python -m intuitive_physics.evaluate --run-dir outputs/_scratch/local_check/train --data-dir data/local_check --output outputs/_scratch/local_check/reeval
uv run python -m intuitive_physics.summarize outputs/_scratch/local_check/reeval --output outputs/_scratch/local_check/summary
```

所有输出目录均须不存在；重复运行时更换上述路径。`prepare_data` 保存验证/测试各自的高低信息数据，共四个 NPZ，以及包含划分、规模、生成器版本和数组内容指纹的 `manifest.json`。训练样本仍按固定种子在线生成，各模型在相同种子下共用数据流。

`experiment --data-dir` 检查数据规模和 test split 与生效配置一致；省略该参数仍使用原来的运行时生成流程。`evaluate` 读取原训练目录中的已完成模型和旧格式检查点，在指定数据上重新评分，不训练、不选择新检查点。评估目录记录权重来源与指纹、原训练配置、实际执行源码和实际测试数据；训练成本沿用原运行记录。

汇总可以接收多个运行目录，但实际测试数据必须相同且模型/种子不能重复。不要把训练结果和其重测结果一起合并。旧运行从保存的 `test_high.npz`、`test_low.npz` 计算指纹；缺少这些文件时需先恢复，不能仅用 split 编号保证数据一致。

汇总目录保留 JSON 和文本摘要，并提供以下文件。

- `metrics.csv`：各模型、任务、信息条件和反馈模式的初始/最终 Brier、最终区间及训练成本。
- `comparisons.csv`：学习收益、高低信息收益差、相对冻结/打乱反馈的收益，以及高信息条件下 NODE 相对 Euler/GRU 的最终 Brier 优势。
- `assessment.json`：逐项探索性判定和测试数据指纹，不提供总体“方法成功”结论。
- `learning_curves.png/.pdf`：学习曲线，阴影明确为种子间最小值至最大值。
- `feedback_controls.png/.pdf`：8 次观察后的正确、冻结、打乱反馈比较，区间按种子和事件模板组重采样。

所有 95% 区间均为探索性估计，未校正多重比较。差异统一以正值表示改善：区间完全大于零为 `supported`，完全小于零为 `opposite`，否则为 `inconclusive`。反弹任务的高信息学习收益单独采用 ±0.005 容差：区间整体在容差内为 `within_tolerance`，整体在容差外为 `outside_tolerance`，其余仍为 `inconclusive`。少于两个训练种子或两个共享模板组时，统一为 `insufficient_repeats`。小规模工程运行即使产生上述状态，也不构成科研结论。

## 门控更新与诊断

门控开发实验使用 [gated_pilot.toml](configs/gated_pilot.toml)：gated_node 和 gated_euler，各种子 0/1、3000 步，其余参数与完整配置一致。两者共享逐维门控向量场 g(z,u)·f(z,u)，门控为线性层加 sigmoid，权重和偏置初始化为零（初值 0.5）。NODE 使用 RK4，Euler 使用四子步，均每事件计算四次向量场与门控。新增 2080 个参数，初始更新幅度和参数容量变化也属于这次改动，不能只凭性能改善断言选择性门控机制成立。

本节和下方的开发对照都使用划分 31。先准备固定数据和基线。已有相同数据与训练结果时，可以直接替换路径。

```bash
uv run python -m intuitive_physics.prepare_data --config configs/first_version.toml --output data/formal
uv run python -m intuitive_physics.experiment --config configs/first_version.toml --data-dir data/formal --output outputs/baseline/runs/all
```

先诊断基线，再训练门控模型、独立评分，并按共同种子比较。

```bash
uv run python -m intuitive_physics.diagnose --run-dir outputs/baseline/runs/all --data-dir data/formal --split validation --output outputs/gated/diagnostics_before
uv run python -m intuitive_physics.experiment --config configs/gated_pilot.toml --data-dir data/formal --output outputs/gated/runs/train
uv run python -m intuitive_physics.evaluate --run-dir outputs/gated/runs/train --data-dir data/formal --output outputs/gated/runs/reeval
uv run python -m intuitive_physics.summarize outputs/baseline/runs/all outputs/gated/runs/reeval --seeds 0 1 --output outputs/gated/summary
```

诊断保存每个环境在 0–8 次观察后的状态、Brier、预测变化和解析后验区间宽度；门控模型另记录事件开始时的逐维门控值。查询答案不参与更新，诊断不训练。状态的坐标尺度可因模型不同而改变，跨模型比较应以预测和评分为主。

`evaluate`、`diagnose` 和 `summarize` 都可用 `--seeds` 筛选种子。指定的种子须在每个输入目录中存在。`evaluate` 同时指定 `--models` 和 `--seeds` 时会检查每个组合。配对比较要求两侧具有相同的训练种子。两种子结果仅用于开发性判断。

### 静态速率对照

静态速率对照使用 [node_controls.toml](configs/node_controls.toml)：`half_node` 在每个 RK4 阶段将向量场固定乘 0.5；`constant_node` 学习 32 个 sigmoid 常数，初值为 0.5，评估时不依赖输入或状态。两者分别比原 NODE 增加 0 和 32 个参数。与动态门控 NODE 相比，共用参数的同种子初始化相同，三者初始预测完全相同。配置为各 2 个种子、3000 步；其余设置保持一致。

```bash
uv run python -m intuitive_physics.experiment --config configs/node_controls.toml --data-dir data/formal --output outputs/node_controls/runs/train
uv run python -m intuitive_physics.evaluate --run-dir outputs/node_controls/runs/train --data-dir data/formal --output outputs/node_controls/runs/reeval
uv run python -m intuitive_physics.evaluate --run-dir outputs/baseline/runs/all --models node --seeds 0 1 --data-dir data/formal --output outputs/node_controls/runs/original
uv run python -m intuitive_physics.evaluate --run-dir outputs/gated/runs/train --models gated_node --seeds 0 1 --data-dir data/formal --output outputs/node_controls/runs/dynamic
uv run python -m intuitive_physics.summarize outputs/node_controls/runs/original outputs/node_controls/runs/dynamic outputs/node_controls/runs/reeval --output outputs/node_controls/summary
```

汇总包含四种 NODE 的六组配对比较。比较最终 Brier 时也应检查观察前 Brier 与学习收益，区分训练后初始预测质量和在线适应的改善。动态门控优于常数门控仍不能单独排除额外 2048 个参数的影响。

## 参数量匹配对照

用 [node_capacity.toml](configs/node_capacity.toml) 从头训练 `additive_node`，种子 0、1 各 3000 步。令 x 为隐藏状态与证据的拼接，f(x) 为公共向量场。在每个 RK4 阶段，加性版计算 `0.5 * (f(x) + tanh(Wx+b))`，门控版计算 `sigmoid(Wx+b) * f(x)`。两者各增加一个 64 到 32 维的投影，权重和偏置均从零开始，总参数量均为 17569。同种子下初始预测相同，训练后分别用各自的验证集最佳检查点。

以下示例复用已有门控训练目录与固定数据包，各输出目录需为新路径。

```bash
uv run python -m intuitive_physics.experiment --config configs/node_capacity.toml --data-dir data/formal --output outputs/capacity/runs/train
uv run python -m intuitive_physics.evaluate --run-dir outputs/capacity/runs/train --data-dir data/formal --output outputs/capacity/runs/additive
uv run python -m intuitive_physics.evaluate --run-dir outputs/gated/runs/train --models gated_node --seeds 0 1 --data-dir data/formal --output outputs/capacity/runs/gated
uv run python -m intuitive_physics.summarize outputs/capacity/runs/gated outputs/capacity/runs/additive --seeds 0 1 --decompose gated_node additive_node --output outputs/capacity/summary
uv run python scripts/plot_paired_decomposition.py outputs/capacity/summary
```

`--decompose 候选模型 参照模型` 额外写出 `paired_decomposition.csv` 和同名 JSON。每项均按共同训练种子与事件模板组配对，在高低信息、正确反馈下分别给出初始 Brier 优势、学习收益差和最终 Brier 优势，正值有利于候选模型。学习收益差使用逐环境的最终优势减初始优势，再对差值重采样。训练成本中 `additive_evaluations_per_event` 记录加性分支每个事件的调用次数。

## 文档

- [项目结构](docs/structure.md)：各模块、配置和输出的用途。
- [第一版实验](docs/first-experiment.md)：基本设计、运行方式、关键结果与当前结论。
- [门控开发实验](docs/gated-experiment.md)：旧权重诊断、四次门控训练与配对比较。
- [NODE 静态速率对照](docs/node-controls-experiment.md)：固定 0.5、可学习常数和动态门控的收益分解。
- [等参数量 NODE 对照](docs/node-capacity-experiment.md) 比较非门控加性分支与动态乘法门控，拆分初始预测和学习收益。
- [五种子配对复验](docs/node-confirmation-experiment.md) 在测试划分 32 上比较动态门控与等参数量加性 NODE，单列新增种子与反弹负对照。

## 协作开发

拉取代码后运行 `uv sync --locked`。添加依赖使用 `uv add 包名`，一起提交 `pyproject.toml` 和 `uv.lock`。
本地数据、虚拟环境和实验输出不提交 Git。

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

如果 Windows 系统临时目录没有访问权限，可为 pytest 指定项目内的新目录，例如 `uv run pytest -q --basetemp outputs/_scratch/pytest-check-1`；该路径应仅用于测试临时产物。

仓库在 `.agents/skills/` 提供两套共享 skills，可在 Codex 中调用：

- `$develop-intuitive-physics`：推进研究、实验和功能开发。
- `$refactor-intuitive-physics`：保持既定行为的代码整理。
