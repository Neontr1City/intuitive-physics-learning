# 项目结构

| 路径 | 用途 |
| --- | --- |
| `src/intuitive_physics/data.py` | 生成及组装解析合成数据、保存/读取固定数据、校验内容指纹，并提供物理参考预测 |
| `src/intuitive_physics/prepare_data.py` | 独立生成带清单的固定验证/测试数据包 |
| `src/intuitive_physics/models/learner.py` | 公共编码器、预测器和先预测再更新的学习流程 |
| `src/intuitive_physics/models/gru.py`、`node.py`、`euler.py` | GRU、RK4 与 Euler 更新器。参数量匹配的非门控加性对照继承 RK4 积分流程 |
| `src/intuitive_physics/models/field.py` | 共用向量场；支持动态门控，以及 NODE 的固定 0.5、可学习常数门控对照；训练权重各自独立 |
| `src/intuitive_physics/config.py` | 读取和检查实验配置 |
| `src/intuitive_physics/experiment.py` | 组织数据、训练模型、评估并保存结果 |
| `src/intuitive_physics/runs.py` | 记录运行源码和环境，统一解析模型与种子、筛选已完成运行、校验检查点身份并记录权重指纹 |
| `src/intuitive_physics/evaluate.py` | 从原训练目录加载已有权重，在指定数据上独立评估 |
| `src/intuitive_physics/diagnose.py` | 逐事件诊断旧权重的状态、预测、评分及门控轨迹，不训练 |
| `src/intuitive_physics/summarize.py` | 按实际测试数据指纹合并运行，导出统计、逐项判定、CSV 和图表。可选 `--decompose` 拆分观察前后的配对差异 |
| `configs/` | `smoke.toml` 用于两步试跑，`local_check.toml` 用于流程验证，`first_version.toml` 用于完整比较，`gated_pilot.toml` 用于门控训练，`node_controls.toml` 用于静态速率对照，`node_capacity.toml` 用于等参数量加性对照，`node_confirmation.toml` 用于划分 32 的复验 |
| `scripts/plot_paired_decomposition.py` | 将汇总目录的 `paired_decomposition.json` 画成 PNG 和 PDF |
| `tests/` | 数据、模型、实验协议与配置的测试 |
| `docs/` | 项目结构、实验设计与关键结论 |
| `.agents/skills/` | 共享的开发与整理 skills |

运行流程：**配置 → 固定数据准备 → 模型训练 → 权重独立重测 → 跨运行汇总**。原有一体式生成、训练和评估入口继续可用。

训练数据按步、按种子生成。固定数据包包含 `validation_high.npz`、`validation_low.npz`、`test_high.npz`、`test_low.npz` 和 `manifest.json`；读取时检查数组形状、有限值、模板组、高低条件配对及内容指纹。运行目录保留实际使用的测试数据。实验输入为结构化数值。

训练运行写入生效配置、源码快照、模型权重（`.pt`）、测试数据、分数、`results.json` 和曲线。重测目录不复制权重，在配置中记录来源及指纹，并分别记录原训练来源和当前评估源码。汇总保留 `summary.json`、`summary.txt`、`combined_results.json`，增加 `metrics.csv`、`comparisons.csv`、`assessment.json` 和两组 PNG/PDF 图。数据和输出不提交 Git；固定数据可放在 `data/`，纯工程检查也可放在 `outputs/_scratch/`。

配置中的 `purpose` 支持 `research`（默认）和 `engineering`。工程数据包、工程训练的重测及包含工程运行的汇总均保留工程用途标记，图表也显示该标记。该字段标记用途，不表示研究假说成立。

输出按实验组织：`outputs/<实验名>/runs/` 放运行结果，`summary/` 放统一汇总，影响设计决策的预实验放 `pilot/`。同一配置的多个模型和种子尽量一次运行；分批运行也放在该实验的 `runs/` 下。纯工程试跑放 `outputs/_scratch/`，检查后清理，不另建顶层结果目录。

已有第一版结果归在 `outputs/first_version/`；其中 `archive/` 是旧工程检查和重复汇总的归档。原始配置与源码快照保留运行时内容，配置中的旧输出路径仅作历史记录。
