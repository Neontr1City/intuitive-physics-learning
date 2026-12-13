# 项目结构

核心代码位于 [src/intuitive_physics](../src/intuitive_physics/)。两类实验共用状态更新器，分别训练各自的编码器、更新器和预测器。

| 位置 | 职责 |
|---|---|
| [models/](../src/intuitive_physics/models/) | `learner.py` 组织数值反馈学习。GRU、NODE 和 Euler 分文件实现，`field.py` 提供向量场和门控 |
| [configs/](../configs/) 和 `config.py` | 解析实验的 TOML 配置与参数检查 |
| `data.py` 和 `prepare_data.py` | 解析数据、物理参考预测及带指纹的验证和测试集。训练批次按种子在线生成 |
| `experiment.py`、`evaluate.py`、`diagnose.py` | 训练与评估、独立重测、逐事件状态诊断 |
| [video/](../src/intuitive_physics/video/) | `scenes.py` 生成合成画面，`train.py` 定义视觉模型与两桌实验，`history.py` 构造三桌配对历史，`fit.py` 训练 |
| `video/motion.py` 和 `video/motion_report.py` | 运动线索干预、记忆重置与配对分析。[演示与复现](motion.md) |
| `runs.py`、`summarize.py` 和 `video/report.py` | 运行记录、解析汇总、视频汇总。各实验按自身的场景模板配对 |
| [tests/](../tests/) | 物理标签、数据隔离、更新器、配对统计和工作流测试 |

本地数据放在 `data/`。每个实验使用 `outputs/<实验名>/`，其中 `runs/` 保存运行结果，`summary/` 保存汇总。工程检查放在 `outputs/_scratch/`。原始产物留在本地，文档只保留选定的结果表。
