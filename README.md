# Intuitive Physics Learning

认知推理课程小组项目。我们研究模型如何从滑动经验中更新物理判断，尤其关心环境改变后，旧经验何时有帮助、何时会干扰预测。

[阶段报告](docs/progress.md)串起了数值反馈、视频换桌和旧经验三个实验，附五种子复核结果。

## 快速上手

[安装 uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在仓库根目录执行两步试跑。

```bash
uv sync --locked
uv run python -m intuitive_physics.experiment --config configs/smoke.toml --output outputs/_scratch/smoke
```

uv 会准备 Python 3.12 环境。使用 CPU 即可，无需物理引擎。每次运行请指定新目录。

## 文档

- [项目结构](docs/structure.md) · [复现实验](docs/reproduce.md)
- [学习与迁移基线](docs/first-experiment.md) · [动态门控对照](docs/node-confirmation-experiment.md) · [视频与旧经验](docs/video/README.md)

## 协作

使用 `uv run ruff check .`、`uv run ruff format --check .` 和 `uv run pytest -q` 检查改动。
仓库提供 [研究与开发](.agents/skills/develop-intuitive-physics/SKILL.md) 和 [代码整理](.agents/skills/refactor-intuitive-physics/SKILL.md) 两套共享 skills。
