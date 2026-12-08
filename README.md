# 中国石油次日价格区间预测

本项目完成《算法设计与分析》课程作业：使用中国石油（`sh.601857`）全部可获取的后复权日线数据，预测下一交易日最低价和最高价。核心算法为“市场状态自适应双目标时间衰减 Transformer”（MSAD-Transformer）。

## 已完成内容

- BaoStock 全历史后复权日线获取与本地保存；
- 30 日滑动窗口、16 维特征、无未来信息的数据预处理；
- 单样本一行 CSV，以及训练/验证/测试 Feather 文件；
- Baseline Transformer、MSAD-Transformer、物理区间约束版本；
- 消融对比、复杂度分析、泛化区间、5 组单样本替换稳定性实验；
- 真实实验图表和最终 Markdown 报告。

## 环境与运行

```powershell
cd D:\algorithm_program
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

数据已存在时，从构造样本开始：

```powershell
python -m src.build_dataset
```

分别运行核心实验：

```powershell
python -m src.train --model transformer
python -m src.train --model decay_pool --tag adaptive_v1
python -m src.train --model decay_interval --tag adaptive_v1
python -m src.stability --model decay_pool
python -m src.analyze
```

或运行完整实验（包含 10 次稳定性重训练，CPU 需要数分钟）：

```powershell
python run_experiments.py
```

运行测试：

```powershell
python -m pytest -q
```

## 目录说明

- `data/raw/`：BaoStock 原始数据；
- `data/processed/`：CSV 与 Feather 样本；
- `src/`：数据、模型、训练、分析与稳定性代码；
- `checkpoints/`：模型权重；
- `results/`：指标、预测、曲线与分析结果；
- `report/`：最终报告与插图。

最终报告见 [report/2609028108_2609028110.md](report/2609028108_2609028110.md)。
