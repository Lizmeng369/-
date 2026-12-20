# GNN Homophily Generalization

## 不同网络同配性下图神经网络的性能与泛化能力研究

深度学习课程设计（2026 秋季）。本实验基于可控的合成图族，比较 MLP、GCN 和简化 GraphSAGE 的节点分类性能，研究网络同配性及其分布偏移对未见图上的归纳泛化能力的影响。

## 实验设计

- 每张无向图包含 240 个节点、3 个均衡类别、16 维节点特征和 1,200 条边。
- 同分布实验：训练及测试同配性 h ∈ {0.2, 0.4, 0.6, 0.8, 0.9}。
- 跨图实验：固定训练 h = 0.6，测试 h ∈ {0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}。
- 五个随机种子分别生成独立训练、验证和测试图，每种条件下为 8、3、5 张图。
- 使用 NumPy/SciPy 实现图聚合、前向传播、反向传播及 Adam 优化，并进行有限差分梯度检查。
- 评价指标：Accuracy 和 Macro-F1。保留每个随机种子的结果、汇总统计及训练曲线。

## 实验结果

![同分布准确率](results/iid.png)

高同配性（h = 0.9）时，GCN 的同分布准确率为 99.73%，MLP 为 67.07%。低同配性（h = 0.2）时，GCN 的准确率降至 51.42%。

![跨图测试准确率](results/shift.png)

固定训练 h = 0.6 的 GCN 在测试 h = 0.2 时准确率为 52.10%，比同分布测试下降 30.98 个百分点。完整指标见 [results/summary.csv](results/summary.csv)。

## 快速复现

建议 Python 3.12。本次实验在 Linux x86_64 CPU 环境运行；不依赖 GPU、PyTorch、外部数据集或预训练权重。macOS 可按以下命令尝试运行，尚未在 Apple Silicon 实机验证。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
python plot_results.py
```

Windows 用户可执行 `.venv\\Scripts\\activate` 激活虚拟环境，并在运行实验前根据终端配置线程环境变量。运行会覆盖 results/ 中相应结果文件；不同系统、BLAS 或依赖版本可能产生细小数值差异。原始运行环境与版本见 [results/metadata.json](results/metadata.json)。

## 项目结构

```
.
├── README.md
├── requirements.txt
├── experiment.py
├── plot_results.py
└── results/
    ├── runs.csv
    ├── summary.csv
    ├── training_curves.csv
    ├── metadata.json
    ├── run.log
    ├── iid.png
    ├── shift.png
    ├── networks.png
    └── training.png
```

- `experiment.py`：合成图生成、三种模型的训练和测试、梯度检查、指标保存。
- `plot_results.py`：网络示例、同分布性能、跨图性能和训练曲线绘制。
- `runs.csv`：165 条逐随机种子测试记录，涵盖 75 次模型训练。
- `summary.csv`：五个随机种子的均值与样本标准差。
- `training_curves.csv`：训练 h = 0.6 时每轮交叉熵。
- `metadata.json`、`run.log`：实验配置、运行环境和日志。
- `*.png`：原始实验可视化。

## 研究来源与限制

本项目是受 GraphUniverse（ICLR 2026）启发的独立轻量实验，不是原论文的官方代码或完整复现。GCN 使用归一化邻居聚合，GraphSAGE 为全邻居均值与自身特征拼接的简化版本（不执行邻居采样与逐层 L2 归一化）。图的标签用于控制合成边的类别构成，模型仅使用节点特征、图结构及训练标签；验证和测试图独立于训练图。结论限于受控合成图，不应直接解释为真实社会网络的实证结果。

参考资料：

1. Kipf & Welling (ICLR 2017), [Semi-Supervised Classification with Graph Convolutional Networks](https://openreview.net/forum?id=SJU4ayYgl).
2. Hamilton et al. (NeurIPS 2017), [Inductive Representation Learning on Large Graphs](https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html).
3. Van Langendonck et al. (ICLR 2026), [GraphUniverse: Synthetic Graph Generation for Evaluating Inductive Generalization](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dfefecd26c892fc24ea79cd7ea399e2b-Abstract-Conference.html), [官方项目](https://github.com/LouisVanLangendonck/GraphUniverse).

## AI 工具使用说明

使用 ChatGPT 辅助实验设计、代码实现与运行、结果分析、报告初稿及修订。实验数值来自实际运行输出，原始指标、日志和实验配置均已保留，以供核查和复现。
