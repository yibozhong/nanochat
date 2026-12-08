# FFN 同时读取注意力更新的和与差

组名 `ffn-attention-contrast`，归入 vanilla 架构研究。问题是把注意力输出加进残差以后，所有 FFN 神经元是否都应该只读这一个和。相同的和可以来自不同的原状态和注意力更新。让部分通道也读差，可能让 FFN 更容易区分原 token 已有的特征和刚从上下文读到的特征。

令 h 为进入 block 的状态，a 为本层注意力输出。前一半 FFN 上投影行读 RMSNorm(h + a)，后一半读 RMSNorm(h − a)。两半拼回原宽度，经过 ReLU² 和同一个 down 投影后加回 h + a。保持一张完整的上投影权重交给 Muon。参数量和矩阵乘加数与 vanilla 一致；另付一次逐元素减法和一次 RMSNorm，拆分 GEMM 的时间代价由同卡实测决定。注意力和 FFN 输出投影从零开始，因此两侧初始输入相同，首个前向与 vanilla 相同。

配对规模为 58,720,256 个参数。沿用仓库 FMA = 2、只计因果注意力有效位置的估算，两臂训练每步均为 9,896,409,956,352 个矩阵 FLOPs。该口径排除逐元素运算、优化器和内存搬运。

## 前作调研

- Sonkar 和 Baraniuk 在 BERT、RoBERTa 比较并行及串行 FFN，改变的是整个 FFN 是否读取本层注意力更新。[PAF](https://arxiv.org/abs/2305.13297)
- Kobayashi 等分析了自回归和掩码语言模型中 FFN 对上下文化的影响，观察到 FFN 与周边组件可互相抵消。这提供了区分两种信息来源的动机。[论文](https://arxiv.org/abs/2302.00456)
- Differential Transformer 对两个 softmax 注意力图求差。AttnRes 对前面各层输出做自适应加权，MSAR 进一步对不同上下文做多头深度检索。[Differential Transformer](https://arxiv.org/abs/2410.05258) · [Attention Residuals](https://arxiv.org/abs/2603.15031) · [MSAR](https://arxiv.org/abs/2610.13630)

2026-12-08 检索了 paired/signed FFN inputs、attention residual sum and difference、parallel/sequential FFN 与 multi-stream residual pretraining 等组合。检索范围内尚未找到在现代自回归预训练中，保持一条写回流、让半数 FFN 隐单元显式读取本层 h − a 的直接实验。

## 配对和判据

配对 vanilla `a2793a7e`，seed 42 从零，8 层 × 512、4 头、2,048 上下文，沿用同一 FineWeb-Edu packed cache、全词表 NTP、初始权重、Muon/AdamW、学习率日程和完整 dev 集。正式预算 30,518 步，每步 32,768 tokens。每个判据都使用归档的同 token 基线原值计算，表中只作显示舍入。[基线曲线与协议](../channel-normalized-attention/vanilla-1b.json)

| 决策点 | 步数 | 已训练 tokens | vanilla clean dev CE | 实验 CE 上限 |
| --- | ---: | ---: | ---: | ---: |
| 首个超过 25% 的既有验证点 | 7,750 | 253,952,000 | 3.727935612 | 3.697935612 |
| 完整预算 | 30,518 | 1,000,013,824 | 3.292653024 | 3.262653024 |

本会话以默认 token-dependent Chord 查表版 `7337b20d` 为最终参照。它与 vanilla 的完整配对协议相同，终点 CE 为 3.199604332，改善 0.093048692。在本组取得训练结果前，将「接近 Chord」定为达到该改善幅度的至少 90%，即完整预算 CE ≤ 3.208909202。完整预算达到 0.03 的改善但尚未到这条线，保留为正结果并继续探索。[Chord 配置](../chord-initial-velocity/configs/7337b20d.json)

在同一次 GPU 分配上先验算前向、因果前缀、KV cache、梯度和 2→40 步恢复。两臂 40 步短测采用同一张卡、相同 batch，以第 11–39 步的累计训练时间计算吞吐。事先把「计算量接近」具体化为矩阵 FLOPs 持平且同卡每步耗时至多高 15%。通过后从零正式训练。第 100 步用近期吞吐估算门槛与终点 ETA。第 7,750 步自动判定，达标继续；未达标则结束该 run，留存曲线与决定、清理专属权重并撤回该实验实现。完整预算完成后按项目协议更新 leaderboard。

## 结果

第 7,750 步，实验 clean dev CE 为 3.733138442，vanilla 为 3.727935612，ΔCE = +0.005202830。实验按预登记规则停止于 253,952,000 tokens。同一 H200 上的 40 步配对短测中，实验组为 498,430 tokens/s，vanilla 为 504,734 tokens/s，每步耗时增加 1.26%。本次配置通过计算量门槛，未通过质量门槛。保留曲线和配置，撤回该方法。[配对结果](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/029035a1)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-sum-difference-s42-1b](configs/029035a1.json) | 主动终止 | 253952000 | 3.73314 | 0.00520 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 029035a1@主动终止@253952000@3.73314@0.00520 -->

**实测结论** 32 个训练后的共同验证点中，实验的 CE 仅 2 次略低于 vanilla。最大改善出现在第 50 步，为 0.000223；第 7,750 步为 +0.005203。

**分析** 最后 5 个验证点的 CE 均高于基线。等计算量下，将一半 FFN 通道改读 h − a 在本次训练内未形成持续收益。

**待验证** 该组已按预先登记的规则结束。完整预算结果留空。

<!-- agent:end -->
