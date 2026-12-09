# 跨层传递一个有歧义的读数，能改善下一词预测吗？

一个普通残差块把唯一的状态交给下一块。DenseFormer 和 Attention Residuals 可以再读早层的完整向量。这里问一个不同的问题：如果早层只传每个特征除以 2 的余数，接收层能否用自己的激活决定它指的是哪个值？例如 0.25 和 2.25 发出相同的余数，接收值靠近 0 或 2 时会得出不同的估计。[DenseFormer](https://arxiv.org/abs/2402.02622) · [Attention Residuals](https://arxiv.org/abs/2603.15031)

## 发送与接收

每个 block 在 attention 前，将原本就需要计算的 RMSNorm(h) 的 512 个坐标逐个变换为 c = x − 2 floor((x+1)/2)，保留到下一个 block。该 block 的 attention 和 FFN 各自用本地归一化读数 q 解码，先计算 p = (c−q) 在 [−1, 1) 的中心余数，再把 q + p(1−p²) 交给分支。等价地，在最近和次近的两个候选值之间取均值，次近候选的权重为 |p|³/2。差异很小时修正近似等于差异本身，两个候选等距时修正为零。普通加法残差保持贯通，第一个 block 直接使用普通读法，最后一个 block 只接收。侧路只覆盖相邻 block，同一 token 内传递。余数使用 BF16，未量化为少数离散码，也未减少缓存字节。模型与 vanilla 均为 58,720,256 个参数。

Wyner–Ziv 型模量化器已将接收方的侧信息用于分布式均值估计。这里检验的是现代因果语言模型两层之间的连续余数与平滑多解读出。2026-12-09 检索 modulo residual connection、periodic hidden state、lattice decoder side information、depth skip 和 causal LM pretraining；所查资料中未找到直接预训练对照。仓库已有的观测残差和分组奇偶约束分别传递线性约束、同层通道关系。[模量化与侧信息](https://proceedings.mlr.press/v130/mayekar21a.html) · [观测残差](../observation-residual/REPORT.md) · [分组奇偶约束](../parity-marginal-residual/REPORT.md)

## 配对设计

以普通 vanilla a2793a7e 为主对照，沿用原输入和输出词表，关闭 VE 和 smear。seed 42、8×512、2K packed FineWeb-Edu、1,000,013,824 tokens，同一优化器、数据次序和零初始化输出投影。假设要求从零训练带来独立 CE 收益。同权重在 40 步、7,750 步和完整终点分别测量正常读法、切断余数、错位接收和直接读取上一层原值。错位对照让每个通道借相邻通道的 q 消歧，仍将同一函数给出的有限修正加回原通道。正常读法好于切断与错位支持模型使用了通道匹配的侧信息；直接读原值提供额外的解释性对照。

同卡 GPU 检验解析解与梯度、平移周期性、主干初始化、因果前缀、增量推理、2→40 步恢复和有限梯度。候选每步耗时至多高 15%。第 7,750 步 CE 须 ≤3.6679356122 才继续，完整预算 CE ≤3.2089092016 后核验 test、成本并更新榜单。[1B 协议](../../AGENTS.md#默认-goal)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-depth-remainders-s42-1b](configs/f7bc488e.json) | 主动终止 | 253952000 | 3.76053 | 0.03260 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: f7bc488e@主动终止@253952000@3.76053@0.03260 -->

**实测结论** H100 上第 7,750 步（253,952,000 tokens）的验证 CE 为 3.760531，普通 vanilla 为 3.727936。候选比基线高 0.032596，按约定早停。初始化后的 32 个同点中仅 1 个领先，最近一亿 tokens 的 13 个配对点平均高 0.030107。

同一组权重在完整 dev 上正常解码的 CE 为 3.760517，切断余数为 4.730557，将解码依据错移一个通道为 5.169909，改为读取早层原值为 6.473060。模型学会了利用匹配的余数和接收状态。从零训练时，这种依赖未带来同预算收益。

两组各有 58,720,256 个参数。同一张 H100 的短测中，余数和 vanilla 分别为 479,713 与 475,673 tokens/s，实测步时比为 0.9916，峰值 allocated 显存分别为 6,475,573,760 和 5,770,930,688 字节。[早停简表](../quarter-stops.csv) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/f7bc488e)

<!-- agent:end -->
