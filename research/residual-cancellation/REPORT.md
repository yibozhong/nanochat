# 残差写入相互抵消后，后续层还能利用这部分信息吗？

组名 `residual-cancellation`，属于 vanilla 残差架构研究。两层先后在一个通道写入 +3 和 −3，或者两层都写入 0，普通加法都给出 0。本实验让下游子层能区分这两种历史。假设是上下文中反复被加强又被抑制的特征，对下一个 token 仍有预测价值。

对于每个 token、每个通道，x 保留输入嵌入和已发生写入的和，A 保留这些写入的绝对值之和，初始取 x = RMSNorm(embedding)、A = |x|。令 C = max(0, A − |x|)/2。实数运算下，C 正好等于累计正写入与累计负写入绝对值中较小的一项。每个 Attention、FFN 和最终输出读 x + g ⊙ C，再沿用原来的 pre-norm。每个分支只执行一次，其实际输出 f 分别更新 x ← x + f、A ← A + |f|。第一个 Attention 没有抵消量，直接读 x。其余 16 个读出各有独立的 512 维向量 g，初值为零，采用 routing AdamW。两个状态都使用 BF16。每次读出用 FP32 合成并缩回 BF16，通道增益的广播梯度用 FP32 归约。新增 8,192 个参数，共 58,728,448 个，矩阵乘法与 KV 缓存大小沿用 vanilla。按逐元素算术并估算反向为两倍前向，每步为 9,900,436,488,192 FLOPs，比 vanilla 增加 0.041%。

## 前作

CReLU 在卷积层内保留相反符号的响应；本实验统计同一特征跨深度的正负写入。AttnRes 用学习到的权重选择不同深度的输出，Hyper-Connections 学习在多条残差流间混合。本实验仅携带带符号和与绝对值和，利用抵消量读取历史。2026-12-08 检索 sign-separated residual accumulation、absolute residual stream、cancellation across depth 和 positive/negative residual writes，未找到直接在现代因果 LM 预训练中采用此读写规则的工作。[CReLU](https://proceedings.mlr.press/v48/shang16.html) · [Attention Residuals](https://arxiv.org/abs/2603.15031) · [Hyper-Connections](https://arxiv.org/abs/2409.19606)

## 配对与判据

对照 vanilla `a2793a7e`。FineWeb-Edu packed 2K，seed 42 从零，8 层 × 512、4 头，零初始化 Attention 输出与 FFN down，每步 32,768 tokens，共 30,518 步。同卡预检比较第 11–39 步耗时，最多增加 15%，并核验独立公式、梯度、等价初始化、因果、KV 缓存和断点恢复。第 7,750 步验证 CE 须 ≤ 3.6979356122 才继续。完整 1B 的 CE ≤ 3.2626530242 为明确改善，≤ 3.2089092016 达到 Chord 改善的九成。按基线全精度判定。[参考曲线和协议](../channel-normalized-attention/vanilla-1b.json)

## 实测结果

第 7,750 步（253,952,000 tokens），实验验证 CE 为 3.728606284，同点 vanilla 为 3.727935612。H200 同卡短测中，实验为 469,195 tokens/s，vanilla 为 505,998 tokens/s，单步耗时增加 7.84%。作业按预登记门槛停止并正常回传。已清理该组 checkpoint，结果与配置保留。[配对数据](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/0115337c)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-cancellation-read-s42-1b](configs/0115337c.json) | 主动终止 | 253952000 | 3.72861 | 0.00067 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 0115337c@主动终止@253952000@3.72861@0.00067 -->

**实测结论** 32 个训练后的共同验证点中，有 17 个低于 vanilla。最小 ΔCE 为 -0.00506（第 3,750 步），停止点 ΔCE 为 +0.00067。

**分析** 稳定的 FP32 读出通过恢复和数值检查。从全程曲线看，两臂交替领先，即使在优势最大的验证点也只降低 0.00506；最后五点的差值仍在 −0.00135 至 +0.00386 之间。额外状态在这一配置下未形成可保留的收益。

**待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。

<!-- agent:end -->
