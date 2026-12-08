# 同一残差更新是否应该对所有词元有相同方向？

组名 `lexical-residual-rotation`，属于 vanilla 架构研究。Vanilla 在每个位置用同一个输出投影解释注意力或 FFN 的消息。这里检验词元能否有自己的写入方向，例如当两个位置收到相同的上下文消息时，词元身份可以改变该消息强调的特征。每次子层只旋转即将写入的更新向量，随后照常加回当前位置。

每个词元有 256 个可训练的实数 u，对应宽度 512 的 256 对坐标。c = (1 − u²)/(1 + u²)，s = 2u/(1 + u²)。对更新中的一对坐标 (a, b)，写入 (ca − sb, sa + cb)，在实数运算下每对坐标的平方和守恒。8 层的 Attention 和 FFN 都使用当前位置输入词元的同一行；c、s 每次前向只计算一次。u 从零开始，初始旋转是恒等映射，已有网络权重与基线逐一配对。BF16 表与输入词嵌入使用相同 AdamW 超参数。新增 8,388,608 个查表参数，模型共 67,108,864 个参数；密集矩阵 FLOPs、KV cache、序列长度和 token 预算与 vanilla 一致。按每对坐标 6 次乘加、反向约 2 倍前向估算，每步从 9,896,409,956,352 增至 9,898,976,870,400 FLOPs（+0.026%）。实际逐元素运算和额外优化器带宽由同卡短测计入。

## 前作

矩阵向量递归网络用词矩阵表达词如何修饰相邻成分。Lappin 和 Bernardy 探索用酉矩阵编码词并通过矩阵乘法组合，两者都提供了把词看作算子的先例。[Socher 等](https://aclanthology.org/D12-1110/) · [Lappin 与 Bernardy](https://aclanthology.org/2022.cmcl-1.2/)

现代预训练的近邻包括 Three-Phase Transformer 在 Attention 和 FFN 之间按通道分组旋转隐藏表示，以及 Gemma 3n 的逐层词嵌入。这里由输入 token ID 选择旋转，并在每个子层的残差写入处复用。2026-12-08 检索 token-dependent residual rotations、lexical orthogonal writes、word-specific operators、per-layer embeddings 和 Givens rotations 等组合，未找到这组具体约束在现代因果 LM 预训练中的直接实验。[Three-Phase Transformer](https://arxiv.org/abs/2604.14430) · [Gemma 3n](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)

## 配对与判据

对照 vanilla `a2793a7e`，从零 seed 42，FineWeb-Edu packed 2K，8 层 × 512、4 头，每步 32,768 tokens，共 30,518 步。GPU 预检覆盖正交性与解析梯度、恒等时的 vanilla 等价、实际 NTP 对相位表的梯度、因果前缀、KV 缓存、恢复及 40 步配对测速；第 11–39 步累计耗时允许至多增加 15%。第 7,750 步实验 CE 须 ≤ 3.6979356122 才继续。完整预算 CE ≤ 3.2626530242 为明确正结果，≤ 3.2089092016 达到接近 Chord 的目标。最终决策用基线原值计算。[配对协议与曲线](../channel-normalized-attention/vanilla-1b.json)

## 实测结果

第 7,750 步（253,952,000 tokens），实验验证 CE 为 3.795800269，同点 vanilla 为 3.727935612。H200 同卡短测中，实验为 495,634 tokens/s，vanilla 为 506,957 tokens/s，单步耗时增加 2.28%。作业按预登记门槛停止并正常回传。已清理该组 checkpoint，结果与配置保留。[配对数据](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/46a2a74d)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-token-rotation-s42-1b](configs/46a2a74d.json) | 主动终止 | 253952000 | 3.79580 | 0.06786 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 46a2a74d@主动终止@253952000@3.79580@0.06786 -->

**实测结论** 32 个训练后的共同验证点中，有 1 个低于 vanilla。最小 ΔCE 为 -0.01329（第 50 步），停止点 ΔCE 为 +0.06786。

**分析** 在 40 步短测中，实验 CE 比基线低 0.04962。正式训练首次验证仍领先，但从第 250 步起每次验证的 CE 均更高。最后五个点的差值从 +0.07968 收窄到 +0.06786，仍高于基线；本次配方的短测收益没有延续。

**待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。

<!-- agent:end -->
