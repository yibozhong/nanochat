# 残差写入能否在用完后自动失效？

组名 `writer-expiry`，归入残差连接架构。普通加法让一次 Attention 或 FFN 写入在随后所有深度以相同权重可见。本组检验写入者能否提前区分临时工作信息与可直接用于预测的信息。沿用普通 vanilla + VE，改变单一机制，即源子层决定一次更新各部分的寿命。[普通 VE 对照](../chord-value-embeddings/REPORT.md)

## 架构

每个子层先按普通网络计算更新 u。每头分两组，按组对 u 做带 0.25 方差下限的 RMS 缩放，用两组带偏置的投影得到 sigmoid 输出 a 和 b。将 u 分成三个方向相同的部分。a·u 可供下一个子层读取；(1−a)b·u 可供接下来四个子层读取；(1−a)(1−b)·u 则永久可见。三份之和为 u，发出后的第一次读取能看到完整更新。后续每个位置单独减去此时到期的份额。使用四个定长向量缓存未来应减的量，不需要遍历任意早的隐藏状态。词表头仅读取原始输入与永久写入之和。临时份额对后续子层的间接影响会保留下来。

分配函数只读写入者的 u。初始权重为零，偏置使三类份额为 0.25、0.25、0.50。每个 Attention 或 FFN 独立学习自己的分配。普通 VE 的四张词表、门控、参数初始化和优化器配方均沿用。8×512 下相对 VE 新增 16,640 个 routing 参数，使用原有 routing AdamW。零输出投影使初始 logits 与配对 VE 相同。前向可见状态与到期缓存使用 BF16，计算缩放、分配和到期减法使用 FP32；队列只跨模型深度，不增加自回归 KV cache。

## 前作与范围

Expire-Span 已在语言建模中学习从何时起移除源词元的序列记忆，证明写入者决定寿命的想法有直接前史。这里过期的是同一位置的残差更新，时间单位为注意力或 FFN 子层，空间注意力保留完整上下文。Janiak 等观察到已有语言模型会学出擦除早期写入的组件，本组把部分擦除时间明确交给原写入者。[Expire-Span](https://proceedings.mlr.press/v139/sukhbaatar21a.html) · [残差擦除分析](https://arxiv.org/abs/2310.07325)

DepthSSD 已在 125M 至 1B 语言模型的预训练中用状态空间方法进行深度混合。离散到期队列也是线性状态空间缓存的一种，新增假设是每个写入者分配非负、合计为一的有限寿命和永久份额，输出头仅读取永久份额。AttnRes 是读取方对历史块选择权重，MUDDFormer 根据接收层上下文生成多路混合。2026-12-08 交叉检索了残差写入寿命、逐层有限冲激响应、深度遗忘、Expire-Span、临时特征和持续特征，未找到使用这一到期和读出规则的现代因果预训练对照。[DepthSSD](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) · [AttnRes](https://arxiv.org/abs/2603.15031) · [MUDDFormer](https://proceedings.mlr.press/v267/xiao25d.html)

## 配对与判据

正式对照普通 VE `ff02097b`，只将相对它的差值解释为到期机制的增量。会话的总改善用无 VE 的普通 vanilla `a2793a7e` 计算。维持 seed 42、FineWeb-Edu packed 2K、8×512、4 头、32,768 tokens/步和 30,518 步预算。GPU 验证逐深度的可见流和永久流是否等价于显式求和，比较梯度、初始 logits、因果前缀、解码缓存、2→40 步断点恢复和同卡第 11–39 步步速。单步时间最多比普通 vanilla 高 15%。第 7,750 步验证 CE 须 ≤3.6979356122；完整预算 ≤3.2626530242 达到保留线，≤3.2089092016 达到约定的 Chord 量级。该终点需要比普通 VE 再改善 0.021632。完整报告包含两条参照的曲线与测试 CE。[VE 曲线](../lexical-signature-values/vanilla-ve-1b.json) · [普通 vanilla 曲线](../channel-normalized-attention/vanilla-1b.json)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-ve-writer-expiry-s42-1b](configs/1b27a757.json) | 准备中 | — | — | — | ff02097b |

[完整验证曲线数据](curves.csv)

<!-- sync:end -->
