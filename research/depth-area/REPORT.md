# 同样的残差终点，跨层写入的先后是否影响下一词预测？

普通加法只能把给定的若干次写入传给下一层的总和。在四维特征组内额外记录残差路径的六个有向面积，接收层就能区分先写入 u 再写入 v 和相反的次序。每个位置只跨深度累积，注意力、FFN、输入 embedding 以及 KV cache 均沿用普通 vanilla。

## 写入和读取

以归一化的词元 embedding 为第一段路径。设 p 为到当前层的位移总和，A 为反对称的面积矩阵，E 为各段位移平方均值之和。每次子层给出普通残差位移 u。用旧 p 更新 A ← A + (upᵀ−puᵀ)/2，然后令 p ← p+u，E ← E+mean(u²)。实现只存四维分组的六个独立面积分量。分支和词表头读取 p + A q /(2√(E+0.0025))，其中 q = b + g⊙p/√(mean(p²)+0.0025)。每个接收端有独立的 b、g，初始化为零和 0.5。这个初值使端点在出现非共线写入后即可受到面积影响。若面积恒为零，所有读写都还原为普通加法。两次写入互换时，端点和 E 相同，面积中这两段的贡献反号。8 层宽 512 共增加 16,384 个 routing 参数。

## 前作和对照

路径签名及其二阶面积是已有数学工具。Neural RDE 和 Rough Transformer 在时间序列输入上计算签名。仓库内 lexical-signature-values 曾在 VE 表上对相邻三个词元做有序组合。本组对每个位置累积 Attention 和 FFN 的实际写入，用二阶深度统计改变下一个分支的输入，词表参数与 vanilla 相同。Deep Delta Learning 的已有因果 LM 实验则沿选定方向覆写当前状态。检索了 path signature、Lévy area、depth-wise log-signature、Heisenberg residual 和有序深度写入，在核对的现代因果预训练工作中未找到这一深度面积读出。[Neural RDE](https://proceedings.mlr.press/v139/morrill21b.html) · [Rough Transformer](https://arxiv.org/abs/2405.20799) · [Deep Delta Learning](https://arxiv.org/abs/2601.00417) · [词元顺序实验](../lexical-signature-values/REPORT.md)

## 预登记

主对照为普通 vanilla a2793a7e。按 seed 42、8×512、4 头、packed FineWeb-Edu 2K、同数据顺序与优化器从零训练，关闭 VE、smear、额外 embedding。同卡短测的步时增加须 ≤15%。第 7,750 步验证 CE ≤3.6679356122 继续；完整 30,518 步、1,000,013,824 tokens 的验证 CE ≤3.2626530242 可保留，≤3.2089092016 达到 Chord 量级。逐项验证显式所有写入对之和的面积与读出梯度、交换顺序与零面积极限、初始权重、参数及优化器、前缀因果和 KV cache。预检再核对断点恢复及与 vanilla 的步时。

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-depth-area-s42-1b](configs/b60ea957.json) | 排队 | — | — | — | a2793a7e |

[完整验证曲线数据](curves.csv)

<!-- sync:end -->
