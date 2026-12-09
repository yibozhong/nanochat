# 同样的残差终点，跨层写入的先后是否影响下一词预测？

普通加法只能把给定的若干次写入传给下一层的总和。在四维特征组内额外记录残差路径的六个有向面积，接收层就能区分先写入 u 再写入 v 和相反的次序。每个位置只跨深度累积，注意力、FFN、输入 embedding 以及 KV cache 均沿用普通 vanilla。

## 写入和读取

以归一化的词元 embedding 为第一段路径。设 p 为到当前层的位移总和，A 为反对称的面积矩阵，E 为各段位移平方均值之和。每次子层给出普通残差位移 u。用旧 p 更新 A ← A + (upᵀ−puᵀ)/2，然后令 p ← p+u，E ← E+mean(u²)。实现只存四维分组的六个独立面积分量。分支和词表头读取 p + A q /(2√(E+0.0025))，其中 q = b + g⊙p/√(mean(p²)+0.0025)。每个接收端有独立的 b、g，初始化为零和 0.5。这个初值使端点在出现非共线写入后即可受到面积影响。若面积恒为零，所有读写都还原为普通加法。两次写入互换时，端点和 E 相同，面积中这两段的贡献反号。8 层宽 512 共增加 16,384 个 routing 参数。

## 前作和对照

路径签名及其二阶面积是已有数学工具。Neural RDE 和 Rough Transformer 在时间序列输入上计算签名。仓库内 lexical-signature-values 曾在 VE 表上对相邻三个词元做有序组合。本组对每个位置累积 Attention 和 FFN 的实际写入，用二阶深度统计改变下一个分支的输入，词表参数与 vanilla 相同。Deep Delta Learning 的已有因果 LM 实验则沿选定方向覆写当前状态。检索了 path signature、Lévy area、depth-wise log-signature、Heisenberg residual 和有序深度写入，在核对的现代因果预训练工作中未找到这一深度面积读出。[Neural RDE](https://proceedings.mlr.press/v139/morrill21b.html) · [Rough Transformer](https://arxiv.org/abs/2405.20799) · [Deep Delta Learning](https://arxiv.org/abs/2601.00417) · [词元顺序实验](../lexical-signature-values/REPORT.md)

## 预登记

主对照为普通 vanilla a2793a7e。按 seed 42、8×512、4 头、packed FineWeb-Edu 2K、同数据顺序与优化器从零训练，关闭 VE、smear、额外 embedding。同卡短测的步时增加须 ≤15%。第 7,750 步验证 CE ≤3.6679356122 继续；完整 30,518 步、1,000,013,824 tokens 的验证 CE ≤3.2626530242 可保留，≤3.2089092016 达到 Chord 量级。逐项验证显式所有写入对之和的面积与读出梯度、交换顺序与零面积极限、初始权重、参数及优化器、前缀因果和 KV cache。预检再核对断点恢复及与 vanilla 的步时。

## 25% 结果

| 第 7,750 步 · 253,952,000 tokens | 验证 CE | 路径面积减去对照 |
|---|---:|---:|
| 路径面积 | 3.721545 | — |
| 普通 vanilla | 3.727936 | -0.006390 |
| Block AttnRes | 3.669238 | +0.052307 |
| 默认 Chord | 3.637295 | +0.084250 |

第 7,750 步相对普通 vanilla 的 CE 改善为 0.006390，低于预登记的 0.06。作业已停止，归档含初始点在内的 33 个验证点，专属权重已清理。最终验证和测试 CE 留空。[配对数据](comparison.json) · [W&B 记录](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/b60ea957)

在同一张 H200，将六个面积分量连续存放、融合读写并按 token 分块归约查询梯度后，四项 CUDA 检查及 2→40 步断点恢复通过。正式预检中，本方法 465,720 tokens/s，vanilla 509,499 tokens/s，步时增加 9.40%。峰值分配显存分别为 8.04 和 5.77 GB。新增的 16,384 个参数用于读出面积。

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-depth-area-s42-1b](configs/b60ea957.json) | 主动终止 | 253952000 | 3.72155 | -0.00639 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: b60ea957@主动终止@253952000@3.72155@-0.00639 -->

**实测结论** 训练后的 32 个配对验证点中，路径面积在 24 个点优于普通 vanilla。最后约一亿 tokens 的 13 个点，实验 CE 减去 vanilla 的平均差为 -0.00511。

**分析** 该读出能区分通往同一端点的写入顺序，但在本次配对中，四通道局部面积带来的收益没有达到早停门槛。

**待验证** 本次曲线截至 25.4% 预算，完整 1B 的效果未知。

<!-- agent:end -->
