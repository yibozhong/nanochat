# 一个分支的输出能否同时旋转两个特征方向？

把每个 token 的隐状态表示为两个正交、等长的宽度向量 h、t。一个 Attention 或 FFN 只计算一次，它的输出指定特征空间中的旋转平面，两根轴随之一起转动。接收子层可在这两根轴所张成的平面中选择读取方向。词表头读取第一根轴。研究问题是，一个携带方向的坐标系能否替代逐层相加，在没有额外词表的情况下取得 Chord 量级的改善。

## 计算与初始化

h 取 vanilla 原始归一化输入，t 在其每对通道施加固定的 90° 旋转，因此内积为零且等长。每个子层有三个共享标量：读取角、写入角和步长的 logit。设 p 为按写入角混合的两轴，u 为普通 Attention 或 FFN 的输出；用 u 的 RMS 和方差下限 0.05² 得到有界的缩放系数。以均值内积构造 A(x) = scale·(u〈p,x〉−p〈u,x〉)。对两根轴同时应用 (I−A)⁻¹(I+A)。A 秩至多为二，可用闭式点积和向量加法实现。有限精度下用 FP32 计算系数，写回 BF16。每子层只增加三个标量。u 为零时两轴保持恒等，因此零输出投影时模型的初始 logits 与普通 vanilla 相同。

## 前作与本组区别

Orthogonal Updates 将单流的分支输出投到当前状态的法面再相加。oHC 在多个流之间学习正交混合。EΔ-MHC-Geo 用输入相关的低秩 Cayley 生成元，已在合成任务中检验自适应等距旋转。本组沿用 Cayley 代数，旋转的对象是 D 维特征空间内的两根轴，直接用分支输出和写入轴确定旋转平面，下一层可读取同一坐标系的另一个方向。Chord 则显式学习残差位置、速度与二者的更新。2026-12-08 检索了 Cayley 残差、逐 token 两标架、正交更新与语言模型预训练，所核对论文中没有这一输入、读出与联动旋转的完整配方。[Orthogonal Updates](https://papers.neurips.cc/paper_files/paper/2025/file/67c15da4a9340140c60783d9a175fd3f-Paper-Conference.pdf) · [oHC](https://arxiv.org/abs/2609.02672) · [EΔ-MHC-Geo](https://arxiv.org/html/2605.06729v1) · [Chord](../connections/ngpt/CHORD.md)

## 预登记

普通 vanilla a2793a7e 为主对照，球面单流消融 33c7f10a 和默认 Chord 7337b20d 提供参考。按 1B、8×512、4 头、seed 42、FineWeb-Edu packed 2K 从零训练。VE、smear 关闭。相对普通 vanilla 增加 48 个标量，使用 routing AdamW。第 7,750 步验证 CE ≤3.6979356122 才继续；完整预算 CE ≤3.2626530242 可保留，≤3.2089092016 可判定达到 Chord 量级。GPU 预检将闭式变换与显式矩阵求解及梯度配对，检验 Gram 矩阵、零力极限、前缀因果、解码、断点恢复、词表参数以及同卡步时增加不超过 15%。

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-frame-transport-s42-1b](configs/2d390a25.json) | 准备中 | — | — | — | a2793a7e |

[完整验证曲线数据](curves.csv)

<!-- sync:end -->
