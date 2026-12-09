# 后层能否使用同一批残差写入的逆序复合结果？

给定各层实际算出的写入，vanilla 只保存它们的和。一次将状态平移 f 的操作，与另一次平移交换次序，结果相同。本实验让每笔写入还能缩放到输入词向量的位移。在同一 token 上保存两种读数，一种按写入的计算顺序执行这些操作，另一种倒过来执行已经算好的操作。后面一层遇到的状态相同时，另一种次序仍可能提供不同的信息。

例如取词向量为 0。第一条历史先加 1，再乘 9/8；第二条先保持不变，再乘 9/8 并加 9/8。两者的顺序终点和累计缩放都相同，逆序执行的终点分别是 1 和 9/8。用同一组权重固定只读顺序终点，即可检验模型是否用到了这种差异。

## 单次分支计算

对每个词元和每组 64 个通道，令 e 为 vanilla 的归一化输入词向量。普通 attention 或 FFN 从当前读数求出一次平移 f。由同一个归一化分支输入做两次分组仿射投影，以 a=exp(log(2) tanh(s)/4) 给出正的缩放，以 w=sigmoid(r) 给出读取逆序结果的比例。该次操作是 T(x)=e+a(x−e)+f。记 U、V 分别为此前操作按顺序和逆序施于 e 的终点，A 为此前缩放的乘积。从 U=V=e、A=1 开始，更新为

    U′ = U + (a−1)(U−e) + f
    V′ = V + A f
    A′ = A a
    h′ = U′ + w(V′−U′)

在逆序路径上，新操作最先作用于 e，故它的平移还要乘全部旧操作的缩放。两条路径都只用当前词已经求出的分支输出，先前的注意力和 FFN 无需重新运行。初始化两项控制投影均为零，a=1、w=0.5，两条路径给出相同的普通残差。16 处的 A 介于 1/16 和 16 之间。累计比例为 FP32，向量按主干精度在层间保存。没有新增按词查表参数，沿用普通 KV cache。新增 16,640 个参数使用 routing AdamW。

## 前作与配对检验

矩阵词嵌入的双向 CMOW 在**序列位置**上复合词矩阵，DepthSSD 在 Transformer **深度**上做状态空间混合。仓库的 depth-area 保存跨层二阶有向面积，frame-transport 同时旋转两根坐标轴。本实验只用普通分支产生的一组仿射写入，随深度查询这组操作按两种次序复合的精确结果。2026-12-09 以 reverse-order affine composition、anti-chronological residual、bidirectional matrix composition、depth residual routing 检索，未找到同一配方在现代因果 LM 预训练中的直接配对。[双向 CMOW](https://arxiv.org/abs/2109.08449) · [DepthSSD](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) · [有向面积](../depth-area/REPORT.md) · [双轴旋转](../frame-transport/REPORT.md)

在预检第 40 步与正式第 7,750 步、完整终点，固定权重与 dev 目标，比较学习的双序读法、仅顺序、仅逆序、各半和普通相加。若双序不能优于仅顺序读法，则缺少利用逆序路径带来收益的实测证据。正式从零训练按 seed 42、8×512、FineWeb-Edu packed 2K、相同普通词表、无 VE/smear，对照 a2793a7e。同卡 40 步单步耗时增幅上限 15%。253,952,000 tokens 需比 vanilla 至少低 0.06；达到 1,000,013,824 tokens 时改善至少 0.03 可保留。完整验证 CE ≤3.208909201622009 时核验测试集和排行榜。[协议](../../AGENTS.md#默认-goal)

<!-- sync:begin -->
<!-- sync:end -->

<!-- agent:begin -->
<!-- agent:end -->
