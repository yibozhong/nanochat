# FFN 应该反复写入一个持续激活的特征，还是记录它何时发生变化？

普通 FFN 的一个神经元若在连续两个词上产生相同的正激活，就会在两处写入相同强度的信号。这里保留一半神经元报告特征本身，另一半专门报告本次响应偏离上个词局部趋势的程度。例如同一个检测器从 +1 变为 −1，常规 ReLU² 此时沉默，但线索消失本身可能有助于预测后继。

## 机制及对照

令 a 和 b 分别为同层同一神经元在上一词和当前词的 FFN 上投影，φ(x)=max(x,0)²。变化检测器取 D(b,a)=φ(b)−φ(a)−2 max(a,0)(b−a)，即从实际响应中减去在上个词处用切线预计的响应。这是 φ 的 Bregman 散度，值非负。持续同值给零，两个正值间变化给 (b−a)²，新激活给 b²。从 +1 变为 −1 得 3，从 −1 到 +1 得 1。实作采用 (max(b,0)−max(a,0))²+2 max(a,0)max(−b,0)，避免大数相减。变化值用 FP32 计算后缩回原激活精度，普通半幅沿用原来的 ReLU²，再由原下投影一起写入。

所有 8 层的 2,048 个神经元均等分两组，方向和下投影由模型学习。行首取 a=0，恢复普通首词响应，行内继续沿用 packed 序列顺序。只读当前及以前的输入，增量生成每层每个样本仅保留上一词的 1,024 个变化检测器预激活。所有稠密矩阵、输入和输出词表、58,720,256 个参数和训练优化器均沿用普通 vanilla。

若单纯提供相邻词差分就已足够，则定向散度没有独立作用。用同一套权重在第 40、7,750 和 30,518 步读出四种完整 dev CE：D(b,a)，交换两端的 D(a,b)，ReLU(b−a)²，以及全宽普通 ReLU²。交换两端只使用已观察到的两个词。只有跨越零点时两种散度才有差别，因此这项干预可以区分模型是否使用了开启与关闭的方向。主结果取从零训练对普通 vanilla a2793a7e 的同点 CE 差。

Bregman 散度是已有的凸分析工具。Primer 已在因果预训练中采用 ReLU² 和 Q/K/V 的短卷积。仓库的 event-age-ffn 测量离此前事件有多远，causal-shear-ffn 将 FFN 的输入及写入换到相邻词定义的可逆坐标。此次直接改变的是单个检测器的响应。2026-12-09 检索 causal LM Bregman activation、consecutive preactivation divergence、temporal FFN quadratic differences 和 rectifier tangent residual，所查现代预训练工作中未发现把相邻预激活的定向散度作为 FFN 写入强度的直接实验。[Bregman](https://www.sciencedirect.com/science/article/pii/0041555367900407) · [Primer](https://arxiv.org/abs/2109.08668) · [事件年龄](../event-age-ffn/REPORT.md) · [因果剪切](../causal-shear-ffn/REPORT.md)

## 协议

FineWeb-Edu packed 2K，seed 42、8×512，原输入 embedding、无 VE/smear，32,768 tokens/步，共 30,518 步。同卡 40 步要求步时增加不超过 15%。第 7,750 步要求 dev CE ≤3.6679356122。1B 改善 0.03 可保留；终点 dev CE ≤3.2089092016 后核验 test、开销及同协议排行榜。[默认 goal](../../AGENTS.md#默认-goal)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-ffn-feature-innovation-s42-1b](configs/a61108ac.json) | 主动终止 | 253952000 | 3.74136 | 0.01342 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: a61108ac@主动终止@253952000@3.74136@0.01342 -->

**实测结论**　H200 上从零训练到第 7,750 步（253,952,000 tokens）。当前验证 CE 为 3.741359，比同点普通 vanilla 的 3.727936 高 0.013423，未达到改善 0.06 的继续条件。32 个非零配对点中有 6 个优于 vanilla，最近一亿 tokens 平均比 vanilla 高 0.011193。参数量与 vanilla 相等，同卡短测单步耗时增加 1.78%。

**分析**　同一检查点在完整 dev 上，原定向散度 3.741311，交换相邻两端 3.851964，单向正差的平方 9.160098，全部改回普通 ReLU² 为 4.006689。该干预衡量模型训练后对响应形式的依赖。与从零普通 vanilla 的主配对决定本次早停。

<!-- agent:end -->
