# FFN 的特征方向应该在所有上下文中固定吗？

普通 Transformer 的每个 FFN 都用固定矩阵读取和写入残差。要表达“顺着前文已有的方向继续”，这些矩阵需要从隐藏状态里分别学出前文的方向以及当前特征与它的关系。本组检验另一种参数共享方式。让前缀为每组通道选出一个有明确含义的坐标，即“在已见词元平均方向上的投影”。相同的 FFN 权重在这套局部坐标中工作，并把结果变回原残差坐标。

## 前缀和局部坐标

在每个 packed 序列内，取严格早于 t 的原输入 embedding，按 vanilla 的逐词 RMS 归一化后累加。将 512 个通道分成 64 组，每组八维。令 u 为该组前缀和的单位方向，e 是组内第一根坐标轴，n 是 u−e 的单位方向。Householder 反射 Hx = x−2n(n·x) 满足 H u = e 和 H H x = x。因此局部坐标的第一维等于 x 在 u 上的投影。同组前缀和的平方范数或 u−e 的平方范数 ≤10⁻¹² 时采用恒等变换。归一化与投影均以 FP32 计算，主干激活沿用 BF16。

每个 token 的反射在进入主干时只求一次，各层复用。Attention 产生更新后，记该位置的残差为 h。本次 FFN 写入为 H FFN(RMSNorm(H h))，随后照常加回 h。FFN 的两个矩阵和 ReLU² 与 vanilla 相同。训练允许梯度经 H 回到此前的原输入 embedding。相同的当前词元可以随前缀改变坐标系。生成时每个样本只在 KV cache 外保存一个宽度为 512 的 FP32 前缀和，窗口内无需外部数据或按词元存储的参数。

## 可证伪预测与前作

若 FFN 中有用的特征是相对于前文定义的，这组参数共享应降低同预算的验证 CE。如果不同文本的组内均值趋向同一方向，该变换就接近固定换基，固定换基可以吸收到原 FFN 的两个矩阵里。数学对照核验每组的前缀对齐、两次反射复原和对前缀的梯度。没有前缀时，两模型在共享权重下输出相同。主实验衡量该机制对全部下一词预测的净效果。

Kaba 等以规范坐标将变换群相关的输入交给普通网络，实际任务包括图像分类和点云。Three-Phase Transformer 在因果 LM 中按通道分组，在 Attention 与 FFN 之间做分块旋转。既往仓库的 lexical-residual-rotation 让当前 token 的专属表单向旋转写入，frame-transport 沿深度维护位置和切向量。本组从严格前缀求坐标，成对变换 FFN 的读和写。检索了 local canonicalization、Householder-conjugated MLP、causal prefix frames 和 context-dependent feed-forward bases，核对的现代 LM 预训练文献中未见这一对照。[Kaba 等](https://proceedings.mlr.press/v202/kaba23a.html) · [Three-Phase Transformer](https://arxiv.org/abs/2604.14430) · [词元写入旋转](../lexical-residual-rotation/REPORT.md) · [跨深度移动标架](../frame-transport/REPORT.md)

## 主配对

普通 vanilla a2793a7e 为主对照，Chord 7337b20d 为收益参照。纯 vanilla 主干 8×512、4 头、2K 全因果 FA2、零输出投影、FineWeb-Edu packed、seed 42、30,518 × 32,768 tokens。VE 和 smear 关闭，新增可训练参数为零。GPU 同卡验证分组变换的密集参考与梯度、因果性、分块解码和分支缓存、2→40 步恢复及步时开销 ≤15%。第 7,750 步同 token 验证 CE 改善至少 0.06 才继续。完整 1B 改善 ≥0.03 可保留，终点 dev CE ≤3.2089092016 达到目标。[基线曲线](../channel-normalized-attention/vanilla-1b.json)

## 25% 早停

第 7,750 步（253,952,000 tokens）的完整词表验证 CE 为 3.732549，比同点 vanilla 的 3.727936 高 0.004613。未达到改善 0.06 的预登记门槛，作业已停止。同点默认 Chord 为 3.637295。实验与 vanilla 均有 58,720,256 个可训练参数。配对 H200 单步耗时长 9.59%。 [早停简表](../quarter-stops.csv)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-prefix-frame-ffn-s42-1b](configs/cf178638.json) | 主动终止 | 253952000 | 3.73255 | 0.00461 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: cf178638@主动终止@253952000@3.73255@0.00461 -->

训练后的 32 个共同验证点中，有 5 个优于同 token 的 vanilla。最后一亿 tokens 的 13 个共同点，实验减 vanilla 的平均 CE 为 +0.004681。

<!-- agent:end -->
