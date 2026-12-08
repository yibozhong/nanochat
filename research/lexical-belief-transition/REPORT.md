# 每次写入残差前，允许一个特征改变其状态

组名 `lexical-belief-transition`，归入残差更新架构。普通残差 h+u 可以解释为在固定二元状态的 log odds 上累加证据 u。本组检验能否放宽“同一个特征在所有层表示同一状态”的假设：一次子层可把部分概率分配回词元特有的稳态，再用当前分支的输出更新 odds。每个 token 的每个通道单独维护一个实数 h，注意力、FFN、词表输出与训练目标均沿用 vanilla。

## 计算

令 p=sigmoid(h)，q=sigmoid(E+L)，其中 E 是归一化输入词向量，L 是按词元查出的可训练偏移。每相邻两层共享一组偏移，8 层共四组。每个 attention 或 FFN 子层的每个通道学习一个重置概率 r=0.02+0.46·sigmoid(ρ)，ρ 初值 −0.75，r 约为 0.168。先执行二状态马尔可夫转移得到 p′=(1−r)p+r q，再令 h′=logit(p′)+u。u 是原始分支的残差输出，等价于乘一个似然比 exp(u)。这给出了一个确定的网络更新，无需对隐藏状态采样，也未假定分支输出具有经校准的统计含义。

实现使用中心化的 log1p 形式，对“保持”与“重置”两侧分别计算，概率计算用 FP32。转移前的 h 和词元先验 logit 分别截在 ±16 和 ±12。E+L 落在区间内且 h=E+L 时，转移修正精确为零。所有偏移从零开始，和零输出投影配合时初始输出等于配对 vanilla。词表参数按普通逐层 VE 的 AdamW 设置学习，ρ 使用 routing AdamW。8×512 新增 67,108,864 个查表参数与 8,192 个重置率，共 67,117,056 个；推理沿用原 KV cache。正式报告另列参数规模相近的普通 VE ff02097b 作为参考，以区分单纯增加词表容量可能带来的收益。

## 前作与边界

转移与证据更新是经典二状态隐马尔可夫模型的前向滤波。Highway Networks 在特征空间插值；Highway 与 ResNet 的迭代估计解释已有专门研究。Belief State Geometry 分析了标准 Transformer 如何在合成 HMM 序列上表示信念。Precision Tracked Transformer 将注意力赋予精度权重，残差使用 Kalman 增益；第七组相关的 Depth Memory 则根据跨层回归检索上游写入。这里直接用词元专属的二态转移矩阵改变各残差坐标的 log odds，随后应用分支证据。按 Bernoulli log odds、Markov transition across depth、lexical equilibrium、Bayesian residual 与 highway update 交叉检索，未找到相同规则用于现代自回归 LM 预训练的直接实验。[HMM 前向算法](https://doi.org/10.1109/5.18626) · [Highway Networks](https://arxiv.org/abs/1505.00387) · [迭代估计](https://arxiv.org/abs/1612.07771) · [Belief State Geometry](https://arxiv.org/abs/2405.15943) · [Precision Tracked Transformer](https://arxiv.org/abs/2605.18832) · [Depth Memory](https://arxiv.org/abs/2610.18809)

首轮 H200 正反向自动微分实现通过正确性及恢复验证，每步耗时比普通 vanilla 高 22.30%。改为同阶段只计算一次先验 odds，并通过转移概率的解析导数重算梯度。修改后在原 GPU 复核双精度参考、梯度和因果测试，40 步 11–39 区间的吞吐为 457,729 tokens/s，vanilla 为 505,958，单步耗时增加 10.54%。两轮均为诊断。

## 配对与判据

主对照使用普通 vanilla a2793a7e，seed 42 从零训练，FineWeb-Edu packed 2K、8×512、4 头、32,768 tokens/步，共 30,518 步。子层输出投影置零。GPU 预检以双精度显式 2×2 转移和似然更新核对数值及梯度，检验初始恒等、因果性、缓存、2→40 步恢复与同卡单步耗时 ≤1.15 倍。第 7,750 步验证 CE ≤3.6979356122 才跑满 1B；终点 CE ≤3.2626530242 达到保留线，≤3.2089092016 达到 Chord 量级。

## 实验事实

## 实测结果

第 7,750 步（253,952,000 tokens），实验验证 CE 为 3.731405914，同点 vanilla 为 3.727935612。NVIDIA H200 同卡短测中，实验为 455,398 tokens/s，vanilla 为 505,909 tokens/s，单步耗时增加 11.09%。作业按预登记门槛停止并正常回传。已清理该组 checkpoint，结果与配置保留。[配对数据](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/5f3c7bdb)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-lexical-belief-s42-1b](configs/5f3c7bdb.json) | 主动终止 | 253952000 | 3.73141 | 0.00347 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 5f3c7bdb@主动终止@253952000@3.73141@0.00347 -->

**实测结论** 32 个训练后的共同验证点中，有 3 个低于 vanilla。最小 ΔCE 为 -0.00740（第 50 步），停止点 ΔCE 为 +0.00347。

**分析** 实验仅在第 50、3,000 和 6,750 步领先 vanilla，最大改善为 0.007405。最后四个验证点均落后普通 vanilla，门槛点比相同词表容量的普通 VE 高 0.073831。在本次配方下，二态转移没有带来可保留的 CE 改善。

**待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。

<!-- agent:end -->
