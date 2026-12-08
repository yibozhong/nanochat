# 能否用前缀中的预测得失，决定下次是否相信原文复现？

组名 `suffix-expert-evidence`，属于结合数据与架构的输出分布实验。Vanilla 的 softmax 需要从参数和隐藏状态中学出同一段文本中临时出现的命名与惯用搭配。本组让模型在每个位置显式比较两条预测路径，利用此前同一后缀的真实表现，在线调整其可信度。没有外部索引或训练集统计，初始输出分布就含有可解释的局部先验。

## 预测规则

在当前位置 t 的可见前缀中，查找最近一次出现的最长匹配后缀，长度 k ∈ {1, 2, 3}。设该后缀上次之后的词为 c。基础分布 p 是原有模型的全词表 softmax，复现分布 q = 0.15p + 0.85δ(c)。没有匹配时直接用 p。每个 packed 2K 窗口独立；即使相邻位置重叠，参考位置的后继也已经出现在当前前缀里。

针对选中的 k，从该后缀此前最多三次出现时的预测逐次计算证据。已揭晓的实际后继是 y，则该次贡献为 log(q(y)/p(y))。当时尚无可供复制的先例则贡献为零。当前先验 log-odds 由后缀长度的可学习偏置加当前隐藏状态的线性投影给出。把历史贡献的和加到先验上，再取 sigmoid 得到权重 w，最终分布为 (1−w)p + wq。换言之，曾经正确复现了神经模型低概率词的后缀会获得更高信任；复现猜错则降低信任。三种长度初始先验 w 分别为 0.025、0.20、0.60，隐藏状态项从零开始。

新增 515 个路由参数，使用 routing AdamW。历史神经概率作为已经发生的证据停止梯度，当前全词表 NTP 对主干和路由照常求导。训练读取当前基础模型对前缀中已知后继的概率；输入 ID 和标签分开，改变训练标签不会改变此前的观测。稀疏混合损失复用原 CCE 的词表归一化常数；推理用相同的归一化分布，缓存保存前缀 ID、已揭晓的 log 概率及上一位置的基础分布。

## 前作与边界

Allauzen 与 Riley 已在语音识别 n-gram LM 中用 Bayesian interpolation 做状态相关的模型插值。Induction-Gram 在当前上下文检索后继，Adaptive Semiparametric Language Models 学习按上下文选择神经模型与检索记忆，Copy-Paste Language Models 已在现代因果 LM 从零预训练中显式学习复制。本文研究的是用同一后缀在当前窗口内已揭晓的逐次似然比，校正当前神经模型与复现路径的相对权重。2026-12-08 检索 suffix predictors、neural cache、prequential/Bayesian expert interpolation、copy correctness 与 modern LM pretraining 的交叉文献，未找到这一更新规则在现代因果预训练里的直接对照。[Bayesian LM Interpolation](https://research.google.com/pubs/archive/37567.pdf) · [Induction-Gram](https://arxiv.org/abs/2411.00066) · [Adaptive Semiparametric Language Models](https://doi.org/10.1162/tacl_a_00371) · [Copy-Paste Language Models](https://arxiv.org/abs/2610.19247)

## 实验判据

基线 `a2793a7e`，同一 vanilla 主干与初始化、seed 42、FineWeb-Edu packed 2K、30,518 × 32,768 tokens。两臂完整词表概率都归一化，验证和测试使用实际下一词的平均负 log 概率。预检用按位置枚举的独立参考检验后缀及证据，用完整词表计算检验生产损失和梯度，覆盖因果、任意标签、KV 缓存、模型/优化器恢复。H100/H200 同卡 40 步对照的第 11–39 步，实验单步耗时至多比 vanilla 多 15%。第 7,750 步 clean dev CE 需 ≤ 3.6979356122 才继续；1B 时 ≤ 3.2626530242 为明确改善，≤ 3.2089092016 达到约定的 Chord 量级。门槛按基线原始精度计算。[基线协议及曲线](../channel-normalized-attention/vanilla-1b.json)

## 实测结果

第 7,750 步（253,952,000 tokens），实验验证 CE 为 3.722740650，同点 vanilla 为 3.727935612。NVIDIA H100 80GB HBM3 同卡短测中，实验为 460,975 tokens/s，vanilla 为 488,265 tokens/s，单步耗时增加 5.92%。作业按预登记门槛停止并正常回传。已清理该组 checkpoint，结果与配置保留。[配对数据](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/534e9270)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-local-suffix-evidence-s42-1b](configs/534e9270.json) | 主动终止 | 253952000 | 3.72274 | -0.00519 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 534e9270@主动终止@253952000@3.72274@-0.00519 -->

**实测结论** 32 个训练后的共同验证点中，有 32 个低于 vanilla。最小 ΔCE 为 -0.44927（第 50 步），停止点 ΔCE 为 -0.00519。

**分析** 从零初始化时，给已出现过的后继分配额外概率可立即降低 CE。第 500 步还领先 0.23057，到第 1,000 步只剩 0.01413，到判定点剩 0.00519。在本配方中，这项局部统计先验对早期预测帮助很大，随着主干学习，其净收益迅速收窄。

**待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。

<!-- agent:end -->
