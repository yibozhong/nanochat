# 后层证据能否修正已经写入的残差？

普通残差在第 l 层加上 f_l 后，后续子层可以写入反向修正，但不能直接改变对早先写入的接受程度。本实验把「此前哪些写入应该算数」视为仍可推断的隐变量。一个可区分的例子是第一次写入 1，第二次写入 0，仅第二次出现支持接受的证据。普通加法和只门控当前写入都保持在 1；本方法的读数可上升到 1.45。

对每个词元、每个 64 通道组沿深度追踪一个二元状态。状态初始等概率，跨 attention 或 FFN 子层时以 1/8 概率翻转。在当前均值上按 vanilla 方式求一次子层输出 f，以归一化子层输入的分组线性投影给出介于 1/4 和 4 之间的接受似然比。接受路径写入 2f，跳过路径写入零。每次用最新证据更新所有路径的总写入期望，把该期望交给下一子层。对共同的 f 和证据序列，这是对路径的精确求和。每条路径共享同一次非线性子层求值。

设旧接受概率为 p，转移后先验为 q=1/8+3p/4，新证据给出后验 r。缓存当前均值 m 和两个条件均值之差 d，令 k=3p(1−p)/(4q(1−q))。新均值为 m+2rf+(r−q)kd，新条件差为 kd+2f。证据投影从零开始，中性证据下每次的均值更新等于普通残差。沿用 vanilla 的词表、主干、交叉熵和 KV cache，新增 8,320 个分组控制参数，使用 routing AdamW。组概率用 FP32，跨层向量用 BF16。

**配对检验**　完整模型与普通 vanilla a2793a7e 从相同 seed 42、主干和输出零初始化起步。无 VE、smear 或新增词表。预检第 40 步、正式第 7,750 步及完整终点，使用同一组权重比较四种读法。smoothed 使用完整公式，online 删除历史修正项，independent 将翻转概率置为 1/2，plain 逐层相加。若 smoothed 的同权重 dev CE 未低于 online，缺少回溯修正有益的直接证据。同权重替换衡量已训练模型的依赖程度。主训练判据为同卡单步耗时增加至多 15%，253,952,000 tokens 比 vanilla 至少低 0.06，完整 1B 比 vanilla 至少低 0.03 可保留；goal 终点 dev CE ≤3.208909201622009，并报告独立 test。

**已有工作**　期望半环早已用于加权路径上一阶矩的精确递推。Latent Depth 学习 Transformer 的层选择，DepthSSD 用跨深度状态空间混合，Token-Selective Attention 在语言模型中做词元级选择。本次检索未找到在现代因果预训练中直接使用「针对连续子层的相关接受路径，以新证据重新估计先前加法」的相同实现。本仓库的 lexical-belief-transition 使用按词取出的特征观测，complementary-depth-writes 对历史写入组成的二元集合加权；本次状态表示有顺序的整条接受路径。[Expectation semirings](https://www.cs.jhu.edu/~jason/papers/eisner.fsmnlp01.pdf) · [Latent Depth](https://proceedings.neurips.cc/paper_files/paper/2020/hash/1325cdae3b6f0f91a1b629307bf2d498-Abstract.html) · [DepthSSD](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) · [Token-Selective Attention](https://arxiv.org/abs/2605.05222)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-latent-write-paths-s42-1b](configs/8d40ed53.json) | 主动终止 | 253952000 | 3.69033 | -0.03761 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 8d40ed53@主动终止@253952000@3.69033@-0.03761 -->

**实测结论**　H200 上第 7,750 步、253,952,000 tokens 的 dev CE 为 3.690330，比普通 vanilla 的 3.727936 低 0.037606。32 个非零配对点中有 31 个优于 vanilla，最近一亿 tokens 平均比 vanilla 低 0.037228。同卡单步耗时增加 5.37%，新增 8,320 个控制参数。主配对未达到改善 0.06 的继续门槛。

**分析**　同权重 dev CE 分别为完整历史修正 3.690304，仅对当前写入使用门控 5.735146，相邻层接受状态独立 7.369830，普通相加 8.878510。相对仅门控当前写入，完整历史修正的 CE 低 2.044842。这一比较衡量已训练模型对回溯修正的依赖程度。

<!-- agent:end -->
