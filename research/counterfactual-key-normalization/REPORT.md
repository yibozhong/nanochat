# 一个 key 总能得到高分时，当前匹配还值得同样的注意力吗？

普通因果 attention 在每个接收位置比较它和所有可见 key 的点积。有些 key 可能与许多问题都有高匹配度。本实验在每个 key 形成时，用它出现之前已经发出的四个 query 给它打一次分。若这组问题同样容易匹配它，后续接收位置需要提供更强的匹配证据，才能给这个来源同样的权重。

## 配对设计

每层每头沿用 RoPE、QK RMSNorm 和 1.2 缩放。每头原宽 128，取前 127 维做内容内积，除以 √128。对来源位置 j，取同一行 j−1、j−2、j−4、j−8 处已经形成的 query，另加一个全零 query。越过行首的历史也取零。令 bⱼ 为五个匹配分数先取 exp、再求均值的对数。接收位置 i 给来源 j 的最终分数是当前内容匹配分减 bⱼ，随后按普通因果 softmax 加权完整 128 维 value。历史 query 只看到自己当时的前缀。读取先前 query 的反向梯度和当前点积都参与下一词训练。

实现把剩余的一个点积维度设为 q=1、k=−√128·bⱼ，使原有 FA2 在一次调用里计算同一分数。QK 投影保留全部参数，最后一维仍影响原 128 维的 QK RMSNorm。原词表、FFN、零初始化和稠密输出保持配对。KV 保留原形状；单步解码每层另保留最近八个 query 的 127 个内容坐标。缓存分叉复制相应历史。边界与普通全长 packed causal attention 对齐。

唯一从零主对照为全宽普通 vanilla a2793a7e。第 40、7,750 和完整终点在同一权重及相同 64 行 dev 上，比较扣除 b、将 b 置零、加上 b 三种读法。三者都保留相同的 127 个内容坐标。置零检验扣除项对已训练模型的作用，反号检验偏向常见匹配方向的后果。正式改善只计算独立训练相对普通 vanilla 的差。8×512、四头、全长 FA2、零新增参数、seed 42、1,000,013,824 tokens。关闭 VE 和 smear。预检核对与显式逐来源五项归一化的注意力分数及输出梯度，检查因果、缓存分块与分叉、从零初始化、2→40 步恢复和同卡 ≤15% 步时开销。7,750 步改善 ≥0.06 才继续。终点 dev CE ≤3.2089092 并核对 test CE 与同卡成本，达到 goal。[协议](../../AGENTS.md#默认-goal)

## 已有工作

双语词向量检索中的 inverted softmax 和跨模态检索的 Querybank Normalisation 已用参考查询衡量候选项的一般匹配能力。机器翻译的 coverage 根据源词已经接收的实际注意力修改后续分配。这里使用的四个 query 在 key 出现时都还没有看过这个来源，由它们对新 key 的反事实打分构造该来源的固定偏置。仓库此前的 channel-normalized-attention 从来源特征生成逐 value 通道的门。本次用 key 与历史 query 的实测兼容度调整整头的来源分数。检索 inverted softmax、key popularity、past query bank、coverage、causal decoder pretraining，在已核对的现代因果 LM 预训练工作中未发现这个配对。[Inverted Softmax](https://arxiv.org/abs/1702.03859) · [Querybank Normalisation](https://openaccess.thecvf.com/content/CVPR2022/papers/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.pdf) · [Coverage](https://arxiv.org/abs/1601.04811) · [逐通道归一化](../channel-normalized-attention/REPORT.md)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-counterfactual-key-s42-1b](configs/214434cf.json) | 主动终止 | 253952000 | 3.74554 | 0.01760 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 214434cf@主动终止@253952000@3.74554@0.01760 -->

**实测结论**　H200 上从零训练到第 7,750 步、253,952,000 tokens，扣除历史 query 的通用匹配分后，验证 CE 为 3.745535。普通 vanilla 同点为 3.727936。32 个训练后配对点上候选均落后，最后一亿 tokens 平均高 0.014887。第 7,750 步的差为 +0.017600，触发预登记早停。[早停简表](../quarter-stops.csv)

**机制对照**　固定早停权重和相同 64 个 dev 行，在 eager 模式使用原扣分项、归零、反号奖励，CE 分别为 3.745664、4.699903、8.458044。模型训练后依赖扣分项。独立从零主对照同时保留了普通 128 维内容点积，整个 127 维内容加偏置的方案在本协议上落后。此配对没有独立训练一个 127 维无扣分模型，无法将从零差距分配给维数与校准项。

**计算成本**　2→40 步恢复通过。同一 H200 上候选和普通 vanilla 的稳态吞吐分别为 490,312 和 506,465 tokens/s，步时增加 3.29%。峰值 allocated 显存分别为 6,056,143,360 和 5,770,930,688 字节。已保留 33 个验证点、配置和原训练记录。

<!-- agent:end -->
