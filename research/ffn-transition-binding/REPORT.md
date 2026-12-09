# FFN 检测器应该始终绑定同一个写入方向吗？

一个 FFN 神经元在当前位置检测到特征后，会沿训练所得的固定向量写回。如果前文显示，同一种线索在这段文字中常常接着另一种结果，用已经揭晓的线索和结果重新分配两个输出方向，会不会改善下一词预测？

## 两种绑定的因果更新

将每层原有 2,048 个 FFN 预激活均分为 32 组，每组含四束 A、B、C、D，每束 16 个通道。前两束仍是检测器，后两束的相对偏好提供下一位置的观测。令 x=tanh((sum A−sum B)/√32)，y=tanh((sum C−sum D)/√32)。对当前行位置 t，只用最近四个已经结束的转移，每个转移从 s 到 s+1，且 s+1 ≤ t。设 rₛ=0.5 xₛ yₛ₊₁，两种绑定在此转移的相对似然取 (1+rₛ) 与 (1−rₛ)。从 3:1 的原绑定先验开始，乘以各个已揭晓转移的似然比，得到原绑定后验概率 p。每行开头只乘已有转移，边界沿用 full-attention 的 packed 行。

若 a、b 是前两束经过普通 ReLU² 后的 16 维向量，分别将 p·a+(1−p)·b 及 (1−p)·a+p·b 交给前两束原定的下投影列。两束总激活守恒。C、D 保留普通 ReLU² 和下投影。训练可通过后验反传到已经观察过的转移。推理时每层缓存最近四个位置的两项组签名，分支解码复制相应历史。词表、参数量、全长 FA2、损失和优化器沿用普通 vanilla。若早停，归档相同权重下的配对及原始记录。

## 前作和配对

FFN 作为键值记忆的研究给出了固定检测器与写入方向的解释。Fast Weight Layers 曾按此前文本的预测梯度动态更新权重，Depth Memory 在同一位置跨深度读写键值对。仓库的 lexical-transition-operators 按词元身份积累先例并拟合后继表示。本实验在同一层的连续位置读取两束检测器与下一位置两束观测的软比较，仅在两种预设排列之间更新后验。检索 context-dependent FFN neuron permutation、next-token activation transitions、fast weight language models、dynamic FFN binding，在所查现代因果预训练资料中未找到这个配对。[FFN 键值记忆](https://aclanthology.org/2021.emnlp-main.446/) · [Fast Weight Layers](https://aclanthology.org/2022.emnlp-main.661/) · [Depth Memory](https://arxiv.org/abs/2610.18809) · [按词拟合转移](../lexical-transition-operators/REPORT.md)

唯一从零主对照为普通 vanilla a2793a7e。8×512、四头、seed 42、packed2K、1,000,013,824 tokens，关闭 VE 和 smear。GPU 核对显式两假设似然、梯度、因果、分块与缓存分叉、2→40 步恢复和同卡步时。步时增幅不超过 15% 才正式训练。同训练权重在 40、7,750 和完整终点分别读取真实历史、固定 3:1 先验和取倒数的逐转移似然比。7,750 步同 token 改善至少 0.06 才继续。完整 dev CE ≤3.2089092 并完成同协议 test 与成本核验才达到 goal。[1B 协议](../../AGENTS.md#默认-goal)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-ffn-transition-binding-s42-1b](configs/c374aaba.json) | 主动终止 | 253952000 | 3.71945 | -0.00849 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: c374aaba@主动终止@253952000@3.71945@-0.00849 -->

**实测结论** H200 上第 7,750 步达 253,952,000 tokens。动态绑定的验证 CE 为 3.719447，同点普通 vanilla 为 3.727936，改善 0.008489，低于继续所需的 0.06，作业已正常早停。训练后的 32 个同点中有 28 个领先，最后一亿 token 的 13 个点平均领先 0.011165。

同权重完整 dev 对照中，使用真实转移、固定 3:1 先验、反转似然的 CE 分别为 3.719522、3.861683、4.127716。模型利用了所训练的绑定规则。两项 GPU 专项及断点恢复通过，同一张 H200 上实验与 vanilla 吞吐为 481,401 和 506,689 tokens/s，步时增加 5.25%。训练保持原有 58,720,256 个参数。[早停简表](../quarter-stops.csv) · [训练记录](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/c374aaba)

<!-- agent:end -->
