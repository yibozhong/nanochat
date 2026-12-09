# FFN 算出的更新应该在哪个词元位置生效？

普通 Transformer 在每个词元位置独立执行 FFN，把它的输出完整写回当前位置。如果某个前缀能预见自己的特征将在一个或几个词片之后才需要，提前指定交付位置是否有助于下一词预测？举例来说，限定词产生的一条线索可能在随后的名词位置才最有用。若 FFN 写入主要服务于当下，移走它的一部分也可能损害预测。

## 单独改变写入的接收位置

每层先照常计算注意力及残差，令 z 为 FFN 读到的 RMS 归一化状态，u 为原 FFN 的下投影输出。把 512 个输出通道均分为 8 组。每组在源位置 s 用其对应的 64 个 z 通道计算 p = sigmoid(w·z + b)。该组立即写回 u−pu，把 pu 发到位置 s+d。前四组 d=1，后四组 d=4。接收位置将到达的写入加到本地的即时写入上。发送之后，两份的和等于原先的更新；行尾之外的部分丢弃。整个过程仅向前传递，packed 行不互通。普通注意力保持全长。

w 起始为零，b 初始为 −ln(3)，因此每组初始延迟四分之一的写入。每层有 8×65 个路由参数，8 层共新增 4,160 个，沿用 routing AdamW。纯 vanilla 有 58,720,256 个参数，候选为 58,724,416。沿用原输入 embedding 和词表头，关闭 VE 与 smear。零初始化 FFN/Attention 输出投影使两套模型的初始 logits 相同。解码每层每个样本只保存 1×256 和 4×256 个待送达的数值。

## 配对与判据

主对照是独立从零训练的普通 vanilla a2793a7e。另在预检第 40 步、正式第 7,750 步及完整终点的同一套权重上，比较三种完整 dev 读数。第一种让源位置决定 p。第二种用每组学到的偏置 sigmoid(b) 决定固定比例。第三种把所有写入立即送回原处。第二种同时可能改变平均延迟量，因此这项干预测量整个内容输入项的作用。正式架构效益由独立训练配对判定。

同卡先核验源位置显式逐项投递的前向与反向、延迟部分在补上行尾时的守恒、未来扰动的前缀一致性、缓存分块/复制/清空、种子配对、有限梯度，以及独立预检从 2→40 步恢复。预检结束后正式从零、seed 42。FineWeb-Edu packed 2K、8×512、每步 32,768 tokens，共 30,518 步。候选同卡稳态步时最多增加 15%。第 7,750 步须比 vanilla 同点至少低 0.06 CE。完整 1B 改善至少 0.03 可保留，验证 CE ≤3.2089092 且核验测试 CE 及同卡成本达到本次 goal。[协议](../../AGENTS.md#默认-goal)

## 已有工作

Wu 等的动态卷积已在语言建模中根据当前接收位置选择卷积核，对历史状态加权。Primer 在因果预训练中对注意力的 Q、K、V 投影做深度卷积。RWKV 的 time-mix / channel-mix 也使用前一时刻的特征。空间可变滤波已有由源端决定分散位置及幅度的做法。本实验具体检验源位置能否提前分配一次 FFN 残差写入，使当前与未来两处的份额相加仍为原写入。检索了 causal LM pretraining、source-conditioned scatter convolution、FFN activation delay、token shift 及 future-position routing 的交叉文献，在核对的工作中未见该配对。[Dynamic Convolution](https://arxiv.org/abs/1901.10430) · [Primer](https://arxiv.org/abs/2109.08668) · [RWKV](https://arxiv.org/abs/2305.13048) · [Scattering and Gathering for Spatially Varying Blurs](https://arxiv.org/abs/2303.05687)

已有因果模型也会跨位置传送特征。LFM2 使用门控短卷积混合词元；Context-Ready Transformer 把上一位置块输出与当前输入组合，用于修正当前词的初始表示。关于预先计算特征的工作还直接区分了两种解释：源位置可以专门为未来计算，也可能只是向未来提供了当前就有用的线索。本实验从每一层已有的 FFN 输出中扣下一个由源位置决定的份额，按固定时距送达。完整同权重的三种读出检验这种分配和单纯跨位置传递各自的作用。[LFM2](https://arxiv.org/abs/2511.23404) · [Context-Ready Transformer](https://arxiv.org/abs/2606.27538) · [Do Language Models Plan Ahead for Future Tokens?](https://arxiv.org/abs/2404.00859)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-ffn-delayed-write-s42-1b](configs/330ea590.json) | 主动终止 | 253952000 | 3.71811 | -0.00982 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 330ea590@主动终止@253952000@3.71811@-0.00982 -->

**实测结论**　从零训练的 32 个非零同点均优于普通 vanilla。最大优势出现在第 500 步（CE 降低 0.154871），最近一亿 tokens 的 13 个同点平均降低 0.011540。第 7,750 步候选为 3.718115，普通 vanilla 为 3.727936，改善 0.009821，按 0.06 门槛早停。H100 的同卡步时增加 0.69%，峰值 allocated 显存增加 264 MiB。[早停简表](../quarter-stops.csv)

**同权重干预**　在同一 eager 前向入口，按源词元分配、固定比例、全部立即写回的 dev CE 分别为 3.718348、4.029949、5.170120。去掉源词元对比例的调制，CE 上升 0.311601；把原本定时送达的内容全部写回当下，CE 上升 1.451772。模型使用了跨位置路径，并且对如何分配写入很敏感。独立训练的普通 vanilla 在早停点仅落后 0.009821。保留配置、曲线及 Git 实现 39dee7e，专属 checkpoint 按早停约定清理。

<!-- agent:end -->
