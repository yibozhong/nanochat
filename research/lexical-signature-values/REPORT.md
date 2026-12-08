# 让注意力 value 记住一个短语中词元出现的先后

组名 `lexical-signature-values`，归入词元组合与注意力 value。已有的 vanilla + VE 让每个注意力源从一个词元查表。它在 1B tokens 的验证 CE 为 3.230541，比普通 vanilla 低 0.062112。本组检验一个额外问题：在表的大小、优化器和 attention 完全相同的条件下，把最近三个词元合成一个有序 value，能否继续降低验证 CE？[普通 VE 对照](../chord-value-embeddings/REPORT.md)

## 唯一的架构改动

在第 2、4、6、8 层沿用原有的四张独立 VE 表及其门控。将一行的每八个通道写成 (p, q, c)，其中 p 和 q 各有两个通道，c 有四个通道。定义组合 a∘b 的三个分量为 p_a+p_b、q_a+q_b 和 c_a+c_b+(p_a⊗q_b−p_b⊗q_a)/2，⊗ 表示外积。这个组合满足结合律；交换两个词元时，有向面积项反号。最近三个可见词元的表向量依次乘 0.25、0.5、1，再从左到右组合。序列左边界缺少的项取零。有序组合不增加训练参数，任意可见三元组都能由三个单词的表向量构造。只有一个词元时，value 与普通 VE 完全一致。

每个组合先用 FP32 计算，再转回常规 BF16 value，通过原来的门控加入 V，沿用 FA2、Q/K、位置编码和 causal mask。解码只需额外缓存最近两个词元 ID。相对普通 VE 新增参数为零；相对无 VE 的 vanilla 增加 67,109,056 参数（含原有 192 个门控参数）。如果收益成立，当前配置测到的是整个短语组合的作用，包含相邻词的线性和与面积项。只归因给面积项还需要去掉该项的消融。

## 已有研究

矩阵空间词向量和 CMOW 用有序矩阵乘积构造短语；非交换性在语言表示中有直接前作。较近期的 All You Need Is Non-Commutative Words 使用酉算子的有序乘积做文本分类。Iterated Integrals as Lexical Fingerprints 使用现成 Word2Vec 轨迹的路径签名评估句子之间的词汇相似性。Transformers with Signatures 研究路径空间中的上下文学习。我们保留普通解码器，通过逐层可训练词表向量的二阶有序组合改变 attention value，验证相同参数量下的现代因果预训练效果。检索上述交叉文献、n-gram value embedding 与 log-signature language modeling 时，未找到这一做法的直接预训练对照。[矩阵空间模型](https://doi.org/10.1017/S1351324921000206) · [非交换词算子](https://arxiv.org/abs/2608.29314) · [词汇路径签名](https://arxiv.org/abs/2610.41855) · [路径空间 Transformer](https://arxiv.org/abs/2611.31439) · [词元 value](https://arxiv.org/abs/2606.02780)

## 基线、预算和判据

正式同协议基线是普通 VE `ff02097b`。W&B 配对、排行榜以及逐点 ΔCE 均用这条基线。另保留普通 vanilla `a2793a7e` 作为会话的总目标基线，核对两条历史曲线与协议，数据、优化器的公共参数组、backbone、种子和训练日程全部匹配。CE 收益将同时给出相对两条基线的数值。[固定的 VE 基线曲线](vanilla-ve-1b.json) · [普通 vanilla 曲线](../channel-normalized-attention/vanilla-1b.json)

seed 42、从零、packed FineWeb-Edu 2K、8×512、4 头，32,768 tokens/步，共 30,518 步。输出投影置零。预检核对显式 5×5 上三角矩阵乘积与梯度、单词退化、同参数对照、因果性和增量解码，验证 2→40 步恢复及对普通 vanilla 的同卡步耗时 ≤1.15 倍。第 7,750 步验证 CE ≤3.6979356122 继续；同点的普通 VE 为 3.6575753093。完整验证 CE ≤3.2626530242 达到会话保留线，≤3.2089092016 达到 Chord 量级；后者同时要求比普通 VE 再低 0.021632。对短语组合本身的判断依据它相对普通 VE 的增量。

## 实验事实

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-lexical-signature-s42-1b](configs/683a4773.json) | 准备中 | — | — | — | ff02097b |

[完整验证曲线数据](curves.csv)

<!-- sync:end -->
