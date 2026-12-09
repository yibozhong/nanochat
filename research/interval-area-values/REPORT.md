# 注意力能否同时传递来源词与当前词之间的词序？

在普通注意力中，固定某层的权重和来源词的 value 后，它对当前读者的贡献就已确定。语言中的转折、否定和指代常取决于中间发生了什么。这里检验能否让同一个来源，对不同读者传递不同的区间内容，同时沿用原来的 Q、K、softmax、RoPE 和词表。

## 机制与预测

每个头把原有 value 均分成 a、b、c、d 四组。对应通道的 (a,b) 是每个词的二维坐标。从来源 j 沿词序走到读者 i，再直线回到 j，得到一个有向多边形。第三组 value 在读出时额外带上其有向面积。面积对整体平移不变，反向遍历会翻转符号，相邻两点及共线路径均给出零。例如沿正方形走一圈和反向走一圈，端点及中间点集合完全相同，面积为 +1 和 −1。

每个位置存相邻坐标叉积的一半的前缀和 S。区间面积由 S_i − S_j + (a_i b_j − b_i a_j)/2 得到。发送端把 c_j 换成 c_j − g S_j，读出端给 c 加上 g[S_i + (a_i mean(b) − b_i mean(a))/2]。mean 使用原注意力权重。这样每层仍只调用一次 FlashAttention，也无需构造 token 两两之间的面积矩阵。面积按 packed 行累加，和普通 vanilla 的可见范围一致。前缀用 FP32，FlashAttention 使用 BF16；生成缓存每层额外保存上一点的两个坐标和累积面积。

g=tanh(w)/32，其中 w 从零开始，用原 routing AdamW 学习。除以 32 使长度 2,048 上近似随机正负的边不至于产生过大的初始修正。8×512 共新增 1,024 个系数，仅使用 vanilla 原有 embedding。

## 相关工作

相对位置 attention 允许在 value 上加入由距离确定的向量。CoPE 和 PaTH 允许中间内容影响位置或注意力分数。本实验把由中间词的有序路径决定的面积加入读出的 value，固定权重也能区分方向。[相对位置](https://arxiv.org/abs/1803.02155) · [CoPE](https://arxiv.org/abs/2405.18719) · [PaTH](https://arxiv.org/abs/2505.16381)

有向面积是已有的二阶路径特征。SigMA 将路径签名与 attention 用于随机微分方程参数估计，Transformers with Signatures 研究路径回归与金融预测的上下文学习。2026-12-09 检索 path signatures、signed area、intervening tokens、relative values 等与因果预训练的组合，所查论文中尚未找到在现代语言模型预训练里对上述逐来源、逐读者的 value 机制做直接配对的研究。仓库中 source-covariance 测同一来源内通道的共变，depth-area 测同一个词的残差写入跨层顺序。[SigMA](https://arxiv.org/abs/2512.15088) · [Transformers with Signatures](https://arxiv.org/abs/2611.31439) · [来源协方差](../source-covariance/REPORT.md) · [深度面积](../depth-area/REPORT.md)

## 配对检验

独立用三角剖分显式算每对位置的区间面积，对比一次 attention 分解的输出及对 value、权重分数、增益的梯度。检查零增益、因果、解码缓存及分支复制、2→40 步恢复与同卡时间。固定同一批训练后权重，在相同 dev 上比较完整面积、只留闭合边的端点项、翻转整个面积符号、普通 value。若词序项发挥作用，去掉内部边或反号应提高 CE。

普通 vanilla a2793a7e 为主对照，从零 seed 42、FineWeb-Edu packed 2K、8×512、每步 32,768 tokens，30,518 步。40 步同卡单步耗时上限 +15%。第 7,750 步验证 CE 须 ≤3.6679356122 才继续，完整 1B 改善 0.03 可保留。终点验证 CE ≤3.2089092016 时再核验 test、协议、开销和排行榜。[协议](../../AGENTS.md#默认-goal)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-interval-area-values-s42-1b](configs/1581ddd0.json) | 主动终止 | 253952000 | 3.72933 | 0.00140 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 1581ddd0@主动终止@253952000@3.72933@0.00140 -->

**实测结论**　第 7,750 步（253,952,000 tokens）验证 CE 3.729333，比普通 vanilla 的 3.727936 高 0.001398，未达到改善 0.06 的继续门槛。32 个非零配对点中 16 个较好，末 1 亿 tokens 的 13 点平均 CE 高 0.000899。同 H200 的单步耗时增加 7.44%。

固定该步权重，完整区间面积、只用端点、关闭面积和面积反号的 dev CE 为 3.729299、3.749627、3.749731、3.858611。保留内部词序信号比只留闭合边低 0.020328，但整个方法在独立从零的配对中没有改善普通 vanilla。该 run 按门槛正常早停。

<!-- agent:end -->
