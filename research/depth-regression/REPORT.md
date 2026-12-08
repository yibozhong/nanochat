# 将不同深度的残差写入当作观测，按当前 token 需要的位置读出

组名 `depth-regression`，归入 residual 连接架构实验。普通加法把每次写入按单位权重累加。这里每次写入同时带一个标量坐标，接收层可以读出沿该坐标变化的一阶趋势。检验的问题是，两个与宽度相同的向量统计量能否保留对下一词有帮助的跨深度差异。

## 架构

特征按每头两组拆分。对每个 token 的每组，保留向量和 S=Σu、坐标加权和 M=Σk·u、标量和 K=Σk 及 Q=Σk²。每个注意力、FFN 和最终读出有独立的投影，根据 S 预测一个偏移 δ，使用 tanh 限幅；记 μ=K/n。送给当前分支的值是 S + δ·(M−μS)/(Q/n−μ²+0.25)。它等于将 u 对 k 做带截距的一元岭回归，在 μ+δ 处预测，再乘样本数 n。截距不正则化。各次写入的权重总和为 n，单项可以为负。不同层的写入具有固定的深度坐标，另从该次输出预测一个幅度至多 0.25 的修正。输入序列各位置独立维护这些统计量，跨 token 交互继续由原 FA2 负责。

初始词元提供两个虚拟观测，坐标为 −1 和 +1，值分别为 (E−L)/2 和 (E+L)/2。E 是 vanilla 的归一化输入，L 是独立查表的词元斜率先验，按输入嵌入的 AdamW 组训练。读出偏移从零开始，因此所有子层和最终输出在初始化时都沿原始加法路径。8 层 × 512 下共增加 16,794,248 个参数，其中斜率表占 16,777,216。总和和一阶矩均保留 BF16，组统计、方差和读写运算使用 FP32。

## 前作与比较

AttnRes 在已保存的层输出上做 softmax；Low-Rank Attention Residuals 缩小了跨层路由键的维度。Deep Delta Learning 按深度有选择地擦除和写入状态。Local Linear Attention 和 Cubit 已研究如何用回归混合序列位置。本组把每个 token 自身历次残差更新当作回归样本，维护精确的一阶岭回归统计量，并从词元特有的截距和斜率出发。检索跨层回归、signed depth mixing、depth moments、低秩深度注意力和 delta residual 等关键词，未找到这种读写规则在现代因果 LM 预训练的直接对照。[AttnRes](https://arxiv.org/abs/2603.15031) · [LR-AttnRes](https://arxiv.org/abs/2607.09694) · [Deep Delta Learning](https://arxiv.org/abs/2601.00417) · [Local Linear Attention](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f9af970430ac401594ce01022fccb049-Abstract-Conference.html) · [Cubit](https://arxiv.org/abs/2605.06501)

## 预注册判据

基线 vanilla a2793a7e，seed 42，FineWeb-Edu packed 2K，32,768 tokens/步、30,518 步。GPU 预检用显式 2×2 正规方程比对流式解和梯度，并检验初始恒等、因果、KV cache、2→40 步恢复和同卡吞吐。相对耗时上限 1.15 倍。第 7,750 步 dev CE ≤3.6979356122 才继续。完整 1B 达到 CE ≤3.2626530242 视为明确改善，≤3.2089092016 达到预先约定的 Chord 量级。

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-depth-regression-s42-1b](configs/51e54c84.json) | 准备中 | — | — | — | a2793a7e |

[完整验证曲线数据](curves.csv)

<!-- sync:end -->
