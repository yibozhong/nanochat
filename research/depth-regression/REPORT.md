# 将不同深度的残差写入当作观测，按当前 token 需要的位置读出

2026-12-10 已从主分支撤下该训练配方。本次完整 1B 记录为 `51e54c84`，复现使用[当次训练版本](https://github.com/yibozhong/nanochat/tree/ac9b7166340120f1cab998f621d74ae7d6cfeaa8)。

组名 `depth-regression`，归入 residual 连接架构实验。普通加法把每次写入按单位权重累加。这里每次写入同时带一个标量坐标，接收层可以读出沿该坐标变化的一阶趋势。检验的问题是，两个与宽度相同的向量统计量能否保留对下一词有帮助的跨深度差异。

## 架构

特征按每头两组拆分。对每个 token 的每组，保留向量和 S=Σu、坐标加权和 M=Σk·u、标量和 K=Σk 及 Q=Σk²。每个注意力、FFN 和最终读出有独立的投影，根据 S 预测一个偏移 δ，使用 tanh 限幅；记 μ=K/n。送给当前分支的值是 S + δ·(M−μS)/(Q/n−μ²+0.25)。它等于将 u 对 k 做带截距的一元岭回归，在 μ+δ 处预测，再乘样本数 n。截距不正则化。各次写入的权重总和为 n，单项可以为负。不同层的写入具有固定的深度坐标，另从该次输出预测一个幅度至多 0.25 的修正。输入序列各位置独立维护这些统计量，跨 token 交互继续由原 FA2 负责。

初始词元提供两个虚拟观测，坐标为 −1 和 +1，值分别为 (E−L)/2 和 (E+L)/2。E 是 vanilla 的归一化输入，L 是独立查表的词元斜率先验，按输入嵌入的 AdamW 组训练。读出偏移从零开始，因此所有子层和最终输出在初始化时都沿原始加法路径。8 层 × 512 下共增加 16,794,248 个参数，其中斜率表占 16,777,216。总和和一阶矩均保留 BF16，组统计、方差和读写运算使用 FP32。

## 前作与比较

《Depth Memory》中的 Linear Depth Memory 是这个研究问题的直接前作。它在 400M Llama 类模型的 50B tokens 和 1.5B Qwen 类模型的 100B tokens 预训练中，根据每个词元的跨层键值对做带岭惩罚的递归最小二乘，读取结果加到普通残差上。它使用分组的多维键、动态权重、遗忘因子和逆协方差。本组属于该路线的 NanoChat 特化：使用有固定深度锚点的一维坐标、闭式中心矩、未受惩罚的截距，以及独立词元斜率表给出的两个初始观测。此前的文献对照漏掉了这项工作。0.038083 是整套特化相对 vanilla 的收益；现有数据没有将其与原论文 LDM 在同预算直接比较。[Depth Memory，§3.2 与表 2](https://arxiv.org/html/2610.18809v1)

AttnRes 与 LR-AttnRes 通过注意力权重读取层历史；Deep Delta Learning 使用选择性写入。Local Linear Attention 和 Cubit 则沿序列位置做回归。[AttnRes](https://arxiv.org/abs/2603.15031) · [LR-AttnRes](https://arxiv.org/abs/2607.09694) · [Deep Delta Learning](https://arxiv.org/abs/2601.00417) · [Local Linear Attention](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f9af970430ac401594ce01022fccb049-Abstract-Conference.html) · [Cubit](https://arxiv.org/abs/2605.06501)

## 预注册判据

基线 vanilla a2793a7e，seed 42，FineWeb-Edu packed 2K，32,768 tokens/步、30,518 步。GPU 预检用显式 2×2 正规方程比对流式解和梯度，并检验初始恒等、因果、KV cache、2→40 步恢复和同卡吞吐。相对耗时上限 1.15 倍。第 7,750 步 dev CE ≤3.6979356122 才继续。完整 1B 达到 CE ≤3.2626530242 视为明确改善，≤3.2089092016 达到预先约定的 Chord 量级。

## 1B 结果

| 指标 | vanilla | 深度回归 | 实验减 vanilla |
|---|---:|---:|---:|
| 2.54 亿 tokens 验证 CE | 3.727936 | 3.684173 | −0.043763 |
| 1B 终点验证 CE | 3.292653 | 3.254570 | −0.038083 |
| 1B 终点测试 CE | 3.279382 | 3.238169 | −0.041213 |

两臂验证使用同一批 131,072 tokens，测试使用同一批 2,097,152 tokens。第 30,518 步同时为该 run 最佳验证步。H100 同卡短测 vanilla 为 485,710 tokens/s，深度回归为 433,989 tokens/s（单步 +11.92%）；峰值分配显存分别为 5.77 和 6.83 GB。最初的实现单步慢 18.95%。融合末端读出、把等价的 AdamW 小参数合并存储后，通过相同的算力门槛并正式开训。已核验并保留 staging 中的 latest 和 best。[配对数据](comparison.json) · [正式 W&B run](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/51e54c84)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-depth-regression-s42-1b](configs/51e54c84.json) | 已完成 | 1000013824 | 3.25457 | -0.03808 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 51e54c84@已完成@1000013824@3.25457@-0.03808 -->

**实测结论** 初始化后 124 个同 token 验证点全部优于 vanilla，最后一亿 tokens 中 14 个配对点平均改善 0.03830。终点 dev CE 改善 0.03808，test CE 改善 0.04121。对照默认 Chord 的 dev 改善 0.09305，本实验达到其 40.93%。按已有 LDM 路线的特化保留此方法与权重。

**分析** 中后期曲线持续低于基线，单一末点的波动不足以解释保留判定。读写规则与可学习的初始词元斜率在这一配置中同时启用，结果衡量二者的合计贡献。

**待验证** 可用相同预算分别固定词元斜率或深度坐标，检验收益来源。当前对照使用 seed 42。

<!-- agent:end -->
