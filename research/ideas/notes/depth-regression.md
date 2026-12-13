# 将不同深度的残差写入当作观测，按当前 token 需要的位置读出

[成功记录](../../INSIGHTS.md) · 专题研究 · [原报告](../../depth-regression/REPORT.md) · [曲线](../../depth-regression/curves.csv) · [结果快照](../../RESULTS.csv)

组名 `depth-regression`，归入 residual 连接架构实验。普通加法把每次写入按单位权重累加。这里每次写入同时带一个标量坐标，接收层可以读出沿该坐标变化的一阶趋势。检验的问题是，两个与宽度相同的向量统计量能否保留对下一词有帮助的跨深度差异。

特征按每头两组拆分。对每个 token 的每组，保留向量和 S=Σu、坐标加权和 M=Σk·u、标量和 K=Σk 及 Q=Σk²。每个注意力、FFN 和最终读出有独立的投影，根据 S 预测一个偏移 δ，使用 tanh 限幅；记 μ=K/n。送给当前分支的值是 S + δ·(M−μS)/(Q/n−μ²+0.25)。它等于将 u 对 k 做带截距的一元岭回归，在 μ+δ 处预测，再乘样本数 n。截距不正则化。各次写入的权重总和为 n，单项可以为负。不同层的写入具有固定的深度坐标，另从该次输出预测一个幅度至多 0.25 的修正。

2026-12-10 已从主分支撤下该训练配方。本次完整 1B 记录为 `51e54c84`，复现使用[当次训练版本](https://github.com/yibozhong/nanochat/tree/ac9b7166340120f1cab998f621d74ae7d6cfeaa8)。

[Depth Memory，§3.2 与表 2](https://arxiv.org/html/2610.18809v1) · [AttnRes](https://arxiv.org/abs/2603.15031) · [LR-AttnRes](https://arxiv.org/abs/2607.09694) · [Deep Delta Learning](https://arxiv.org/abs/2601.00417) · [Local Linear Attention](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f9af970430ac401594ce01022fccb049-Abstract-Conference.html) · [Cubit](https://arxiv.org/abs/2605.06501) · [正式 W&B run](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/51e54c84)

| run | 状态 | 对照 | 验证 tokens | 验证 CE | 对照减本组 | 配置 |
|---|---|---|---:|---:|---:|---|
| 51e54c84 | 已完成 | a2793a7e | 1000013824 | 3.254570 | +0.038083 | vanilla-depth-regression-s42-1b |

**实测结论** 初始化后 124 个同 token 验证点全部优于 vanilla，最后一亿 tokens 中 14 个配对点平均改善 0.03830。终点 dev CE 改善 0.03808，test CE 改善 0.04121。对照默认 Chord 的 dev 改善 0.09305，本实验达到其 40.93%。按已有 LDM 路线的特化保留此方法与权重。

**分析** 中后期曲线持续低于基线，单一末点的波动不足以解释保留判定。读写规则与可学习的初始词元斜率在这一配置中同时启用，结果衡量二者的合计贡献。
