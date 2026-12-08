# 注意力能否从源词读取它沿网络深度的变化方向？

组名 `depth-slope-values`，归入注意力 value 与残差连接架构。已完成的深度回归在 1B tokens 时验证 CE 为 3.254570，比 vanilla 低 0.038083。该模型在每个词内估计残差写入沿深度坐标的一阶趋势；其他词要等这一趋势先改变残差表示，再通过下游注意力读取。本组检验显式把这一趋势加入注意力 value 能否进一步改善下一词预测。[深度回归对照](../depth-regression/REPORT.md)

## 单一改动

令 S 为历次写入的和，M 为坐标与写入乘积的和，μ 和 σ² 为这些坐标的均值及方差。保留原模型的两项词元先验、各子层的流式统计、读取和写入。读出的表达式为 S + δ·β，其中 β=(M−μS)/(σ²+0.25)。β 是当前读出对偏移 δ 的导数，包含一个词元专属的初始斜率以及当前上下文中此前各层的写入。

第 2、4、6、8 个注意力块在源位置使用 V = Wv·norm(read) + g·tanh(β)，g 是逐通道增益。Q、K、mask、注意力权重公式和目标函数沿用父模型。g 的初值为 0.5，使用与读取控制量相同的 AdamW 配置。复用父模型词元斜率表，额外增加 2,048 个参数，相对 vanilla 共增 16,796,296 个。增益归零时逐元素回到父模型；实际正式训练使用相同 seed 从零训练，包括父模型全部参数。

## 前作

父模型沿用的跨层回归有直接前作 Linear Depth Memory。论文把分组回归记忆对查询的预测加回残差。本组额外取沿标量深度坐标的拟合导数，在源词的注意力 V 中显式提供该方向，供其他位置读取。评价这一新增路径要看它相对父模型的增量。[Depth Memory，§3.2](https://arxiv.org/html/2610.18809v1)

Role-Decoupled AttnRes 允许 Q/K 与 V 对不同层历史使用不同的学习权重，Depth-Attention 研究了跨层 KV 的混合。Value Residual 学习复用浅层 attention value，Bag-of-Values 让词元提供额外的静态 value。本组使用从源词历次残差写入显式拟合的导数，并在空间注意力之前注入它。检索这些邻近工作后，未找到在现代因果 LM 预训练中直接测试该拟合导数作为 value 的实验。[Role-Decoupled AttnRes](https://arxiv.org/abs/2608.01075) · [Depth-Attention](https://arxiv.org/abs/2606.05014) · [Value Residual](https://aclanthology.org/2025.acl-long.1375/) · [Bag-of-Values](https://arxiv.org/abs/2606.02780)

## 配对与判据

主对照是 vanilla `a2793a7e`。单独报告对父模型 `51e54c84` 的同 token CE 增量，以区分新 value 路径的贡献。固定 seed 42、相同 packed FineWeb-Edu 2K、8×512、4 头，32,768 tokens/步、30,518 步，输出投影置零。同 GPU 核验导数与梯度、父模型等价条件、因果、KV cache、2→40 步恢复和相对 vanilla 的步耗时上限 1.15 倍。第 7,750 步验证 CE 须 ≤3.6979356122；达到则跑满 1B、评估 test。完整验证 CE ≤3.2626530242 达到保留线，≤3.2089092016 达到预设 Chord 量级。按相同 token 对齐并报告父模型与主对照的整条曲线。

## 实验事实

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-depth-slope-values-s42-1b](configs/5227dfb4.json) | 准备中 | — | — | — | a2793a7e |

[完整验证曲线数据](curves.csv)

<!-- sync:end -->
