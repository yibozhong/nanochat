# 词元观测能否同时校正跨深度回归的截距与斜率？

组名 `lexical-depth-observation`，归入残差连接与词元记忆。已有深度斜率模型在 1B 的验证 CE 为 3.250969，它将上下文分支写入拟合为深度坐标的一条直线。本组检验在读取时给这条线增加一个来自词元身份的观测，是否有助于区分相同上下文消息对不同词的含义。主对照是普通 vanilla，另与原深度斜率模型及具有相同词元表容量的普通 value embedding 比较。[深度斜率父模型](../depth-slope-values/REPORT.md) · [普通 VE](../chord-value-embeddings/REPORT.md)

## 模型

沿用父模型的写入向量 u、坐标 k 和两个初始虚拟观测。每次 Attention 或 FFN 读取时，令 n 为当前观测数，S=Σu，μ=mean(k)，p=var(k)+0.25。父模型在中心化坐标 z=k−μ 上拟合 a+zb，目标为 n·u，每个原观测的权重为 1/n，另以 0.25·‖b‖² 惩罚斜率。其解为 a=S、b=(Σku−μS)/p。当前词的查表向量 L 每两个 block 更新一次。本组增加一个单位权重的观测，即要求直线在 z=1 时接近 S+L。模型在原来相同的位置 δ 读取 a′+δb′。

令 e=(L−b)/(1+2p)。这个二元最小二乘问题的精确解为 a′=S+p·e，b′=b+e。实现直接解同一组正规方程，使用 b′=(2·(Σku−μS)+L)/(1+2p)，并用 S+L/2+(δ−1/2)·b′ 读取，每个通道只做一次除法。新观测只影响本次读取，不写回原统计量。同一阶段的 Attention 和 FFN 共享 L。父模型的四处 value 路径使用更新后的 b′，最终语言模型头沿用父模型的原始读出。第一阶段复用父模型的词元斜率表，后续三阶段各有独立词表，按普通 VE 的 AdamW 组训练。8×512 的四份词元向量共 67,108,864 个参数，与普通 VE 相同。整个模型比父模型多 50,331,648 个参数，比普通 VE 多 18,888 个。主干、注意力、优化器日程及残差输出零初始化均沿用原配方。

## 前作和归因

Linear Depth Memory 已在现代因果 LM 预训练中对跨层写入做岭回归。标量坐标的父模型和显式斜率 value 是本仓库已有方法。下述实验的新增变量是词元提供的单个偏移观测如何同时改变局部截距、斜率及其下游读取。秩一最小二乘更新本身是经典代数。[Depth Memory](https://arxiv.org/html/2610.18809v1) · [Sherman–Morrison](https://doi.org/10.1214/aoms/1177729893)

Gemma 3n 向每一层提供词元专属参数，Bank of Values 在深层注意力内查静态词元 value。普通 VE 可以单独带来 0.062112 的 CE 改善。2026-12-08 检索了 residual-depth regression、lexical pseudo-observations、gradient-enhanced fitting、token-conditioned layer memories 和静态 value 表的交叉文献，尚未找到在现代 LM 预训练中让每阶段的词元观测以这一正规方程修正残差拟合的直接实验。用父模型衡量新机制加三张词表的联合增量，另用普通 VE 检验同等词表容量的竞争力。[Gemma 3n](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/) · [Bank of Values](https://arxiv.org/abs/2606.02780)

## 配对与判据

普通 vanilla 为 `a2793a7e`，父模型为 `5227dfb4`，普通 VE 为 `ff02097b`。固定 seed 42、FineWeb-Edu packed 2K、8 层 × 512、每步 32,768 tokens、共 30,518 步。先在同一张 GPU 上核验显式正规方程及其梯度、因果、KV cache、2→40 步恢复、初始等价以及第 11–39 步配对耗时。实验每步用时最多比 vanilla 高 15%。第 7,750 步验证 CE ≤3.6979356122 才继续。完整预算 CE ≤3.2626530242 为保留线，≤3.2089092016 为默认 Chord 改善的 90%。终点同时对照父模型与普通 VE 的全曲线和 test CE。

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-lexical-observation-s42-1b](configs/e8597468.json) | 准备中 | — | — | — | a2793a7e |

[完整验证曲线数据](curves.csv)

<!-- sync:end -->
