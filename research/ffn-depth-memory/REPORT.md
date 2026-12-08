# FFN 扩展维度能否跨层保留有符号的特征？

组名 `ffn-depth-memory`，属于 vanilla 架构研究。Vanilla 每层产生 2,048 维 FFN 预激活，经过 ReLU² 和 down 投影后，后续层只能从 512 维残差流间接恢复这些特征。假设是让同一 token 的后续 FFN 直接接收这部分信息，可能在维持同等矩阵计算量时改善预测。

第一层 m₁ = W₁ RMSNorm(h₁)，其中 h 是经过本层注意力更新后的状态。从第二层开始，mₗ = (mₗ₋₁ + Wₗ RMSNorm(hₗ)) / √2。每层把 downₗ(ReLU(mₗ)²) 加回 hₗ。保留 ReLU 之前的正负值是这一设计的关键：连续两层的弱证据可以加强，也可以抵消。1/√2 在前后两项等方差且不相关时保留方差，实际相关程度由训练决定。每次前向都从第一层重新开始；每个 token 的 m 只跨网络深度传递。额外训练参数、额外矩阵乘法和增量解码时的额外 KV 状态均为零。

## 前作

AltUp 将更宽的 token 表示拆分，在层间对各块做预测和校正。Latent Lattice 的主要状态按层独立，并沿序列时间递推。Knittel 与 Pfister 在已训练的 Transformer 中观察到，部分 FFN 神经元的激活可以由少数较早的神经元和注意力输出解释，为检验直接的层间依赖提供了动机。[AltUp](https://research.google/blog/alternating-updates-for-efficient-transformers/) · [Latent Lattice](https://arxiv.org/abs/2611.21608) · [FFN 层间依赖分析](https://arxiv.org/abs/2607.11990)

2026-12-08 以 cross-layer FFN activations、intermediate/preactivation residual、expanded residual stream、depth recurrence 和 language model pretraining 等组合检索。未找到在现代因果预训练中，直接让已有 FFN 的有符号上投影在深度上以固定系数递推、再由各层原 down 投影读出的同式实验。仓库旧 Play-memory 研究沿序列时间递推，其停训记录保持有效。

## 配方与判据

对照 `a2793a7e`，seed 42 从零，8 层、宽 512、4 头、FineWeb-Edu packed 2K。两臂各 58,720,256 个参数。矩阵 FLOPs 相同，跨层中间状态的读写和逐元素混合开销另由同卡短测计量。预检验证首步函数、跨层梯度、因果前缀、增量解码和恢复，第 11–39 步累计耗时上限为 vanilla 的 1.15 倍。

正式预算为 30,518 步、1,000,013,824 tokens。第 7,750 步两臂均已训练 253,952,000 tokens，实验 CE 须 ≤ 3.6979356122 才继续。终点 CE ≤ 3.2626530242 记为明确正结果，≤ 3.2089092016 达到本会话的 Chord 量级目标。决策使用基线完整精度。[Vanilla 同 token 曲线](../channel-normalized-attention/vanilla-1b.json)

## 实测结果

第 7,750 步（253,952,000 tokens），实验验证 CE 为 3.749550939，vanilla 为 3.727935612。H200 同卡短测中，实验为 502,493 tokens/s，vanilla 为 507,029 tokens/s，单步耗时增加 0.90%。作业按预登记的质量门槛停止并完成回传，已清理实验 checkpoint 并撤回该配置。[配对数据](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/a9919b79)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-preactivation-carry-s42-1b](configs/a9919b79.json) | 主动终止 | 253952000 | 3.74955 | 0.02162 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: a9919b79@主动终止@253952000@3.74955@0.02162 -->

**实测结论** 32 个训练后共同验证点中，仅第 50 步低于 vanilla，改善 0.00156。其余 31 个点的 CE 均更高，到停止点高 0.02162。

**分析** 在 40 步配对短测中，跨层记忆的验证 CE 略低；进入正式训练后，这一优势只延续到首次验证。末五个验证点均比基线高 0.0191 至 0.0217。这组数据支持在当前配置下停止。

**待验证** 本实验在 25.4% 预算结束，完整 1B 结果留空。

<!-- agent:end -->
