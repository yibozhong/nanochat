# 零输出初始化下，哪些 residual 机制改善 1B 预训练？

[成功记录](../../INSIGHTS.md) · 专题研究 · [原报告](../../residual-mechanisms/REPORT.md) · [曲线](../../residual-mechanisms/curves.csv) · [结果快照](../../RESULTS.csv)

在 vanilla 主干上，分别测试历史状态读取、跨流混合和球面前瞻更新能否降低相同 tokens 下的 validation CE。四种方法共用同一个 vanilla baseline。另跑一个原生 nanochat baseline，记录带 SSSL、VE 等原生设计时的水平。

| run | 状态 | 对照 | 验证 tokens | 验证 CE | 对照减本组 | 配置 |
|---|---|---|---:|---:|---:|---|
| 7e37ab98 | 已完成 | self | 1000013824 | 3.164451 | -0.000000 | native-baseline-zero-s42-1b |
| d38f2bd0 | 已完成 | a2793a7e | 1000013824 | 3.204509 | +0.088144 | vanilla-attnres-zero-s42-1b |
| a2793a7e | 已完成 | self | 1000013824 | 3.292653 | -0.000000 | vanilla-baseline-zero-s42-1b |
| b4e0525d | 已完成 | a2793a7e | 1000013824 | 3.237936 | +0.054717 | vanilla-mhc-zero-s42-1b |

**实测结论** 5 个配置均以 seed 42 完成 1,000,013,824 tokens。在零输出初始化的 vanilla 主干上，基线最终验证 CE 为 3.29265，Chord Next、AttnRes 和 mHC 分别降至 3.19696、3.20451 和 3.23794，对应 ΔCE 为 −0.09569、−0.08814 和 −0.05472。Native 基线的 CE 为 3.16445，但其主干和注意力协议不同，本组缺少可单独衡量 residual 贡献的 native 配对对照。

**分析** 在 vanilla 组的共同验证点上，mHC 在 819.2 万至 4,096 万 tokens 之间领先，Chord 从 4,915.2 万 tokens 起一直领先，AttnRes 从约 1.31 亿 tokens 起持续优于 mHC，最终与 Chord 仅差 0.00755 CE。同款 H100 上，相对 vanilla 基线，Chord、AttnRes、mHC 的训练吞吐分别下降 20.0%、16.1%、27.8%，峰值显存也从 5.37 GiB 分别升至 6.39、7.42、8.66 GiB。推测 AttnRes 较高的吞吐可能缩小它在相同训练时长下与 Chord 的 CE 差距，现有实验只验证了单一种子的等 token 结果。
