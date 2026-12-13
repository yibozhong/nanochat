# Legacy · Chord 1B 历史配方与消融

[成功记录](../../INSIGHTS.md) · 专题研究 · [原报告](../../legacy-chord-1b/REPORT.md) · [曲线](../../legacy-chord-1b/curves.csv) · [结果快照](../../RESULTS.csv)

旧四标量完整版的最终 validation CE 为 3.19776（查表）和 3.20808（零初速）。它们使用 target-based 位置更新，两个速度写入系数均为 1−β。当前 token-dependent 的六系数版本使用 update-based 写入，初速度研究另行配对。

有前瞻的子层均使用可学习标量 μ（初值 0）；有后续读取的速度使用可学习 β（初值 0.5）。球面写入的步长初值为 0.05。完整从静止版本和原 vanilla 基线 a2793a7e 配对；两条消融直接对比本次完整从静止版本。结合四组同 token 的 CE 可判断两个分量各自的收益，以及组合是否存在交互。

[Next 标量版公式](https://github.com/lululu39/NextTransformer/blob/chordres-zero/nexttransformer/methods/chordres_zero/README.md)

| run | 状态 | 对照 | 验证 tokens | 验证 CE | 对照减本组 | 配置 |
|---|---|---|---:|---:|---:|---|
| 2e37a95d | 已完成 | a2793a7e | 1000013824 | 3.196963 | +0.095690 | chord-next-bf16-zero-s42-1b |
| 57ba73d6 | 已完成 | a2793a7e | 1000013824 | 3.197763 | +0.094890 | chord-scalar-bf16-zero-s42-1b |
| 9c3d50ec | 已完成 | a2793a7e | 1000013824 | 3.208076 |  | chord-scalar-from-rest-v0zero-s42-1b |
| 961d9458 | 已完成 | aa44a2d7 | 1000013824 | 3.267725 | -0.060501 | chord-token-dependent-lookahead-only-s42-1b |
| 33c7f10a | 已完成 | aa44a2d7 | 1000013824 | 3.261842 | -0.054617 | chord-token-dependent-sphere-only-s42-1b |
| aa44a2d7 | 已完成 | 2e37a95d | 1000013824 | 3.207224 | -0.010261 | chord-token-dependent-v0-zero-s42-1b |
| e1579b8b | 已完成 | aa44a2d7 | 1000013824 | 3.209975 | -0.002750 | chord-v0-zero-fixed-mu0-s42-1b |

**实测结论** 在 1B、seed 42 的零初速配对中，完整切向 Chord 的 CE 为 3.207224。固定 μ=0 高 0.002750，仅前瞻高 0.060501，仅球面高 0.054617。更早的四标量查表版最终 CE 为 3.197763。
