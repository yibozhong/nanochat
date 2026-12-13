# 残差写入能否在用完后自动失效？

[成功记录](../../INSIGHTS.md) · 专题研究 · [原报告](../../writer-expiry/REPORT.md) · [曲线](../../writer-expiry/curves.csv) · [结果快照](../../RESULTS.csv)

组名 `writer-expiry`，归入残差连接架构。普通加法让一次 Attention 或 FFN 写入在随后所有深度以相同权重可见。本组检验写入者能否提前区分临时工作信息与可直接用于预测的信息。沿用普通 vanilla + VE，改变单一机制，即源子层决定一次更新各部分的寿命。普通 VE 对照

每个子层先按普通网络计算更新 u。每头分两组，按组对 u 做带 0.25 方差下限的 RMS 缩放，用两组带偏置的投影得到 sigmoid 输出 a 和 b。将 u 分成三个方向相同的部分。a·u 可供下一个子层读取；(1−a)b·u 可供接下来四个子层读取；(1−a)(1−b)·u 则永久可见。三份之和为 u，发出后的第一次读取能看到完整更新。后续每个位置单独减去此时到期的份额。使用四个定长向量缓存未来应减的量，不需要遍历任意早的隐藏状态。词表头仅读取原始输入与永久写入之和。临时份额对后续子层的间接影响会保留下来。

Expire-Span 已在语言建模中学习从何时起移除源词元的序列记忆，证明写入者决定寿命的想法有直接前史。这里过期的是同一位置的残差更新，时间单位为注意力或 FFN 子层，空间注意力保留完整上下文。Janiak 等观察到已有语言模型会学出擦除早期写入的组件，本组把部分擦除时间明确交给原写入者。[Expire-Span](https://proceedings.mlr.press/v139/sukhbaatar21a.html) · [残差擦除分析](https://arxiv.org/abs/2310.07325)

[DepthSSD](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) · [AttnRes](https://arxiv.org/abs/2603.15031) · [MUDDFormer](https://proceedings.mlr.press/v267/xiao25d.html) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/1f957f89) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/1b27a757)

| run | 状态 | 对照 | 验证 tokens | 验证 CE | 对照减本组 | 配置 |
|---|---|---|---:|---:|---:|---|
| 1b27a757 | 已完成 | ff02097b | 1000013824 | 3.180989 | +0.049553 | vanilla-ve-writer-expiry-s42-1b |
| 1f957f89 | 已完成 | a2793a7e | 1000013824 | 3.236663 | +0.055990 | vanilla-writer-expiry-no-ve-s42-1b |

**实测结论** 纯写入寿命在 1B、seed 42 下的验证 / 测试 CE 为 3.236663 / 3.224336，相对普通 vanilla 分别改善 0.055990 / 0.055046。在带 VE 的对照中，加入寿命机制分别改善 0.049553 / 0.049198。

**分析** 以普通 vanilla 上的结果衡量方法自身的收益，约为默认 Chord 验证改善的 60.17%。将带 VE 时的寿命收益减去无 VE 时的寿命收益，验证为 -0.006438、测试为 -0.005848。两个协议各以自身的匹配基线入榜。
