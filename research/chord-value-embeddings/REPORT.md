# 加入逐层 Value Embedding 后，哪种残差机制更有效？

在 8 层、宽 512、4 头、2K 全长注意力的 vanilla 主干上，比较普通加法、static 六系数 Chord 和默认 token-dependent 六系数 Chord。三者都在第 2、4、6、8 层使用 native 的独立 value embedding 表和逐头 gate，直接加到 Attention 的 V。每个 gate 读取该 Attention 输入的前 12 个通道。沿用 vanilla 的 residual、FFN、全长注意力和输出初始化约定。两种 Chord 都保留独立速度表、BF16 和切面投影。

每条从零、seed 42，共 30,518 步，1,000,013,824 tokens。零初始化 Attention 输出与 FFN down 投影；梯度与优化器配方、FineWeb-Edu 数据顺序沿用常规 1B。VE 用独立的初始化随机数流，保留既有主干和初速度的 seed 配对。四张 VE 表增加 67,108,864 个参数，gate 共 192 个。VE 表沿用 nanochat 的专用 AdamW 参数组，峰值 LR 为输入词嵌入的一半（约 0.04593），gate 矩阵沿用 Muon。

核心比较为相同 VE 下的 validation CE 完整曲线、终点与最后一亿 tokens 的平均配对差值。两条 Chord 都以新跑的 vanilla+VE 为基线。再与已有无 VE 的 vanilla（a2793a7e）、static（b05451da）、token-dependent（7337b20d）对照，比较加入 VE 前后 Chord 相对其对应基线的收益。记录参数、显存和吞吐。

<!-- sync:begin -->
<!-- sync:end -->

<!-- agent:begin -->
待完整配对结果后复核。
<!-- agent:end -->
