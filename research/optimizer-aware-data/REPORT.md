# Optimizer-aware Lookahead 实验记录

2026-12-04 按用户要求停止。正式 run `6190959a` 从零开始，seed 42，每步 32,768 tokens，输入扰动为 10%。最后记录到第 539 步，共 17,661,952 tokens。第 500 步保存的最佳 clean dev CE 为 4.84435。该路线的实现和 checkpoint 均已清理。

在固定第 5,000 步权重和优化器状态的 32 对 batch 上，optimizer-aware 的下一批 clean CE 比普通 NTP 平均低 0.01106，比原 Lookahead 低 0.00455，两项均为 32/32 改善。从零连续训练 40 步时，clean dev CE 为 6.69096，vanilla 为 6.66917。同一张 H100 上，两者吞吐分别为 40,638 和 484,410 tokens/s。

## 正式训练记录

<!-- sync:begin -->
<!-- sync:end -->
