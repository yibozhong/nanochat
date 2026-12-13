# NVIDIA Block Attention Residuals

[成功记录](../../INSIGHTS.md) · 早期架构研究与选题 · [原始笔记](../../connections/attnres/README.md) · [1B 对照](../../residual-mechanisms/REPORT.md)

用学习到的查询按需组合先前各块写入。历史 10B 实现来自 NVIDIA，当前配方的 1B 对照为 d38f2bd0。第 7,750 步较普通 vanilla 改善 0.05870，训练结束改善 0.08814。
