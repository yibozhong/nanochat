# 有限寿命写入需要存续几个子层？

[成功记录](../../INSIGHTS.md) · 专题研究 · [原报告](../../learned-expiry-duration/REPORT.md) · [曲线](../../learned-expiry-duration/curves.csv) · [结果快照](../../RESULTS.csv)

普通 vanilla、seed 42，8×512、packed 2K、约 1B tokens，无 VE、smear、frame 或额外词表。直接对照为剩余寿命读取 1c26e3e8（固定四次，1B 验证 CE 3.228449），普通 vanilla 为 a2793a7e（3.292653）。两项配对保持同一套一次、临时与永久写入份额，两个剩余寿命读取增益及词表头的永久读出。唯一的研究变量是临时份额的寿命。

Expire-Span 学习跨序列位置的记忆时长。DepthSSD 学习跨网络深度的信息传播。本次核查没有找到直接匹配这组「固定／每个写入层学习／由写入内容预测连续的有限深度寿命，保留永久份额」的现代预训练比较。[Expire-Span](https://proceedings.mlr.press/v139/sukhbaatar21a.html) · [DepthSSD](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) · 固定四次对照

| run | 状态 | 对照 | 验证 tokens | 验证 CE | 对照减本组 | 配置 |
|---|---|---|---:|---:|---:|---|
| d1757ccd | 已完成 | a2793a7e | 1000013824 | 3.230650 | +0.062003 | vanilla-expiry-layer-duration-s42-1b-gate05 |
| b56b1e82 | 已完成 | a2793a7e | 1000013824 | 3.228990 | +0.063663 | vanilla-expiry-token-duration-s42-1b-gate05 |

**实测结论**　各完成 1,000,013,824 tokens 后，按 token 预测寿命 `b56b1e82` 的验证 / 测试 CE 为 3.228990 / 3.216456，层共享 `d1757ccd` 为 3.230650 / 3.215129。相对普通 vanilla，验证 CE 分别降低 0.063663 和 0.062003，达到默认 Chord 改善的 68.4% 和 66.6%。同卡预检步时比分别为 1.105（H200）和 1.125（H100）。

**分析**　两版在第 7,750 步分别改善 0.058080 和 0.056145，最后 14 个验证点平均改善 0.06384 和 0.06241。按 token 版在验证集领先层共享 0.001660，测试集则落后 0.001327。固定四次读取的验证 / 测试 CE 为 3.228449 / 3.215465。按 token 版冻结权重后的寿命置换代价从第 7,750 步的 0.009484 上升到终点的 0.015416。模型学会了利用内容与寿命的对应关系，单 seed 上两种学习寿命的验证 CE 仍略高于固定对照。
