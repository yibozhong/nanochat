# Optimizer-aware Lookahead Data Optimization

在相邻两个训练 batch 上，以当前参数计算下一批的干净梯度。用当前批的输入扰动最小化下一批梯度与真实 MuonAdamW 参数位移的内积。每个序列的扰动 Frobenius 范数为其输入 embedding 范数的 10%。真实更新沿用原 BF16 训练路径。

短测从原 Lookahead 的第 5,000 步固定 checkpoint 出发，32 对互不重叠的相邻 batch 共用相同的权重、优化器状态和学习率。对照为普通 NTP 和原梯度内积 Lookahead。开训判据为相对两组对照，真实更新投影和下一批 clean CE 的配对差均有多数改善，且四项均差的 95% 配对 bootstrap 区间上界均小于零。独立 clean dev CE 单列。

BF16 中心差分对 optimizer-aware 方向不稳定。首对半径减半后的扰动余弦为 0.013。改用 FP32 直接混合 HVP 后，下一批 clean CE 相对两个对照分别低 0.01104、0.00455，真实位移投影分别低 0.01228、0.00411，四项均为 32/32 改善。独立 dev CE 相对普通 NTP 低 0.00287，相对原 Lookahead 高 0.00007。正式实验与 vanilla 基线 a2793a7e 按相同 token 数比较 clean dev CE，并记录同卡吞吐。两者均从零、seed 42、30,518 步，每步 32,768 tokens。

[单步实验脚本](paired_step.py)
