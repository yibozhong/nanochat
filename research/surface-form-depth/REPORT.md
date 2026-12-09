# 一个 token 的拼写形式和词形族应当由同一层决定吗？

例如，词表里的 ` The`、` the` 和 `the` 在大小写和前导空格上有区别。普通 vanilla 的末层必须同时判断这一组形式的总概率，以及各形式应分得多少。本组检验一种深度分工。第八层决定整组的概率，第四层决定组内形式的条件概率。两层复用同一个原始输出矩阵和 softcap；语言模型对原始 BPE 序列给出逐 token 的完整概率。

## 如何分组和计算概率

对普通词表项的原始字节最多剥去一个前导 ASCII 空格，余下字节全部是英文字母时按 ASCII 小写分组。其余 token 和特殊符号独占一组。实际 tokenizer 共 32,768 项，形成 24,771 组，其中 4,898 组有多个成员，涉及 12,895 个 ID，最大一组 7 个成员。在 1B 训练段中将行号区间等分为 16 段，取每段中间一条 packed 行，32,768 个目标中有 68.11% 属于多成员组。这是训练样本的覆盖率，分组只依赖原 tokenizer 的字节串。[生成脚本](build_classes.py)

设 y 所在组为 C，t 和 m 分别为第八层和第四层的原始词表头经过 softcap 之后的分数。记 p₈ 为普通末层 softmax。预测概率为 P(y) = Σ_{i∈C} p₈(i) × exp(m_y) / Σ_{i∈C} exp(m_i)。每个组保留末层给它的全部概率，所有组共同覆盖整个词表。单成员组与 vanilla 完全相同。两个深度给出相同分数时，所有概率都还原为普通词表头。

训练时只须在真实组内补算两组分数，损失精确等于 logsumexp(t) − logsumexp(t_C) + logsumexp(m_C) − m_y。第八层因此能收到“选对整个组”的梯度，即使不同样本观察到了大小写或空格不同的组员。第四层仍能通过深层主干接受预测组别的梯度，同时直接负责在真实组内区分形式。生成时在原词表上计算同一分布，原输入 ID 和分词边界均保留。共有 58,720,256 个可训练参数，额外的整数表只记录固定组员编号。

## 可以检验的预测

如果上下文对大小写或词首边界的要求在中层已经清楚，末层可以把计算留给词形族的选择。反过来，专名、缩写和词片边界也可能需要深层信息。实验同时记录真实组的负对数概率和组内条件 CE，两者相加应等于原始 token CE。数学对照检查概率归一、各组质量守恒、两个深度相同时与 vanilla 一致，以及分数和共享输出矩阵的梯度。

分层语言模型按词类逐步预测词项；factored NMT 已把大小写和目标词分开预测。LLM 的深度分析也观察到，词类和任务会影响预测在第几层确定。这次检验的是普通因果预训练中同一输出矩阵跨深度的概率分工，末层的每个词形族边缘概率严格守恒。此前仓库的 BPE 家族实验只对词表参数梯度做共享。已结束的 mHC 随机词表分区为各残差流分配不同输出项，所有项使用一次全局 softmax。检索了 factored casing、class softmax、hierarchical readouts across decoder layers 与 lexical depth 等组合，已核对的现代预训练工作中未见同一配对。[Morin 与 Bengio](https://proceedings.mlr.press/r5/morin05a.html) · [Factored NMT 与大小写](https://xingniu.org/pub/faithful_arxiv21.pdf) · [LLM 的预测深度](https://arxiv.org/abs/2510.18871) · [BPE 家族梯度实验](../merge-family-credit/REPORT.md)

## 配对与判据

普通 vanilla a2793a7e 为主对照，Chord 7337b20d 为收益参照。8×512、4 头、2K、seed 42、FineWeb-Edu packed、1,000,013,824 tokens。VE 和 smear 关闭。GPU 验证须覆盖完整词表的稠密参考、目标组的精确损失和反传、因果 KV cache、2→40 步恢复及同卡单步耗时增加 ≤15%。25% 的 253,952,000 tokens 同点需要改善至少 0.06 CE，完整 1B 至少改善 0.03 可保留，终点 dev CE ≤3.2089092016 达到 goal，另核验测试 CE。[基线曲线](../channel-normalized-attention/vanilla-1b.json)

<!-- sync:begin -->

<!-- sync:end -->
