# 一笔写入应当怎样改变尚未执行的各层？

普通残差用同一笔输出修改所有后层的输入。本实验让一个 block 对一组未来读者提出共同的目标，只修正达到这个目标所需的部分。两个 token 即使有相同的当前表示和分支输出，只要后续计算关心的方向不同，这次写入就可以不同。直接配对为普通 vanilla a2793a7e。只保留 vanilla 原有的词表与输入 embedding，不用 VE 或 smear。

## 每个位置维护四个向量

每个 token 为后续各 block 与词表头计算三维地址 a_s=tanh(W_s h₀)，h₀ 为归一化原输入，各行地址仅在当前 token 的深度计算期间使用。三个分量的零时刻校正向量 Z₁、Z₂、Z₃ 与一个共同向量 m=h₀ 组成状态。读者 s 的预计输入为 H_s=m+a_s·Z。因此全部尚未执行的读数至多张成四维空间。首个 block 读 h₀。每个 block 保留原 Attention、FFN 和层内加法，合计产生写入 f。

根据当前读数的 RMS 归一化表示，写者生成三维请求 q=(0.9/3)tanh(w_q H) 和标量 γ=tanh(w_γ H+b)。尚未执行的读者 s 的权重 p_s=1+a_s·q，范围为 [0.1,1.9]。先把 f 加到共同状态，令 d 为写者的目标 H+(1+γ)f 与更新后所有未来预测的 p 加权均值之差。对每个未来读数的额外改动为

    ΔH_s = p_s (Σp / Σp²) d

新的加权均值严格等于提出的目标。全部可行改动中，这一解最小化 Σ||ΔH_s||²；任何保持加权均值的扰动都与最小解正交。由于 p_s 对地址是仿射函数，实现只需对 m、Z₁、Z₂、Z₃ 各加 d 的一个倍数。写入当时用全部剩余读者的地址确定系数，未来层的激活和未来词均不可见。γ 从零开始，其余三个校正向量初值为零，完整读数初始与 vanilla 一致。8×512 的地址投影和写者控制共增加 28,704 个非词表参数，使用 routing AdamW；Attention、FFN 与两张原始词表沿用 vanilla 优化器。

## 可证伪的配对

同一份候选权重与同一组 dev 目标比较四种更新。projected 用完整解。uniform 给每个未来读者相同的 d，也满足相同的加权均值目标，通常需要更大的总改动。local 只保留 γf，检验纠正多个未来预测之间已有的分歧是否有用。plain 使用 vanilla 加法。训练路径融合了四个向量的更新与下一读数，保留独立的逐算子对照。工程测试须复核显式展开的每个未来读数、最小改动和梯度、因果前缀与缓存、2→40 步恢复。主配对取同卡 15% 步时上限；第 7,750 步、253,952,000 tokens 至少改善 0.06；完整 1B 终点 dev CE ≤3.208909201622009 后核验 test、成本和榜单。权重干预只测已学模型的依赖程度。

冻结的 1B AttnRes 在 131,072 个 dev 目标上，只保留四笔历史写入时 CE 为 3.396366；改以四个代表性未来读数的自适应子空间逐次压缩，CE 为 3.209846，完整重建 3.204555，保留其对 vanilla 优势的 94.0%。固定四个时间方向为 3.335196。这里从零学习未来地址、请求与目标，无需访问成熟教师、访问原始历史或在线做 SVD。冻结结果支持检验未来读数的容量，独立收益由正式 vanilla 配对衡量。[四槽删除](/home/yzhong239/nanochat-experiments/attnres-future-read-eviction/RESULT.md) · [低秩读数](/home/yzhong239/nanochat-experiments/attnres-prospective-read-rank/RESULT.md)

从独立的 32 个训练行拟合读数子空间后，在固定的 64 个 dev 行上，仅用原输入词向量的 CE 为 3.212373，保留全维模型相对 vanilla 优势的 91.1%。错配输入为 3.232408。加入当前 block 的写入只再改善 0.001605，配对 95% 区间 [0.001028, 0.002170]，低于预登记的 0.005。正式候选沿用仅由输入 embedding 计算地址的设计。[冻结筛查](/home/yzhong239/nanochat-experiments/attnres-prospective-address-predictability/RESULT.md)

最小改动的插值约束与 Broyden 秩一更新有共同的线性代数。Deep Delta Learning 已在现代因果 LM 中验证按当前隐藏特征做定向覆盖，AttnRes 则按接收查询加权历史输出。本实验的约束和改动代价都定义在尚未执行的 block 与终端的预测读数上。2026-12-09 检索 future-reader residual updates、minimum-change depth forecasts、cross-layer delta rules 和多流深度连接，所查研究中未找到直接测试这组未来读数约束的预训练配对。[最小改动秩一更新](https://sites.math.washington.edu/~burke/crs/408/notes/Math408_W2020/math408text.pdf) · [Deep Delta Learning](https://arxiv.org/abs/2601.00417) · [AttnRes](https://arxiv.org/abs/2603.15031)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-future-read-interference-s42-1b](configs/09f163ec.json) | 主动终止 | 253952000 | 3.72555 | -0.00239 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 09f163ec@主动终止@253952000@3.72555@-0.00239 -->

**实测结论**　NVIDIA H200 从零训练至第 7,750 步、253,952,000 tokens 的验证 CE 为 3.725548，比普通 vanilla 3.727936 低 0.002388。32 个非零配对点中有 12 个领先；最后一亿 tokens 的 CE 平均比同点 vanilla 低 0.000259。步时相对同卡 vanilla 为 +8.68%，新增 28,704 个非词表参数。25% 改善不足 0.06，已早停。

**固定权重读写**　最小总改动的更新为 3.725645，满足相同目标的均匀改动为 4.724388，只处理当前新写入为 4.454749，普通加法为 4.343590。最小改动的 CE 比均匀改动低 0.998743。这组权重明显依赖自己的写法。冻结 AttnRes 时，原输入词向量足以预测保留 91.1% 优势的读取方向；从零学习这些读者和写者时，最近一亿 tokens 的配对改善约为 0.00026。

<!-- agent:end -->
