# 有同样残差总和的两条历史，应当给下一层同样的选择吗？

普通残差把每笔写入的系数固定为 1。假如一个特征先被增强又被等量削弱，后层只看到两者抵消后的状态。本实验让后层能在此前每笔写入的系数上作少量调整，所有调整共用一个平方和预算。曾经沿某一方向做过大幅修改的 token，就可以在该方向上选择较远的读点。两笔相反写入和两笔零写入即使总和相同，也会留下不同的可读范围。

## 一次读取

对每个 token、每对相邻通道，令 f₁…fₙ 为原输入 embedding 与此后各 Attention、FFN 的输出，m 为它们的和。接收方读取 m+Σδᵢ fᵢ，要求 Σδᵢ² ≤ n−1。这些读点构成以 m 为中心的椭球，可以退化到低维。查询 q 给来源 i 的分数为 cᵢ=q·fᵢ。引入分数恒为 1 的空来源，联合优化所有调整量与空来源占用量，得到

    δᵢ = √(n−1) cᵢ / √(1+Σⱼcⱼ²)

没有明确偏好时，部分预算留在空来源，读数平滑返回 m。一个新写入可改变其他写入分到的调整量。半径随 n 的选择有一个尺度参照。给定任一含 n 项的注意力分布 p，全 1 系数到射线 αp 的最近点在 α=1/Σpᵢ²，其距离平方为 n−1/Σpᵢ² ≤ n−1。纯粹的总预算足以容纳这个方向。当前实现中真正受限的是查询能否给不同来源分配所需的分数。

每对通道保留 C=Σfᵢfᵢᵀ 的三个 FP32 元素与普通残差和。接收方将 m 按整层通道归一化，再用本对通道的两个坐标经 2×2 仿射映射生成查询 q。修正量为 √(n−1) Cq / √(1+qᵀCq)。每新增一个来源只需累加三个二阶矩元素。跨层保存的普通残差和沿用原模型精度。查询权重和偏置均从零开始，模型初始读取普通加法。16 处共新增 24,576 个 routing AdamW 参数，沿用 vanilla 词表和输入 embedding。

冻结 AttnRes 的先行诊断显示，在 32 通道组内只允许两个或四个固定投影，尽管直接给出教师路由，完整 dev CE 仍分别为 7.389022、5.582997，全维重建为 3.204470。因此正式设计采用双通道组的完整二阶矩。若 F 的列是这一对通道历次的写入，任意可行系数调整投影到 F 的行空间后产生同一位移，且系数平方和只会减小。完整矩保留该组可达的方向，跨组协调程度及从当前和学习查询的效果由训练检验。[冻结诊断](/home/yzhong239/nanochat-experiments/attnres-ellipsoid-coefficient-projection/RESULT.md)

## 可证伪的比较

预检第 40 步，以及正式第 7,750 步、完整终点，固定同一份权重与全部 dev 目标，比较联合预算、各来源分别使用同一预算、各自使用预算后把总修正长度匹配回联合预算、只允许重调原输入 embedding、普通加法。若真实读点无法优于长度匹配的独立读点，则共享预算给方向带来收益的解释缺少支持；只读词向量用于区分词身份缩放和读取分支历史。正式配对是从零训练的普通 vanilla a2793a7e。8×512、seed 42、FineWeb-Edu packed 2K、无 VE/smear。单步耗时增量上限 15%，253,952,000 tokens 达到 0.06 的同点 CE 改善才继续。完整 1B dev 至少改善 0.03 可保留，CE ≤3.208909201622009 时核验 test、成本和榜单。[协议](../../AGENTS.md#默认-goal)

椭球约束的支持函数是经典优化结果。AttnRes 沿深度对过去的表示取 softmax，DepthSSD 学习跨深度状态空间混合。此处调整的是偏离普通加法的系数，分母为跨来源的平方和，完整的组内二阶矩乘以查询构成分子。本仓库 observation-residual 在读到约束后解最小二乘问题，source-covariance 的二阶矩来自不同序列位置。本实验在同一 token 的历史写入系数上优化一个共同预算；2026-12-09 检索 ellipsoidal residual read、L2-normalized depth routing、linear attention across depth、covariance support residual stream，所查现代因果语言模型预训练工作中未找到这一配方的直接对照。[椭球不确定集](https://www.sciencedirect.com/science/article/pii/S0167637799000164) · [AttnRes](https://arxiv.org/abs/2603.15031) · [DepthSSD](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) · [跨位置矩](../source-covariance/REPORT.md)

## H100 工程验证

最初的张量算子实现完成了 2→40 步恢复与有限梯度检查。候选为 191,448 tokens/s，普通 vanilla 为 484,919 tokens/s，同卡步时为 2.533 倍，停在正式训练前。同一 GPU 上将双通道的加法、二阶矩更新、RMS 查询及其导数合入 Triton kernel，保留 FP32 二阶矩和原有 BF16 残差。新实现增加逐输入梯度与普通算子对照。首次融合预检 430,645 对 483,926 tokens/s，步时增加 12.37%，峰值显存从候选原先的 11,812,845,568 字节降至 8,681,797,632 字节。修复后的正式作业仍需使用自己的同卡预检值。[最初预检与融合复测](/home/yzhong239/nanochat-experiments/nanochat-1b-ellipsoidal-depth-read--vanilla-ellipsoidal-depth-read-s42-1b/logs/fused-debug.log)

<!-- sync:begin -->
<!-- sync:end -->

<!-- agent:begin -->
<!-- agent:end -->
