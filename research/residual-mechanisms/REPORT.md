# 零输出初始化下，哪些 residual 机制改善 1B 预训练？

## 假设与实验设计

在 vanilla 主干上，分别测试历史状态读取、跨流混合和球面前瞻更新能否降低相同 tokens 下的 validation CE。四种方法共用同一个 vanilla baseline。另跑一个原生 nanochat baseline，记录带 SSSL、VE 等原生设计时的水平。

| 顺序 | 主干与 residual | 实验配置 |
| --- | --- | --- |
| 1 | vanilla baseline | 标准 residual 加法，全注意力 |
| 2 | native baseline | 原生 GPT，SSSL、VE、smear、x0、backout |
| 3 | vanilla + AttnRes | Block AttnRes，S=2 个子层 |
| 4 | vanilla + mHC | 4 条流，20 次 Sinkhorn |
| 5 | vanilla + Chord Next BF16 | 以 soft force 为位移，token-dependent 控制，从 h0 生成初速度 |

每条从零开始，seed 42，8 层、宽 512、上下文 2048，使用相同 packed FineWeb-Edu 数据顺序和 30,518 步学习率日程。每层 Attention 输出和 FFN down 投影均从零开始。六系数 Chord 使用 soft-force τ=0.05。原顺序作业逐配置验证首批梯度与断点恢复。

从 h0 生成初速度的 Chord Next 已按原 ID [2e37a95d](../legacy-chord-1b/configs/2e37a95d.json) 归档。历史四标量配方和旧消融已移入 [Legacy 归档](../legacy-chord-1b/REPORT.md)。[三种初速度](../chord-initial-velocity/REPORT.md)单独比较；以切向 Chord 为参照的[球面与速度前瞻](../legacy-chord-1b/chord-components/REPORT.md)保留在归档中。

## 实验事实

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [native-baseline-zero-s42-1b](configs/7e37ab98.json) | 已完成 | 1000013824 | 3.16445 | 0.00000 | self |
| [vanilla-attnres-zero-s42-1b](configs/d38f2bd0.json) | 已完成 | 1000013824 | 3.20451 | -0.08814 | a2793a7e |
| [vanilla-baseline-zero-s42-1b](configs/a2793a7e.json) | 已完成 | 1000013824 | 3.29265 | 0.00000 | self |
| [vanilla-mhc-zero-s42-1b](configs/b4e0525d.json) | 已完成 | 1000013824 | 3.23794 | -0.05472 | a2793a7e |

![08e694cd0517647a validation CE](curves-08e694cd0517647a.png)

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

## 分析、结论与待验证问题

主要判据是 vanilla 组在相同 token 点的 ΔCE 和完整学习曲线，同时报告参数量、理论 FLOPs、吞吐、峰值显存及训练时间。Native baseline 独立列出。待验证哪种机制能在 1B 预算内持续改善 CE，以及改善对应多少训练开销。

<!-- agent:begin -->

<!-- reviewed: 7e37ab98@已完成@1000013824@3.16445@0.00000,d38f2bd0@已完成@1000013824@3.20451@-0.08814,a2793a7e@已完成@1000013824@3.29265@0.00000,b4e0525d@已完成@1000013824@3.23794@-0.05472 -->

**实测结论** 5 个配置均以 seed 42 完成 1,000,013,824 tokens。在零输出初始化的 vanilla 主干上，基线最终验证 CE 为 3.29265，Chord Next、AttnRes 和 mHC 分别降至 3.19696、3.20451 和 3.23794，对应 ΔCE 为 −0.09569、−0.08814 和 −0.05472。Native 基线的 CE 为 3.16445，但其主干和注意力协议不同，本组缺少可单独衡量 residual 贡献的 native 配对对照。

**分析** 在 vanilla 组的共同验证点上，mHC 在 819.2 万至 4,096 万 tokens 之间领先，Chord 从 4,915.2 万 tokens 起一直领先，AttnRes 从约 1.31 亿 tokens 起持续优于 mHC，最终与 Chord 仅差 0.00755 CE。同款 H100 上，相对 vanilla 基线，Chord、AttnRes、mHC 的训练吞吐分别下降 20.0%、16.1%、27.8%，峰值显存也从 5.37 GiB 分别升至 6.39、7.42、8.66 GiB。推测 AttnRes 较高的吞吐可能缩小它在相同训练时长下与 Chord 的 CE 差距，现有实验只验证了单一种子的等 token 结果。

**待验证** 若给 Chord 和 AttnRes 相同的 H100 训练时长，并用多个随机种子做配对复验，Chord 的最终验证 CE 是否仍稳定更低？

<!-- agent:end -->

## 冻结诊断：跨层读取需要几种分数？

普通残差把每一笔写入按相同权重传给所有后层。我们用已经完成 1B 的 Block AttnRes（`d38f2bd0`）检验一个更窄的问题：一笔写入能否只给所有后层传一个随 token 变化的重要性分数？在 65,536 个独立训练位置拟合各来源分数的均值和主成分，冻结模型后在 131,072 个 dev 目标上重算全部后层。各读者保留自己的平均分数，层内的临时 attention 写入保留原始分数。

| 持久写入传给后层的信息 | dev CE | 保留的 AttnRes 相对 vanilla 改善 |
| --- | ---: | ---: |
| 完整分数 | 3.204470 | 100% |
| 所有后层共用一个动态分数 | 3.389881 | −110.1% |
| 第一主成分 | 3.408650 | −131.4% |
| 前两个主成分 | 3.249485 | 49.0% |
| 前四个主成分 | 3.223718 | 78.2% |

同批普通 vanilla 为 3.292715，原生 AttnRes 为 3.204540。冻结权重后，共用一个分数会失去模型原有的 CE 优势。保留四个主成分仍比完整分数高 0.01925 CE，按 64 行配对重采样的 95% 区间为 [0.01791, 0.02061]。这次干预测量已训练模型对各方向的依赖；从零训练时能否学到更紧凑的表示仍待检验。[预登记与逐行复核结果](/home/yzhong239/nanochat-experiments/attnres-frozen-source-score-rank/RESULT.md)

随后保留每笔来源的共同标量，将它在各后层的相对分数压成一个类别编号。每个来源的类别中心只用独立训练文本拟合。使用 4、16、64 类时，完整 dev CE 分别为 3.264817、3.235534、3.220747。64 类保留原优势的 81.6%，相对全维仍损失 0.01628 CE，95% 配对区间 [0.01514, 0.01748]，超过预登记的 0.01 容差。16 类正确解码比打乱编号低 0.39573 CE，仅传 16 类并去掉共同标量则升至 3.509736。在这些冻结权重上，预测既用到来源的整体显著性，也用到它具体供哪些读者使用。[离散读法的预登记与结果](/home/yzhong239/nanochat-experiments/attnres-frozen-source-score-profiles/RESULT.md)

同一个词出现在不同文章时，后层能否复用它的读取权重？冻结 AttnRes，保留每笔写入的共同分数和写入向量，只把前七个已完成 block 的各接收层分数偏差换为外部估计。32 行 train 提供了 2,757 个至少出现四次且可在词频档内配对的普通词，覆盖 dev 输入的 72.34%。H200 上，全维重建、使用全体词的平均偏差、使用同词的平均偏差、错配同频档另一词，完整 dev CE 依次为 3.204470、3.259211、3.231868、3.282384。同词比错词低 0.050516 [0.047298, 0.053894]，说明接收层偏好有跨文本复用的词身份成分。但同词仅恢复移除个体偏差所得 CE 损失的 49.95%，低于预登记的 75%，与全维仍相差 0.027397。结果覆盖上述常见词，按词均值由有限的训练样本估计。[按词替换的预登记与逐行结果](/home/yzhong239/nanochat-experiments/attnres-word-conditioned-receiver-profiles/RESULT.md)

在同一组冻结权重上进一步检验了按写入方向分配系数的能力。对每个 token 的每个 32 通道组，先把教师的来源系数沿同一射线缩放到离普通加法最近处，再用写入向量的固定投影最小二乘重建其偏差，最后还原尺度。全维重建 dev CE 为 3.204470，两个固定投影为 7.389022，四个为 5.582997，打乱两个投影与来源的对应关系后为 9.349175。即使允许读取教师系数，两个方向仍损失 4.184551 CE，逐行配对 95% 区间 [4.089822, 4.282659]。后续从零训练改用相邻双通道组内的完整二阶矩，保留每一组实际写入覆盖的方向。[冻结诊断、对照与逐行结果](/home/yzhong239/nanochat-experiments/attnres-ellipsoid-coefficient-projection/RESULT.md)

每个位置最多留下四笔跨层写入时，可以用未来各接收查询在现有候选上的读数改变来决定永久删除谁。冻结 1B AttnRes，在 H100 的 131,072 个 dev 目标上，全历史 CE 为 3.204499。按所有剩余查询中最大的删除影响决定去留，四槽 CE 为 3.396366，比只考虑当前查询的 4.044402 低 0.648036，逐行配对 95% 区间 [0.604153, 0.694315]。允许每层找回旧来源、重选四笔的 CE 为 3.307710。四槽不可逆删除比全历史高 0.191867，超过预登记容差 0.01。六槽可保留相对 vanilla 改善的 78.4%。这个结果保留了未来读者比当前读者更能指导删除的证据，四槽硬删除方向停在冻结筛查。[等容量对照、逐行结果与预登记](/home/yzhong239/nanochat-experiments/attnres-future-read-eviction/RESULT.md)
