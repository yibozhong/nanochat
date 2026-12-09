# 输出层应该怎样把预测错误传回主干？

对普通 vanilla 的输出层，记 W 为词表行、h 为最后一次 RMSNorm 的输出，原始词表分数是 W h。训练时的 softcap 和完整词表 CE 给出这些分数的梯度 r。vanilla 传回 Wᵀr。如果沿这个方向移动 h，各方向的分数变化还会再乘一次 W。W 的大奇异值方向因而被放大，小奇异值方向被削弱。本组检验一个基本假设：让主干沿着输出层的最陡下降方向学习，是否优于直接求出能实现目标分数变化的隐藏状态改变量？

## 实验

给定同一 r，求使 ||W v − r||² + λ ||v||² 最小的 v，其中 λ 是 WᵀW 的平均特征值的 1/8。解的方向为 (WᵀW + λI)⁻¹ Wᵀr。每个 token 的 v 重新缩放到原梯度 Wᵀr 的范数，把方向变化和局部学习率分开。原梯度为零时仍传回零。对优化器，实际参数更新还受后续链式求导和各参数组学习率影响。

每次训练反向传播从用于当前前向计算的 BF16 输出矩阵重建 FP32 Gram 矩阵，512 维 Cholesky 分解后计算逆反馈。词表输出层的参数梯度、交叉熵、softcap、评估和推理均沿用 vanilla。输入表和输出表仍然独立，不增加参数或持久优化状态。该变换只在 W 可表示的子空间里改方向。若 vanilla 已通过权重和优化器学出合适的几何，或区分能力主要受词表到隐藏空间的秩限制，这个实验就可能达不到中期 CE 门槛。

## 已有工作与预测

《Lost in Backpropagation》在 LM 预训练中分析了线性输出层造成的梯度压缩及其训练影响；本实验固定前向秩，专门测量可表示方向的相对缩放。Target Propagation 研究逆反馈与 Gauss–Newton 的关系。Pseudo-Inverse Tying 在现代语言模型中耦合输入和输出表示，训练和推理共享同一潜在词表；本组只改变普通未绑定输出头向主干传回的方向。检索了 LM head gradient bottleneck、pseudoinverse readout feedback、hidden gradient preconditioning 与 untied language model pretraining 等组合，已核对的工作中未见这个配对。[Godey 与 Artzi](https://arxiv.org/abs/2603.10145) · [Meulemans 等](https://arxiv.org/abs/2006.14331) · [Gu 等](https://arxiv.org/abs/2602.04556)

## 判据

纯 vanilla 8×512、4 头、2K、seed 42，FineWeb-Edu packed 1,000,013,824 tokens。没有 VE、smear 或新增 embedding。主对照 a2793a7e，Chord 收益参照 7337b20d。GPU 预检用独立 SVD 对照奇异矩阵的逆反馈，测零梯度、分支隔离、完整模型因果性、普通与融合 CE 的 head 梯度，以及从诊断第 2 步恢复至第 40 步。相同 GPU 单步耗时上限为 vanilla 的 1.15 倍。第 7,750 步验证 CE 须比 vanilla 低至少 0.06。完整 1B 降低 0.03 可保留，dev CE ≤3.2089092016 达到 goal。终点另核验测试 CE。[配对曲线](../channel-normalized-attention/vanilla-1b.json)

## 25% 早停

第 7,750 步（253,952,000 tokens）的完整词表验证 CE 为 3.986595，比同点 vanilla 的 3.727936 高 0.258660。未达到改善 0.06 的预登记门槛，作业已停止。同点默认 Chord 为 3.637295。实验与 vanilla 均有 58,720,256 个可训练参数。配对 H200 单步耗时长 2.20%。 [早停简表](../quarter-stops.csv)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-readout-inverse-feedback-s42-1b](configs/b019638f.json) | 主动终止 | 253952000 | 3.98660 | 0.25866 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: b019638f@主动终止@253952000@3.98660@0.25866 -->

训练后的 32 个共同验证点中，有 0 个优于同 token 的 vanilla。最后一亿 tokens 的 13 个共同点，实验减 vanilla 的平均 CE 为 +0.261560。

<!-- agent:end -->
