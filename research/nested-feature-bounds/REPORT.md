# 每层能否通过排除不合适的特征值来构造最终表示？

普通残差让每一层移动一个点，后续层可以完全撤销先前的移动。本组让每个 token 的每个通道维护一个区间，Attention 和 FFN 依次从一侧裁掉一部分。每个后续中点都必须落在此前所有区间里。这个限制可以保护早期确定的特征，也可能让早期的错误判断无法纠正。两种效应哪个更大，由普通下一词预测的验证 CE 判定。

## 更新

初始中点 m 是 vanilla 归一化后的输入 embedding。各通道初始半径 r = 4，单位是初始 embedding 的均方根。每个子层读取中点，按原来的 pre-norm 和投影得到提议 u。逐通道取 s = tanh(u/4)，随后 m′ = m + r s，r′ = r (1 − |s|)。若 s > 0，仅下界上升 2rs，上界原样保留；若 s < 0，仅上界下降。选 4 的同时令 tanh 的输入除以 4，使第一次写入在零附近对 u 的导数为 1。全部原有输出投影为零时，整网输出与 vanilla 相同。最后的词表头读取中点。

由更新式可直接推出，某通道到当前层为止的绝对位移之和等于 4 − r。因此每个 token 可用的剩余移动量由它实际走过的路径决定，同一中点仍可以接受不同大小的下一次修改。全部层照常执行。实验用 FP32 保存中点和半径，每次传给原有 Attention、FFN 和末端 RMSNorm 时转回原激活精度。全网零新增参数，原有词表、FA2 及生成时的 KV cache 照常使用。

## 已有工作与对照

Vilnis 等使用超矩形表示知识图谱实体，用交集和体积计算事件概率。Sparse Universal Transformer 的 stick-breaking 机制控制每个 token 的计算深度。Highway 与 Attention Residuals 都可按历史来源混合向量。这里每个坐标的正负更新共同消耗同一份半径，任一子层之后的轨迹都受已确定的上下界约束。仓库已有的 residual-cancellation 统计正负写入的抵消量，后续分支仍能任意写入。检索了 nested feature intervals、shrinking hidden bounds、signed stick-breaking residuals、per-coordinate path-length budgets 与 causal LM pretraining 等组合，核对的现代 LM 预训练工作中未见该更新规则。[Box Lattice Measures](https://aclanthology.org/P18-1025/) · [Sparse Universal Transformer](https://aclanthology.org/2023.emnlp-main.12/) · [Attention Residuals](https://arxiv.org/abs/2603.15031) · [跨层抵消量实验](../residual-cancellation/REPORT.md)

## 配对与判据

普通 vanilla a2793a7e 为主对照，Chord 7337b20d 为收益参照。纯 vanilla 8×512、4 头、2K、FineWeb-Edu packed、seed 42、1,000,013,824 tokens。VE 和 smear 关闭。预检需验证与显式区间端点实现的前向及梯度一致、任意深度嵌套、相反方向连续写入、初始恒等与导数、因果解码及诊断恢复。同卡步时最多增加 15%。第 7,750 步同 token 验证 CE 至少改善 0.06 才继续，完整预算降低 0.03 可保留，dev CE ≤3.2089092016 达到 goal，终点评估测试 CE。[配对曲线](../channel-normalized-attention/vanilla-1b.json)

## 25% 早停

第 7,750 步（253,952,000 tokens）的完整词表验证 CE 为 3.792428，比同点 vanilla 的 3.727936 高 0.064492。未达到改善 0.06 的预登记门槛，作业已停止。同点默认 Chord 为 3.637295。实验与 vanilla 均有 58,720,256 个可训练参数。配对 A100-SXM4-40GB 单步耗时长 5.42%。 [早停简表](../quarter-stops.csv)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-nested-feature-bounds-s42-1b](configs/0247a745.json) | 主动终止 | 253952000 | 3.79243 | 0.06449 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 0247a745@主动终止@253952000@3.79243@0.06449 -->

训练后的 32 个共同验证点中，有 0 个优于同 token 的 vanilla。最后一亿 tokens 的 13 个共同点，实验减 vanilla 的平均 CE 为 +0.061880。

<!-- agent:end -->
