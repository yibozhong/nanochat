# 如果三个隐藏特征已给出线索，第四个是否应该随之改变？

普通残差把各子层输出逐通道相加。若注意力和 FFN 都没有给某个通道写入，它在下一层就保持原值。本实验让每四个通道共同表达四个二值特征。一个特征本身收到的证据为零时，另外三个特征也能改变它的读数。训练仍按普通的下一词目标进行，每个注意力头和 FFN 可以学习把哪些特征放在同一组。

## 写入与读取

原词向量 e 经过 vanilla 的输入 RMSNorm。每个 token 从 z=0 开始，16 个子层依次把普通 Attention 或 FFN 的输出加到 z。每次读取时，把 z 的每四个连续通道看作四个隐藏符号 sᵢ∈{−1,+1} 的证据。该组温度 T=√(1+mean(zᵢ²))。在四个符号乘积为 +1 的八种组合中，每种组合的相对权重为 exp(Σ zᵢsᵢ/T)。传给下一层和输出头的四个通道分别为 eᵢ+T·E[sᵢ]。同一组 z 总给出同一组边缘期望。

例如，后三个符号都受到正向证据时，即使第一个 z 为零，第一个符号也更可能为正。实现先求 mᵢ=tanh(zᵢ/T)，然后 E[sᵢ]=(mᵢ+∏ⱼ≠ᵢmⱼ)/(1+∏ⱼmⱼ)。每组只需常数次逐元素运算。|zᵢ/T|≤2，分母至少为 1−tanh(2)⁴。初始 z=0 时，四个期望全为零，读取对 z 的一阶导数是单位阵。零投影初始化因此给出和普通 vanilla 相同的起始预测。z 与主干前向用 BF16，读出内部的温度和期望用 FP32。零新增参数，原 embedding、词表头和 KV cache 均按原配方使用。

## 配对检验

主对照为普通 vanilla a2793a7e，目标量级为 Chord 7337b20d。同权重机制对照使用相同的温度和分组。第一项允许全部 16 种符号组合，所得期望就是 mᵢ，可以测量跨通道约束的作用；第二项保留乘积为 −1 的另外八种组合，检查模型是否依赖所训练的符号关系。三种读法在零证据处的值与一阶导数完全一致。正式对照均在同一完整 dev、相同权重上重新计算所有后续层。

从零 seed 42，8×512、四头、2K 全长 FA2、58,720,256 参数，关闭 VE 和 smear，同一份 FineWeb-Edu packed 2K。30,518 步，每步 32,768 tokens。预检以四符号枚举的原始联合分布核对输出和梯度、因果与缓存、初始权重和 2→40 步恢复。同卡步时开销 ≤15%。第 7,750 步的同 token dev CE 需比 vanilla 低至少 0.06；完整 1B 的目标 dev CE ≤3.2089092，再核对 test CE 及同卡开销。[协议](../../AGENTS.md#默认-goal)

## 前作

奇偶校验码的 sum-product 解码可以从其他位的软证据恢复一个位的边缘信息。早期神经网络曾在有噪声的隐藏节点中形成冗余编码。已有 lexical-belief-transition 对每个通道独立做二状态转移，source-covariance 汇总同一注意力来源上的两个 value 特征。本实验在层间保存普通加性证据，只在读取时对同一位置、同一组四个隐藏符号做精确联合边缘化。用 parity-constrained hidden activation、check-node residual stream、Ising feature marginals 与 Transformer LM pretraining 等检索时，在已核对的现代因果语言模型预训练工作中未找到此项实验。[Sum-Product 算法](https://doi.org/10.1109/18.910572) · [带噪隐藏节点与纠错编码](https://papers.nips.cc/paper_files/paper/1992/hash/c361bc7b2c033a83d663b8d9fb4be56e-Abstract.html) · [逐通道状态转移](../lexical-belief-transition/REPORT.md) · [来源协方差](../source-covariance/REPORT.md)

<!-- sync:begin -->

<!-- sync:end -->

<!-- agent:begin -->

<!-- agent:end -->
