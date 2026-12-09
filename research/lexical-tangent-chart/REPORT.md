# 上下文能否始终在输入词的同一个坐标系里积累？

普通残差把 Attention 和 FFN 的输出直接加到隐藏状态。球面方法可以把新写入解释为在当前状态附近移动，坐标系随深度改变。本组检验另一种假设：一个词从第一层到最后一层，都可以相对自己的原始 embedding 描述上下文。相同的上下文位移应当有唯一的读取方向，且小位移仍有普通归一化残差的一阶响应。

## 读写规则

e 是普通 vanilla 归一化后的输入词向量，全部层共用。该词从零开始积累位移 v，每次子层输出 f 后，先去掉 f 沿 e 的分量，再把剩余部分加到 v。设 q = ||v||² / (4||e||²)，新可见状态为 h = ((1−q)e + v)/(1+q)。Attention、FFN 和词表头按原有入口读取 h。e 非零时，h 与 e 等长，偏转角为 2 atan(||v||/(2||e||))。位移从零增大时，方向可以跨过与 e 垂直的赤道，并逐渐接近 −e。任意有限位移都不会产生分母奇点。退化的零输入沿用加法。每个词的位置独立维护这一次前向的坐标。e 来自原输入表并参与反传，坐标累积使用 FP32，主干读取 BF16。参数量与 vanilla 均为 58,720,256，解码仍用原 KV cache。

## 配对检验

主对照为从零训练的普通 vanilla a2793a7e，Chord 7337b20d 作为目标量级参照。另在预检第 40 步、正式 7,750 步与完整终点用同一套权重及 64 行 dev 比较三种读法。第一种是上述逆立体投影。第二种把 e+v 缩放回 e 的长度，只能到达与 e 同侧的半球。第三种按球面指数映射，以 ||v||/||e|| 为角度，较长位移可以绕过对跖点。三种映射在零位移提供同一输出和同一阶导数，后续各分支使用所选读法重新计算。比较可量化已训练模型对角度随位移增长规律的敏感性。

冻结 1B 配方为 seed 42、8×512、四头、全长 FA2、FineWeb-Edu packed 2K，30,518×32,768 = 1,000,013,824 tokens，关闭 VE 和 smear。同一 GPU 上先用显式投影矩阵和三角函数复核前向、反向及球面半径，检查零位移、零锚点、匹配初始化、有限梯度、因果缓存与 2→40 步恢复。候选同卡步时增加最多 15%。第 7,750 步同 token dev CE 至少降低 0.06 方可继续；完整 1B 改善至少 0.03 可保留。终点验证 CE ≤3.2089092 并核对测试 CE 和同卡成本，达到目标。[协议](../../AGENTS.md#默认-goal)

## 已有工作

nGPT 已在因果 LM 预训练中采用球面表示。Orthogonal Residual Update 删去沿当前残差方向的写入，在图像模型上做了配对。Curve Your Attention 在图表示学习中将注意力和 FFN 移到曲率可学的立体投影空间。仓库的 Chord 和 frame-transport 在层间更新球面位置，前者保留速度，后者还移动配套方向。这里每个 token 固定最初的词向量作为参照，训练的是普通分支在固定切平面中的加法，再用单一球面坐标映射读取。检索了 token-anchored tangent plane、fixed lexical anchor、stereographic residual、orthogonal residual updates 与因果 LM 预训练，在已核对的工作中未见此项配对。[nGPT](https://arxiv.org/abs/2410.01131) · [Orthogonal Residual Update](https://papers.neurips.cc/paper_files/paper/2025/file/67c15da4a9340140c60783d9a175fd3f-Paper-Conference.pdf) · [Curve Your Attention](https://arxiv.org/abs/2309.04082) · [移动标架](../frame-transport/REPORT.md)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-lexical-tangent-chart-s42-1b](configs/344b4057.json) | 主动终止 | 253952000 | 3.75085 | 0.02291 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: 344b4057@主动终止@253952000@3.75085@0.02291 -->

**实测结论**　第 7,750 步、253,952,000 tokens 时，候选验证 CE 为 3.750847，普通 vanilla 为 3.727936，候选高 0.022911。训练后的 32 个共同验证点只有 3 个领先 vanilla，最后一亿 tokens 平均高 0.023936。H100 同卡步时增加 6.92%，峰值 allocated 显存增加 1,028 MiB。按 0.06 门槛早停，保留完整曲线和实现提交 45cf971。[早停简表](../quarter-stops.csv)

**同权重比较**　在同一 eager 路径上，训练采用的逆立体投影 CE 为 3.750834。改用半球读取为 4.695651，指数映射为 4.346556，分别高 0.944817 和 0.595722。模型对位移如何映成球面角度敏感。这套固定坐标系从零训练后仍落后于相同预算的普通残差。

<!-- agent:end -->
