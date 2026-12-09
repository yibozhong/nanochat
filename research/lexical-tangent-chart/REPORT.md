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

<!-- sync:end -->

<!-- agent:begin -->

<!-- agent:end -->
