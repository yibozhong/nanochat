# NanoChat 验证有效的研究思路

目标是找到独立于已有机制、无需额外词表、完整 1B 验证 CE 改善达到默认 Chord 九成的新方法。当前默认 Chord 参照为 `7337b20d`，改善 0.09305，九成约为 0.08374。

选题先查本页与 [failure.md](failure.md)。对照两边同一假设下的已有做法，试写二者同时启用的一层，分别关掉一项能恢复另一项，再查是否复用了同一信息。

新实验在 25% 时同 token 验证 CE 比普通 vanilla 至少低 0.05，先记「已过线」，继续跑完。以下是同协议 1B、seed 42 的完整结果，单项改善至少 0.03。历史实验沿用当次门槛。每组列代表结果，同族改善不累加。

| 基本假设 | 代表做法 | 验证 CE 改善 |
|---|---|---:|
| [跨层读取](#history) | AttnRes | 0.08814 |
| [多路残差](#routes) | mHC | 0.05472 |
| [位置与方向](#state) | Chord（输入投影初速） | 0.09569 |
| [原词与语境](#lexical) | Lexical Mogrifier | 0.06585 |
| [写入的可见时长](#lifetime) | Writer Expiry（无 VE） | 0.05599 |

<a id="history"></a>

## 跨层读取

**把历层写入相加，会不会丢掉接收层仍需选择的来源？**

允许不同接收层按需组合历史写入能降低验证 CE。

冻结模型中，用四个代表性读者压缩未来读数保留了 94% 的优势。Source Channel 相对 AttnRes 再改善 0.00886，两者都依赖接收层重读旧写入。

- [**early-attnres**](ideas/notes/early-attnres.md)　AttnRes · d38f2bd0，比 vanilla 低 0.08814。
- [**depth-changepoint**](ideas/notes/depth-changepoint.md)　让新写入重新估计当前计算阶段的起点，再分配旧信息的读权。降低门槛后复跑，1B 改善 0.05652，有效但未到 Chord 量级。
- [**depth-regression**](ideas/notes/depth-regression.md)　用两组向量统计量拟合写入随深度变化的线性趋势，按词选择读点。1B 改善 0.03808，可保留，离目标仍远。
- [**operator-probe**](ideas/notes/operator-probe.md)　把旧写入复合成旋转，等价于由历史构造键再做带符号的跨层加权读取。1B 改善 0.07768。与 AttnRes 同类，保留结果，不另作独立方向。
- [**source-channel**](ideas/notes/source-channel.md)　保留各层写入，按所有接收层的用途分布反推来源，再加权读取。1B 改善 0.09700，比 AttnRes 再低 0.00886，归入同一家族，保留成绩。

接收层若仍在按自身需要组合旧写入，更换查询、符号、键、求解器或缓存压缩方式只算变体。先固定历史，检查额外作用能否脱离这组权重。 [同组其他记录](failure.md#history)

<a id="routes"></a>

## 多路残差

**同一条残差流是否必须同时服务于寻址和内容传递？**

持久保留并混合多路残差，在这组配方下有效。

- [**residual-mechanisms**](ideas/notes/residual-mechanisms.md)　mHC · b4e0525d，比 vanilla 低 0.05472。

区分多条持久状态之间的读写路由与分支内部的分工。稀疏化、正交化、改守恒条件都可能只是在换混合矩阵。 [同组其他记录](failure.md#routes)

<a id="state"></a>

## 位置与方向

**仅靠当前位置，能否知道下一笔写入应该沿哪里走？**

速度参与状态更新，沿用原词表也能取得收益。

零初速 Chord 关闭前瞻读取后仍保留约 97% 的改善。速度影响后续写入是重要线索。双轴旋转与寿命读取组合，在同一预算下又比两个单项分别改善 0.02284 和 0.01786。

- [**legacy-chord-1b**](ideas/notes/legacy-chord-1b.md)　Chord（输入投影初速） · 2e37a95d，比 vanilla 低 0.09569。
- [**frame-transport**](ideas/notes/frame-transport.md)　让一次分支写入同步旋转两根正交轴，由后层选择读取方向。仅增 48 个标量，1B 改善 0.05923，未达 Chord 量级。

保持位置相同只改速度，或保留两根轴的内积只改转角。初速度与系数变化并入 Chord。同一组状态上的旋转写回优先作一族检查。 [同组其他记录](failure.md#state)

<a id="lexical"></a>

## 原词与语境

**已加入残差的原词，是否还需要在每次读取时单独参与？**

读取时让原词与累计上下文相互调制能改善预测。

- [**lexical-mogrifier**](ideas/notes/lexical-mogrifier.md)　Lexical Mogrifier · 512b3512，比 vanilla 低 0.06585。

固定词和上下文写入，判断新增效果能否由词特征上的条件门复现。另查保持原词身份、调制读数和改变持久更新能否分别开关。 [同组其他记录](failure.md#lexical)

<a id="lifetime"></a>

## 写入的可见时长

**一笔信息一旦写入，是否应该一直可见？**

由写入者分配消息寿命，单独启用就有收益。

由写入者定寿命与按剩余寿命读取可以分别控制。后者在固定寿命版本上提高了总收益，1B 改善为 0.06420。

- [**writer-expiry**](ideas/notes/writer-expiry.md)　Writer Expiry（无 VE） · 1f957f89，比 vanilla 低 0.05599。
- [**learned-expiry-duration**](ideas/notes/learned-expiry-duration.md)　让模型按层或按词决定一次写入可存续多久。复跑 1B 分别改善 0.06200 和 0.06366，逐词版略优。

直接删除、延迟交付和允许读取后降权会留下不同的可用历史。把同一笔消息过期后能否再读作为判据。 [同组其他记录](failure.md#lifetime)
