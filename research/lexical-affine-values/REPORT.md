# 注意力能否按发送词和接收词的相对关系传递内容？

组名 `lexical-affine-values`，归入注意力 value 的架构实验。同一个上下文位置可以为不同的接收词发送不同的内容。在普通注意力中，每个头通过一个权重调节源位置的整条 value；本组让词对还能决定其中一半通道的原点和方向。研究问题是，在保留一次 FlashAttention 和原始 Q/K 权重计算的情况下，这种关系表示能否提高下一词预测质量。

## 计算与对照

每个词元查一次共享的表，拿到一组二维平面的三个数 s、u、v。s 通过 tanh 限幅。对局部坐标 (x,y)，该词的映射是 T(x,y) = (x+u, y+s·x+v)。在第 2、4、6、8 层，对每个注意力头的一半通道应用这一映射，另一半沿用原始 value。先把源位置 j 的 value 通过 T_j 写入共同坐标，做通常的加权平均，再通过接收位置 i 的逆映射读出。注意力权重之和为 1，因此这等价于先对每个源的 value 应用 T_i 的逆与 T_j 的复合，再求加权平均。相同词元之间相对变换恒为恒等。KV cache 直接保存变换后的 value。

初始化时词表全零，所有映射都是恒等变换，与普通 vanilla 的起始参数及基础输出逐项配对。额外词表大小 32,768 × 384，共 12,582,912 个参数，按 native value embedding 的 AdamW 学习率训练。与 vanilla 对照决定是否保留。若达到完整预算，再并列报告历史 vanilla+VE（ff02097b）的 CE；该对照使用四张独立表、额外约 6,711 万参数，单独列出，无法独立归因于相对坐标中的某个分量。[原有 VE 实验](../chord-value-embeddings/REPORT.md)

## 前作与实验边界

GTA 在多视角视觉中用已知相机几何对齐注意力的源与接收坐标。RoVE 在因果语言建模中按照已知相对位置旋转 value；ResFormer 研究跨层复用首层 value，nanochat 也已有直接加入词元 value 向量的配方。本组研究从下一词预测中学习每个词的可逆仿射坐标，让源词和接收词共同决定 value 的相对平移和剪切。检索了 lexical / content-dependent value frames、relative value transforms、GTA、rotary value embeddings 和 token-conditioned value gating，未找到以这个词元仿射规则做现代因果语言模型预训练的直接复现。[GTA](https://takerum.github.io/gta/) · [RoVE](https://arxiv.org/abs/2606.11275) · [Value Residual Learning](https://aclanthology.org/2025.acl-long.1375/)

## 预注册判据

配对 vanilla a2793a7e，同一 seed 42、8 层 × 512、FineWeb-Edu packed 2K、全词表 NTP、FA2、30,518 步和 1,000,013,824 tokens。GPU 测试用逐对坐标显式展开检验前向与反向、恒等初始化、因果遮蔽、KV cache 和优化器分组。同一 GPU 先做 2→40 步断点恢复及匹配吞吐，时间开销上限为 15%。正式第 7,750 步需 dev CE ≤ 3.6979356122 才继续。1B 终点 CE ≤ 3.2626530242 达到 0.03 改善，≤ 3.2089092016 达到约定的 Chord 量级。

## 实测结果

第 7,750 步（253,952,000 tokens），实验验证 CE 为 3.724077404，同点 vanilla 为 3.727935612。NVIDIA H200 同卡短测中，实验为 494,974 tokens/s，vanilla 为 504,646 tokens/s，单步耗时增加 1.95%。作业按预登记门槛停止并正常回传。已清理该组 checkpoint，结果与配置保留。[配对数据](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/b5077fd6)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-lexical-affine-values-s42-1b](configs/b5077fd6.json) | 主动终止 | 253952000 | 3.72408 | -0.00386 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: b5077fd6@主动终止@253952000@3.72408@-0.00386 -->

**实测结论** 32 个训练后的共同验证点中，有 30 个低于 vanilla。最小 ΔCE 为 -0.01545（第 3,500 步），停止点 ΔCE 为 -0.00386。

**分析** 第 250 步实验 CE 比 vanilla 高 0.01027，第 3,500 步低 0.01545，判定步低 0.00386。最有利的观测点约达到预注册改善幅度的一半，这种词对变换在本配方下带来的净收益较小。

**待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。

<!-- agent:end -->
