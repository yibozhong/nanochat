# 局部短语能否改变 FFN 对上下文的响应曲线？

组名 `ngram-activation-response`，归入数据与 FFN 架构的联合实验。常规 vanilla 用同一条 ReLU² 曲线处理所有词、所有短语的上下文。这里让已经读到的短语决定每个 FFN 神经元从哪里开始响应，再减去该短语在零上下文激活处的输出。研究的问题是，这种短语特有的非线性能否在相近的每步计算预算下改善下一词预测。

## 计算

每个位置从可见前缀取以当前词结尾的二元和三元组，分别做确定性寻址。每张表有 262,144 行、每行 128 个 BF16 特征；缺少前缀的阶数贡献零。两张表的输出拼成 256 维短语表示 m，供第 2、4、6、8 层复用。每层用独立投影给 2,048 个神经元各生成位移 b = 1.5·tanh(W·m/1.5)。令 a 为该层通常的 FFN up 投影，传给 down 投影的激活是 ReLU²(a+b) − ReLU²(b)。a 为零时输出严格为零；b 为零时恢复原始激活。对于正 b，这条曲线可对负向上下文变化输出负值。训练与解码共用规则，KV cache 只额外携带最后两个词元 ID。

原始网络和零输出初始化配对。查表参数从零开始，与基础 embedding 独立，使用原生 value embedding 的 AdamW 学习率。层内投影使用主干 Muon。共增加 69,206,016 个参数，含 67,108,864 个查表参数和 2,097,152 个稠密投影参数。正式实验记录训练吞吐、显存和总 FLOPs。

## 前作与边界

Engram 和 SCONE 已在现代语言模型用过 n-gram 记忆。Chorus 复用短语表并进行逐层适配，STEM 则用词元查表替换 FFN 的 up 投影，保留稠密 gate。Dynamic ReLU 在视觉网络中根据输入调整激活函数。本组测试的是保留原 FFN，令短语决定二次整流曲线的响应位置，并显式扣除短语在零输入时的贡献。检索 n-gram conditional activations、learned activation thresholds、static FFN memory、shifted rectifiers 等交叉文献，未找到同一规则用于现代因果 LM 预训练。与 vanilla 的配对测量整个模型改动的收益，包括增加的记忆容量；单独归因给响应曲线需要同容量消融。[Engram](https://arxiv.org/abs/2601.07372) · [SCONE](https://arxiv.org/abs/2502.01637) · [Chorus](https://arxiv.org/abs/2611.23386) · [STEM](https://arxiv.org/abs/2601.10639) · [Dynamic ReLU](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/08/2003.10027.pdf)

## 预注册判据

同一 vanilla a2793a7e、seed 42、FineWeb-Edu packed 2K、8 层 × 512、FA2、32,768 tokens/步、30,518 步。GPU 预检对照逐位置标量寻址、响应函数导数、初始恒等、因果与 KV cache、全模型参数归组和有限梯度；做 2→40 步恢复和同卡速度对照，容许单步开销最多 15%。正式第 7,750 步验证 CE ≤3.6979356122 才继续。完整 1B 的 CE ≤3.2626530242 为明确改善，≤3.2089092016 达到预注册的 Chord 量级。

## 实测结果

第 7,750 步（253,952,000 tokens），实验验证 CE 为 3.722444952，同点 vanilla 为 3.727935612。NVIDIA H200 同卡短测中，实验为 481,307 tokens/s，vanilla 为 505,336 tokens/s，单步耗时增加 4.99%。作业按预登记门槛停止并正常回传。已清理该组 checkpoint，结果与配置保留。[配对数据](comparison.json) · [W&B](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/a8967945)

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [vanilla-ngram-response-s42-1b](configs/a8967945.json) | 主动终止 | 253952000 | 3.72244 | -0.00549 | a2793a7e |

![09c92a717b71cb92 validation CE](curves-09c92a717b71cb92.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

<!-- agent:begin -->

<!-- reviewed: a8967945@主动终止@253952000@3.72244@-0.00549 -->

**实测结论** 32 个训练后的共同验证点中，有 27 个低于 vanilla。最小 ΔCE 为 -0.06841（第 250 步），停止点 ΔCE 为 -0.00549。

**分析** 短语阈值带来的优势在第 250 步达到 0.06841。第 6,750 至 7,750 步的五个配对点中，改善缩小到 0.00156 至 0.00780。早期优势没有维持到预注册判定点。

**待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。

<!-- agent:end -->
