# Query-dependent Channel-wise Attention

在已训练的 key-only 配方上增加每个 query、每个值通道的选择系数 U。有效权重是 1 + U × (G − 1)。测试假设是让查询能按通道选择或反转 key gate 的偏好，可以在相同训练 tokens 下进一步降低 clean dev CE。

W_U 和 W_G 初始化为零，b_U 初始化为 2，故 U 约为 0.964、G 为 1。此时 key gate 可从注意力获得梯度，G 开始区分不同位置后，query gate 也能获得梯度。两个 gate 的矩阵沿用 Muon，query bias 使用现有无权重衰减的 AdamW 控制参数组。

前向每个 tile 计算一次 QK，共享分数来累积普通值、加权值、key gate 和行和。三个矩阵积使用 FP32 累加。反向保存逐 query、逐通道的输出斜率以计算 U 的梯度。GPU 预检对照三次 FlashAttention 的结果及五组梯度，并检查滑窗、缓存、初始化端点和 40 步同卡训练。

正式实验使用 seed 42 和相同 FineWeb-Edu packed 2K 数据，30,518 步、每步 32,768 tokens。W&B 的 dev/key_only_ce 与 dev/ce_minus_key_only 使用已完成对照在相同 token 处的验证 CE。对照最终 CE 为 3.26167518。[Key-only run](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/2feb87dd)

| 同配方指标 | Key-only | 加 query gate |
| --- | ---: | ---: |
| 参数量 | 60,817,408 | 62,918,656 |
| 估算训练 TFLOPs/步 | 11.134 | 12.371 |

FLOPs 按因果可见位置和矩阵乘计算，反向按前向两倍估算。实际端到端吞吐取同卡预检第 11–39 步。

## 停训结果

正式训练完成 7,922 步（259,588,096 tokens）后，下一次优化器更新前检测到非有限 loss 或梯度。第 7,750 步（253,952,000 tokens）是最近一次完整验证，query + key 的 clean dev CE 为 3.697882，key-only 为 3.689227（ΔCE +0.008655）。除初始化外，32 个同 token 验证点的 query + key CE 均高于 key-only。[本次训练](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/6fdcbfae) · [Key-only 对照](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/2feb87dd)

H200 同卡 40 步短测中，query + key 吞吐为 344,744 tokens/s，key-only 为 367,297 tokens/s（下降 6.1%）。按用户要求结束该配置，删除实验权重，训练及推理入口恢复至 key-only 实现。

[逐点验证 CE 对照](paired-validation.csv)

<!-- sync:summary-only -->
<!-- sync:begin -->
<!-- sync:end -->
