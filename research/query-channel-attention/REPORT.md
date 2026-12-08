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

<!-- sync:begin -->
<!-- sync:end -->
