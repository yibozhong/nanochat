# 按 value 通道归一化的注意力

在每层 V 投影使用的 key 侧输入上增加一个零初始化、无偏置的线性投影，G = 2 sigmoid(W_G h)。每个通道的输出是 A(G·V) / AG。生产内核按 query/key 分块，每个分数块同时更新两个 FP32 累加器。只保存线性大小的行最大值和通道分母倒数，反向重算分数。沿用 RoPE、QK 归一化、因果关系和原头配置。

GPU 验证覆盖两次 FlashAttention 的输出和梯度对照、G=1、因果窗口、GQA、KV cache 及 gate 的 NTP 梯度。算子测试在训练形状 B=16、T=2048、H=4、D=128 下记录前向和前向加反向的时间与峰值显存，并分别与 vanilla 和双 FlashAttention 对照。40 步端到端测试使用同卡和相同的 batch，比较第 11–39 步吞吐、clean dev CE 和训练显存。

正式实验从零、seed 42，使用 8 层 512 维 vanilla backbone 和相同的 FineWeb-Edu packed 2K 数据，30,518 步、每步 32,768 tokens。每个正式验证点在 W&B 记录同期 vanilla CE 和差值。配对时核对数据、优化器、初始化和训练日程。[Vanilla 基线](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/a2793a7e)

<!-- sync:begin -->
<!-- sync:end -->
