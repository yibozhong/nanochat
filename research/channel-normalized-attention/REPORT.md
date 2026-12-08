# 按 value 通道归一化的注意力

在每层 V 投影使用的 key 侧输入上增加一个零初始化、无偏置的线性投影，G = 2 sigmoid(W_G h)。每个通道的输出是 A(G·V) / AG。生产内核按 query/key 分块，每个分数块同时更新两个 FP32 累加器。只保存线性大小的行最大值和通道分母倒数，反向重算分数。沿用 RoPE、QK 归一化、因果关系和原头配置。

GPU 验证覆盖两次 FlashAttention 的输出和梯度对照、G=1、因果窗口、GQA、KV cache 及 gate 的 NTP 梯度。算子测试在训练形状 B=16、T=2048、H=4、D=128 下记录前向和前向加反向的时间与峰值显存，并分别与 vanilla 和双 FlashAttention 对照。40 步端到端测试使用同卡和相同的 batch，比较第 11–39 步吞吐、clean dev CE 和训练显存。

正式实验从零、seed 42，使用 8 层 512 维 vanilla backbone 和相同的 FineWeb-Edu packed 2K 数据，30,518 步、每步 32,768 tokens。每个正式验证点在 W&B 记录同期 vanilla CE 和差值。配对时核对数据、优化器、初始化和训练日程。[Vanilla 基线](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/a2793a7e)

## H200 同卡短测

seed 42，训练 40 步、1,310,720 tokens，在相同的 131,072 个 dev tokens 上计算 CE。端到端吞吐取第 11–39 步，显存为 PyTorch 分配峰值。

| 模型 | 参数量 | clean dev CE | 训练 tokens/s | 峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| Vanilla | 58,720,256 | 6.669308 | 508,324 | 5.37 GiB |
| Channel-wise | 60,817,408 | 6.668713 | 367,804 | 6.39 GiB |

同一 H200 的 BF16 算子测试采用 B=16、T=2048、4 头、每头 128 维，预热 5 次，取 15 次 CUDA 计时的中位数。峰值显存包含输入和输出。

| 注意力实现 | 前向 ms | 前向及反向 ms | 前向及反向峰值 MiB |
| --- | ---: | ---: | ---: |
| Vanilla FlashAttention | 0.273 | 1.015 | 353.0 |
| 两次 FlashAttention 参考 | 0.742 | 2.698 | 737.0 |
| 融合 Triton | 0.383 | 3.930 | 384.5 |

融合实现比双 FlashAttention 参考的前向快。加入反向后，每次调用多用 1.232 ms。40 步配对的 CE 差为 −0.000595，端到端吞吐比 vanilla 低 27.6%。

<!-- sync:begin -->
<!-- sync:end -->
