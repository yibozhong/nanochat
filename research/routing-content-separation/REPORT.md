# 分离注意力路由与内容表示

检验由单独的残差流生成 Q、K，并让内容流提供 V、经过 FFN 和输出头，能否降低相同训练 tokens 下的 clean dev CE。content 初值直接取原始 token embedding，routing 初值由它线性投影得到，每层一次因果 FlashAttention，共享注意力输出，通过两组线性投影分别写回。沿用原有的 RoPE、QK 归一化及全部 NTP targets。

首轮 content 和 routing 各 512 维，8 层、4 个 attention heads，头维度固定为 128。等宽 W_init 初始化为单位阵，其他宽度使用按输出 RMS 缩放的半正交矩阵。routing 写回、content 的注意力输出和 FFN 输出投影均从零开始。所有新增矩阵沿用 backbone 的 Muon 设置。第八层 routing 写回保存在模型中；NTP 只读最终 content，因此训练前向省去这次投影，优化器也跳过它。

对照为同一 FineWeb-Edu packed 2K 配方的 vanilla a2793a7e，seed 42，每步 32,768 tokens。短测在同卡上分别运行 40 步，比较 clean dev CE、参数量、训练矩阵 FLOPs 和第 11–39 步的 tokens/s。FLOPs 采用与基线相同的因果 attention 和矩阵乘加计数，省略逐元素操作和优化器。

## 停训结果

正式训练于第 23,000 步停止，共 753,664,000 tokens。双流模型和 vanilla 的最终同点 clean dev CE 分别为 3.420596 和 3.413893，差值为 +0.006703。最近 10 个同点验证中有 9 个双流 CE 较高。这次等宽配置没有显示持续的验证收益。实验实现已回退，权重已清理。[本次训练](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/5aa809e3) · [Vanilla](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/a2793a7e)

| H200 同卡短测 | 双流模型 | Vanilla |
|---|---:|---:|
| 第 40 步 clean dev CE | 6.665426 | 6.669345 |
| 第 11–39 步吞吐（tokens/s） | 493,812 | 504,131 |
| 总参数 | 61,079,552 | 58,720,256 |
| 每步估算训练 FLOPs | 10,308,726,816,768 | 9,896,409,956,352 |

<!-- sync:begin -->
<!-- sync:end -->
