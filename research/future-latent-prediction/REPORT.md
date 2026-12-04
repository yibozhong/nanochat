# 逐层未来隐状态预测

在 vanilla NanoChat 每个 Transformer block 前加入独立的无偏置 MLP，形状为 512→128→512，中间使用 SiLU。每个位置只读取自己的层输入，并将预测值加回该输入。各层预测相同序列内的下一位置，以切断梯度的同层输入为目标，按特征做无参数 RMSNorm 后计算 MSE。辅助损失在有效位置和层上取均值，首轮权重为 0.1。NTP 保留全部原始目标并向 predictor 反传。行尾和指向下一篇文档 BOS 的位置不参与辅助损失。

正式实验从零、seed 42、30,518 步，每步 32,768 tokens，配对 vanilla 为 a2793a7e。比较相同训练 tokens 的 clean dev CE，记录 train/dev 辅助 MSE、参数量、同卡吞吐及峰值显存。两条短测使用同一批次顺序与相同的主干初始权重。单卡预检覆盖因果性、目标梯度、文档边界、微批归一化与跨进程恢复。

## H100 短测与正式训练

在 H100 80GB 上，3 项 GPU 测试及第 2 步恢复到第 40 步的预检通过。40 步 clean dev CE 为 6.642315，vanilla 为 6.669326；预测模型的 dev MSE 为 1.851596。第 11–39 步吞吐分别为 446,459 和 487,481 tokens/s。总参数量分别为 59,768,832 和 58,720,256。

正式训练第 250 步（8,192,000 tokens），clean dev CE 为 5.261672，同 token 数的 vanilla 为 5.232968。[正式训练](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/bb76d3c7)

## 正式训练记录

<!-- sync:begin -->
<!-- sync:end -->
