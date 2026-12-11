# 从 256 个历史 token 并行预测未来 128 个 token

独立双向 BERT encoder，6 层、宽度 256、4 头、FFN 1024，GELU、可学习绝对位置和 pre-LayerNorm。主干含归一化共 4,721,920 个参数。32,768 个原词表行在输入与词表预测之间共享，另有一行只用于输入的 MASK（ID 32768）。预测头仅在最后 128 个位置计算原词表上的完整 CE。

当 x[i] = i、t = 255 时，输入为 0…255 加 128 个 MASK；第 1、2、128 个标签分别为 256、257、383。预测时只传入历史 ID。每个预测位置均有不同的位置向量。

数据沿用 58.72M vanilla 的 FineWeb-Edu sample-10BT packed cache 及 RustBPE32K tokenizer。train 为 000–012 分片，dev 是 013 分片原有的 64 行。每条 2049-ID packed 行按原顺序取 5 个互不重叠的 384-ID 窗口，尾部 129 个 ID 跳过；保留行内原有文档边界。seed 42，从零跑 32,553 步，每步 16 行、80 个样本。语料预算 1,000,028,160 个 token，其中历史 666,685,440 个，CE 目标 333,342,720 个。MASK、跳过的行尾、验证和 smoke 读取均不计入训练预算。

验证集包含 320 个样本，共 40,960 个目标。记录总体与 offset 1、2–8、9–32、33–64、65–128 的目标平均 CE。终点用固定无自配对的行置换交换完整历史并保留窗口编号和标签；正的 shuffled − clean CE 表示原历史使该组预测更好。本组使用独立的验证协议。AdamW 峰值 LR 3e-4，40 步 warmup，后 65% 线性降至峰值的 5%。

GPU smoke 验证真实 packed batch、双向信息流、未来标签隔离、完整词表 CE、梯度、恢复及冻结接口。正式训练每 500 步更新 latest，并独立保存 dev 最佳；每满一小时通过集群 checkpoint 回传。结束时同时导出 final 和 best，可直接读取 checkpoint 归档（或单独的权重文件）：

```python
import torch
from nanochat.future_bert import FutureBert

encoder = FutureBert.from_checkpoint(checkpoint_archive, device="cuda", selection="final")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    features = encoder.prediction_hidden(history_ids)  # long [B, 256] -> [B, 128, 256]
```

`from_checkpoint` 将模型置于 eval 模式并冻结参数；第 0 个返回向量对应未来 offset 1。最终和最佳导出仅含模型权重及重建元数据；断点恢复另用保存优化器、随机状态和下一行位置的 latest.pt。
