# 双 tower 的前瞻监督

问题是同一组私有前瞻 hidden states 在显式预测未来词元后，能否降低最终下一词验证 CE。主比较为 λ=1 减 λ=0；两组同时从零训练，使用相同数据、seed 42、配对初始化和优化配置。每组训练 30,518 步、1,000,013,824 个真实 NTP token。辅助标签不额外计入语料预算。

8×512、4 个头的 vanilla 中取 6 层生成因果状态，剩余 2 层用于当前预测。两个 tower 共用从第 6 层输出投影的一份真实 KV。1 层前瞻 tower 使用 8 个跨位置共享的 offset query；它们使用锚点 t 的 RoPE，从最近 256 个真实位置及同组 1…j 的 query 中读取。两个预测层复用一份私有 KV，分别在完整真实因果历史与自己的 8 个私有位置上归一化。只缓存共享主干的层内因果 KV 和供两个 tower 读取的一份真实 KV。块稀疏注意力按 128×128 tile 索引计算可见关系。

NTP 使用 vanilla 的完整 packed 目标，包括 BOS。λ=1 的辅助项只计入同一行、同一文档内的有效 (t,j)，按有效目标总数平均。λ=0 保留全部参数、计算 z 的路径和 NTP 对其的反传。两组均通过同一共享 LM head 预测。复用原 FineWeb-Edu、RustBPE、2K 序列、32,768 token/update、Muon 和 AdamW 分组及学习率曲线。对照 vanilla 可用原入口的 vanilla_baseline 配方复现。

| 配置 | 1B dev NTP CE | 不含 embedding/LM head 的参数 | tokens/s | 峰值分配显存 | 设备 |
|---|---:|---:|---:|---:|---|
| vanilla a2793a7e | 3.292653 | 25,165,824 | 484,398 | 5,770,930,688 B | H100 80GB |
| 双 tower λ=0 | 待完成 | 28,311,552 | 待完成 | 待完成 | 待调度 |
| 双 tower λ=1 | 待完成 | 28,311,552 | 待完成 | 待完成 | 待调度 |

参数列排除了词元 embedding、LM head 和 8×512 的 offset embedding。只排除词元 embedding 与 LM head 时，两组双 tower 各有 28,315,648 个参数。吞吐以真实 NTP token 除以训练步用时，计入辅助计算。每个 GPU 作业内还用相同硬件短测 vanilla 和对应 tower。正式验证记录完整 dev 的 NTP CE，λ=1 另记录每个 offset 的 CE 和有效数。正确性预检使用非零残差输出投影，核对未来扰动、并行与缓存解码、窗口边界、私有组隔离、联合 softmax 的数值及梯度。

## 验证曲线

<!-- sync:begin -->
<!-- sync:end -->
