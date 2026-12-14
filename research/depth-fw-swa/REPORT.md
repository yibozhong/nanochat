# depth-fw-swa

## 假设与实验设计

把所有注意力窗口限制为 256 后，FW 能否补回缺失的 KV 历史？直接对照是[全注意力联合训练](../depth-fw/REPORT.md) e3f5f269。主干后四头 4× FW、独立单位阵初始化 Q/O、C=256、2K 上下文、seed 42。基础版外层在线和主干 NTP 各占一半。另比较内层动量 SGD 和把两项外层权重都设为 1 的 Muon。

自动表为 W&B 快照，部分作业的同步早于停止或完成。[配对日志](paired-dev.csv)保留本地归档中实际评估到的步数，空白表示该步未评估关闭写入的 CE。

## 实验事实

<!-- sync:begin -->

| 配置 | 状态 | 验证 tokens | 最近 CE | ΔCE | 基线 |
|---|---|---:|---:|---:|---|
| [swa256-depth-fw-qo-c256-2k-s42-1b](configs/8f129ab4.json) | 主动终止 | 163840000 | 3.78262 | — | 12b7d6bd |
| [swa256-depth-fw-qo-c256-4k-s42-1b](configs/521dfac8.json) | 主动终止 | — | — | — | 12b7d6bd |
| [swa256-post-fw4x-4h-c256-2k-s42-1b](configs/15eb9125.json) | 主动终止 | 172032000 | 3.79811 | — | 8f129ab4 |
| [swa256-post-fw4x-identity-qo-c256-aux50-2k-s42-1b](configs/7df1b4e1.json) | 主动终止 | 65536000 | 3.94139 | — | a2793a7e |
| [swa256-post-fw4x-identity-qo-c256-aux50-sgd-2k-s42-1b](configs/e9ab655d.json) | 等待同步 | 917504000 | 3.33369 | — | a2793a7e |
| [swa256-post-fw4x-identity-qo-c256-muon-sum1-1-2k-s42-1b](configs/422fa4e5.json) | 主动终止 | 475136000 | 3.59731 | — | a2793a7e |
| [swa256-post-fw4x-private-qo-c256-2k-s42-1b](configs/3c35c02d.json) | 主动终止 | 131072000 | 3.83281 | — | a2793a7e |

![5a064aeddb9aef97 validation CE](curves-5a064aeddb9aef97.png)

![b1629379b8495fb1 validation CE](curves-b1629379b8495fb1.png)

[完整验证曲线数据](curves.csv)

<!-- sync:end -->

## 分析、结论与待验证问题

### 第 5,000 步的配对验证

| 模型 | Run | Dev CE | 关闭写入 CE | 写入收益 |
|---|---|---:|---:|---:|
| 全注意力 vanilla | a2793a7e | 3.78409 | | |
| 全注意力 Muon | e3f5f269 | 3.74298 | 3.79020 | 0.04723 |
| SWA Muon | 7df1b4e1 | 3.78479 | 3.87058 | 0.08578 |
| SWA 动量 SGD | e9ab655d | 3.77464 | 3.86701 | 0.09237 |
| SWA Muon 两项各 1 | 422fa4e5 | 3.77661 | 3.86353 | 0.08691 |

滑窗下，Muon 的写入收益增大了 0.03856，但关闭写入时的差距达到 0.08038。开启写入后仍落后全注意力 FW 0.04182。这里关闭写入只改变评估，保留训练出的 FW 读出。

### 后续曲线

- SWA Muon 各 0.5 的最后配对点为第 5,000 步。第 250 到 5,000 步每隔 250 步对齐，动量 SGD 在 20 个点上都更低。动量 SGD 完整 1B 的 dev/test CE 为 3.305313 / 3.290552，test 仍落后全注意力 vanilla 0.01117。
- 两项各 1 的 Muon 最后配对点为第 21,000 步，dev CE 3.45931，同步数的全注意力 vanilla 和全注意力 FW 分别为 3.45289 和 3.42564。两条早停曲线都没有 1B 终点。

以上比较以短上下文 CE 为准。检索表现和相对纯 SWA 的净收益需要单独对照。
