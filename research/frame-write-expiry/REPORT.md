# 临时通信与长期状态更新是否应当分开？

沿用普通 vanilla 的 Attention、FFN、输入 embedding 和词表头。每个子层对自己的输出按原写入寿命模型的每头两组门控，分成一次、四次和永久份额，初始比例 1/4、1/4、1/2。永久部分通过 Frame Transport 的秩二 Cayley 更新同时旋转两根轴。旋转按完整分支输出的 RMS 做软归一化；缩小永久份额会相应减弱旋转。一次与四次份额保存在同一 token 的深度队列，接收者分别调制本次到期和仍可供后续层读取的消息，并与双轴读数相加。临时消息可以经接收者间接影响之后的计算。词表头只读最终的第一根轴。

## 配对检验

主对照为普通 vanilla a2793a7e。额外参数 32,048 个，均不按词元查表。已有双轴单独版 2d390a25 的 1B dev CE 为 3.233425，剩余寿命单独版 1c26e3e8 为 3.228449，普通 vanilla 为 3.292653。组合必须同时优于两个单独方法才算有组合增量。到约 25%（7,750 步、253,952,000 tokens）至少比同点 vanilla 改善 0.06，完整预算达到默认 Chord 改善量 90% 的线为 3.2089092。相同卡上步时最多增加 15%。seed 42，从零训练，数据、初始化、优化器、顺序与评估沿用 8×512 主协议。已有单独版用于同 token 比较，本组只申请一次正式训练。

到期队列和旋转分别有独立的完整预算对照。Expire-Span 学习序列记忆寿命，Orthogonal Updates 研究单流残差的正交写入。检索现代语言模型预训练中的有限寿命残差与旋转连接后，所查工作中未找到这一双轴永久更新与有限深度临时读取的直接配对。[双轴单独版](../frame-transport/REPORT.md) · [寿命单独版](../expiry-horizon-read/REPORT.md) · [Expire-Span](https://proceedings.mlr.press/v139/sukhbaatar21a.html) · [Orthogonal Updates](https://papers.neurips.cc/paper_files/paper/2025/file/67c15da4a9340140c60783d9a175fd3f-Paper-Conference.pdf)

## H200 工程验证

按同一门槛比较同卡第 11–39 步。初版步时增加 17.49%。调整写入核的线程分组后为 14.48%；进一步合并临时消息读取与 RMSNorm 后为 14.30%，候选与普通 vanilla 吞吐分别为 442,987 和 506,335 tokens/s。后者通过四项 GPU 正确性测试及 2→40 步恢复。正式训练以 seed 42 重新初始化模型、数据位置和日志。

<!-- sync:begin -->
<!-- sync:end -->

<!-- agent:begin -->
<!-- agent:end -->
