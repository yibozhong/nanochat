# 预测未来位置的最终层隐状态

检验把各层辅助目标从同层输入换成最后一个 Transformer block 的输出，能否降低相同训练 tokens 下的 clean validation CE。首轮 k=1，λ=0.1。每层保留独立的 512→128→512 SiLU predictor，预测直接加回当前输入。单次因果前向得到最终隐状态后，对偏移 k 的目标切断梯度并做 RMSNorm，全层共用同一个目标张量。每行末尾及跨文档的预测对从辅助 MSE 中排除，NTP 使用原有全部 targets。

沿用 vanilla 8×512、seed 42、FineWeb-Edu packed 2K、30,518 步和每步 32,768 tokens。对照 vanilla a2793a7e，并在重叠验证点与已停止的同层版本 bb76d3c7 比较。记录辅助 MSE、参数量和相同 GPU 的 tokens/s。正式训练前在同一次分配中进行 40 步配对短测和 checkpoint 恢复检查。

<!-- sync:begin -->
<!-- sync:end -->
