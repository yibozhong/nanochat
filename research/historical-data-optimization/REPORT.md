# 上一步的参数梯度能否改善 vanilla 的训练数据？

在相同 FineWeb-Edu token 数下，检验历史梯度引导的输入扰动能否降低 clean validation CE。主对照为 vanilla a2793a7e，58,720,256 个参数，seed 42，30,518 × 32,768 tokens，终点 CE 3.292653。两组使用相同初始化、2K packed 数据顺序、MuonAdamW、学习率日程及验证集。

每个优化步使用上一步完整 NTP 梯度。第一步照常训练。其后沿归一化历史梯度在当前参数两侧各偏移 L2 距离 0.25，分别计算目标损失对输入 embedding 的梯度。两侧都包含输入表对应行的位移，探测仅计算输入反向。正侧减负侧给出混合 Hessian 方向，按每条 packed 序列的 Frobenius 范数缩放到原 embedding 的 10%，零方向取零。扰动 detach 后进行常规 NTP。超参数 `--historical-strength` 控制输入扰动强度。latest 保存上一步原始梯度。

主指标为相同 token 数的 clean dev CE 曲线及 1B 终点差。效率在同卡、同 batch 的短测中比较，分别从零跑 40 个更新，用第 11–40 步的总耗时计算 tokens/s，包含全部探测开销。正式训练另记录总训练耗时、吞吐与峰值显存。

## H200 配对诊断与停止记录

用户将正式 1B 预算转给 Lookahead，Historical 正式训练为 0 步。相同 seed、数据和 40 步短测下，0%、1%、5%、10% 历史扰动的全量 clean dev CE 依次为 6.66941、6.67547、6.78585、6.79663。H200 上第 11–40 步的吞吐为 vanilla 506,333、Historical 190,408 tokens/s。

在 Historical 短测 checkpoint 后的 8 个相邻 batch 上，每次从相同模型和 MuonAdamW 状态分别执行普通更新和 10% 更新。历史梯度内积平均从 0.590 升至 2.624，余弦从 0.255 升至 0.746；探测半径减半后的方向余弦平均 0.989。10% 更新后的下一批 clean CE 比普通更新高 0.03341，独立 dev CE 高 0.03270，两项均为 8/8。两个更新都使 dev CE 平均下降，下降量分别为普通 0.04535、10% 0.01265。差异表明，在这段训练里，增大与过去梯度的内积选择了对下一批及 dev 较差的更新。结果来自 seed 42 的局部配对。

[逐步诊断数据](paired-debug.json)

## 正式训练记录

<!-- sync:begin -->
<!-- sync:end -->
