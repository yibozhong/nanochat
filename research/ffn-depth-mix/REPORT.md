# 最后一层 FFN 如何利用浅层的激活

普通 FFN 的 down projection 只读本层的激活。实验检验最后一个 FFN 能否通过直接读取同一 token 在浅层的激活，降低下一词验证 CE。两组都以相同的层数、宽度及原有词表训练。

第 1 至 7 层按 vanilla 计算。在第 8 层，query 是本层的 ReLU² 激活，8 层同一位置的 ReLU² 激活同时作为 key 和 value。点积按 FFN 宽度 2048 的平方根缩放，以 FP32 在 8 层上做 softmax，再将加权和送入第 8 层已有的 down projection。各层保留梯度。总参数与 vanilla 相同。验证时对全部 dev token 求出每层的平均权重，可直接观察最后一层自身获得的权重。

以已有普通 vanilla a2793a7e 为配对基线，完整 1B dev CE 为 3.292653。新实验从零、seed 42，使用相同的 8×512、FineWeb-Edu packed 2K、每步 32,768 token 和 30,518 步预算。记录同 token 的 dev CE 差、吞吐和峰值显存。依仓库配方，先在同卡验证机制、短训和恢复，比较步时。第 7,750 步相对 vanilla 的 dev CE 改善至少 0.06 才继续。

<!-- sync:begin -->
<!-- sync:end -->
