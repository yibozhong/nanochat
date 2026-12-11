# 用共享的可学习 query 读取各层 FFN 激活

普通 vanilla 的最后一层 down projection 只读取本层激活。实验检验一个跨 token 共享的可学习查询能否按内容选择较浅层的 FFN 特征，并降低 held-out CE。先前直接用末层激活查询时，同 token 的自身权重几乎为 1。这次取消末层作为 query 的特殊地位，仍允许它作为候选层。

第 1 至 8 层都保留同一 token 的 ReLU² 输出。用仓库 AttnRes 的初始化和打分规则，令 score_l = dot(q, RMSNorm(a_l))。q 是 2048 维的可学习向量，初始化标准差为 0.02。RMSNorm 的缩放向量由各层共享，初值为 1，epsilon 为 1e-5。沿 8 层做一次 softmax，以得到的权重混合原始激活，仅送入第 8 层原有的 down projection。对所有层端到端反传。模型新增加 4,096 个参数。

复用纯 vanilla 对照 a2793a7e（1B dev CE 3.292653），从零训练 seed 42，8×512，FineWeb-Edu packed 2K。每步 32,768 tokens，共 30,518 步。按当前同卡步时比上限 2.00 预检，取消第 7,750 步 CE 早停。记录同 token dev CE、相对 vanilla 的差值、参数量、吞吐、峰值显存和验证集逐层平均权重。

<!-- sync:begin -->
<!-- sync:end -->
