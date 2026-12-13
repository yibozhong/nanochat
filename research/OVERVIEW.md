# Nanochat 1B 研究总览

正式研究使用 [nanochat-1b](https://wandb.ai/yibozhong657-none/nanochat-1b)。默认从零、seed 42，使用同一 packed 数据，30,518 步 × 32,768 tokens。

[成功记录](INSIGHTS.md) · [每日看板](index.html) · [实验总表](RESULTS.csv) · [同协议排名](LEADERBOARD.md) · [实验规范](../AGENTS.md)

## 研究方向与状态

<!-- sync:begin -->

[失败与未验证记录](failure.md)

- [chord-ambient-ablation](chord-ambient-ablation/REPORT.md) · 主动终止 1，已完成 2 · 已复核
  - **实测结论** 在 seed 42、1,000,013,824 tokens 的同协议对照中，零初速度的 ambient Chord 将前瞻系数 μ 固定为 0 后，验证 CE 为 3.21932，高于可学习 μ 基线 011078b9 的 3.20090（ΔCE +0.01842）。保留速度表和可学习 μ，同时取消初速度与逐层写入的切面投影后，重跑 d87100b0 的 CE 为 3.20028，仅比切向基线 7337b20d 的 3.19960 高 0.00067（配对依据为报告和所给 ΔCE，配置快照另记为 011078b9）。查表首跑 5ab93140 主动终止，缺少实际训练 tokens 和验证 CE，无法判断停训前的表现。
  - **待验证** 保持速度表和可学习 μ 一致，在多个种子上分别开关初速度投影和逐层写入投影，哪种组合能在 1B tokens 时稳定降低验证 CE？
- [chord-controls](chord-controls/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 seed 42、同协议的 1,000,013,824 tokens 终点，每个子层跨 token 共享六个可学习系数的静态版（b05451da）验证 CE 为 3.192728，低于按 token 调制系数的基线（7337b20d）的 3.199604，ΔCE 为 −0.006876。两组均保留独立初速度表和切面投影，均完成训练。
  - **待验证** 在更多随机种子上做同协议配对训练，静态版相对基线的终点 ΔCE 和最后 1 亿 tokens 共同验证点的平均 ΔCE 能否都稳定低于零？
- [chord-depth-scaling](chord-depth-scaling/REPORT.md) · 已完成 9 · 已复核
  - **实测结论** 宽度固定为 256、seed 为 42 的九次训练均完成 1,000,013,824 tokens。按 vanilla、static Chord、token-dependent Chord 的顺序，32 层终点验证 CE 为 3.38197、3.27663、3.28775，64 层为 3.26301、3.20656、3.20807，128 层为 3.19238、3.13407、3.14727。两种 Chord 相对同深度 vanilla 的收益都在 32 层最大，分别降低 0.10535 和 0.09422 CE。128 层跳层诊断中，最后 32 层有 31 层在 static Chord 上带来更大的验证 CE 增幅。
  - **待验证** 若在每个深度匹配总参数量，并用多个 seed 配对复跑，Chord 相对 vanilla 能否在 128 层比在 32 层更明显地降低训练 loss 尖峰的发生率？
- [chord-expiry](chord-expiry/REPORT.md) · 已完成 1 · 待 Agent 复核结论
- [chord-expiry-bypass](chord-expiry-bypass/REPORT.md) · 已完成 1 · 待 Agent 复核结论
- [chord-initial-velocity](chord-initial-velocity/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在相同协议和 seed 42 下，三种配置均完成了 1,000,013,824 个训练 tokens。从归一化 h₀ 投影生成初速度的基线（2e37a95d）最终验证 CE 最低，为 3.196963，独立速度表为 3.199604（ΔCE +0.002641），零初速为 3.207224（ΔCE +0.010261）。各自的验证曲线保存在研究目录和 Legacy 归档。
  - **待验证** 在匹配参数预算和优化器设置的多种子配对实验中，h₀ 投影能否在 1B tokens 时稳定取得比独立速度表更低的验证 CE？
- [chord-value-embeddings](chord-value-embeddings/REPORT.md) · 已完成 3 · 已复核
  - **实测结论** seed 42 的三种配置均完成 1,000,013,824 tokens。使用相同的逐层 value embedding（VE）时，vanilla 的终点验证 CE 为 3.23054，static Chord 为 3.15334（低 0.07720），token-dependent Chord 为 3.15306（低 0.07748）。以 token-dependent 减 static 计算，终点 CE 差从报告所列无 VE 时的 +0.00688 变为有 VE 时的 −0.000285，排序反转，但领先幅度很小。
  - **待验证** 在多个配对 seed 下仅切换 VE，能否稳定复现 token-dependent 相对 static 的 CE 差由正转负，并在 1B 终点和最后一亿 tokens 的平均配对差上都观察到这一反转？
- [chord-velocity-geometry](chord-velocity-geometry/REPORT.md) · 已完成 2 · 已复核
  - **实测结论** 在零初速、seed 42 的同协议对照中，两项实验均完成 1,000,013,824 tokens。自由速度版最终验证 CE 为 3.200898，比仅做切向投影的基线 aa44a2d7（3.207224）低 0.006326；平行移动版为 3.207386，比基线高 0.000161。
  - **待验证** 若统一前瞻归一化公式，并在多个种子上配对训练，仅改变速度写入时是否保留径向分量，保留它能否稳定降低 1B tokens 终点的验证 CE？
- [depth-changepoint](depth-changepoint/REPORT.md) · 主动终止 1，已完成 1 · 已复核
  - **实测结论**　复跑 `56e18058` 完成 1,000,013,824 tokens。验证 CE 3.236133，测试 CE 3.219575，分别比普通 vanilla 低 0.056520 和 0.059808。H200 同卡步时比 1.516。验证改善达到默认 Chord 改善的 60.7%。
  - **待验证**　同一位置的多个子任务若在深度上交错进行，只划分最近一段与所有更早写入，是否会限制对已有信息的选择？
- [depth-regression](depth-regression/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 初始化后 124 个同 token 验证点全部优于 vanilla，最后一亿 tokens 中 14 个配对点平均改善 0.03830。终点 dev CE 改善 0.03808，test CE 改善 0.04121。对照默认 Chord 的 dev 改善 0.09305，本实验达到其 40.93%。按已有 LDM 路线的特化保留此方法与权重。
  - **待验证** 可用相同预算分别固定词元斜率或深度坐标，检验收益来源。当前对照使用 seed 42。
- [depth-slope-values](depth-slope-values/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，124 个低于普通 vanilla。在与原深度回归配对的 124 个点中，69 个低于该对照。1B 终点对普通 vanilla 的改善为 0.041684，占默认 Chord 对 vanilla 改善的 44.80%。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [expiry-horizon-read](expiry-horizon-read/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，121 个低于普通 vanilla。对照组（纯写入寿命）共 124 个配对点，实验在其中 123 个点领先。1B 终点对普通 vanilla 的改善为 0.064204，占默认 Chord 对 vanilla 改善的 69.00%。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [frame-transport](frame-transport/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，123 个低于普通 vanilla。对照组（球面单流）共 124 个配对点，实验在其中 123 个点领先。1B 终点对普通 vanilla 的改善为 0.059228，占默认 Chord 对 vanilla 改善的 63.65%。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [frame-write-expiry](frame-write-expiry/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** NVIDIA H200，30,518 步、1,000,013,824 tokens，验证 CE 3.210588。相对同点普通 vanilla、双轴单独版、寿命读取单独版的 CE 差分别为 -0.082065、-0.022837、-0.017861。同卡预检步时 +14.55%。 完整 1B 测试 CE 3.196826。
- [learned-expiry-duration](learned-expiry-duration/REPORT.md) · 主动终止 2，已完成 2 · 已复核
  - **实测结论**　各完成 1,000,013,824 tokens 后，按 token 预测寿命 `b56b1e82` 的验证 / 测试 CE 为 3.228990 / 3.216456，层共享 `d1757ccd` 为 3.230650 / 3.215129。相对普通 vanilla，验证 CE 分别降低 0.063663 和 0.062003，达到默认 Chord 改善的 68.4% 和 66.6%。同卡预检步时比分别为 1.105（H200）和 1.125（H100）。
  - **待验证**　在不同种子下，这三种寿命方案能否保持一致的排序？
- [legacy-chord-1b](legacy-chord-1b/REPORT.md) · 主动终止 2，已完成 7 · 已复核
  - **实测结论** 在 1B、seed 42 的零初速配对中，完整切向 Chord 的 CE 为 3.207224。固定 μ=0 高 0.002750，仅前瞻高 0.060501，仅球面高 0.054617。更早的四标量查表版最终 CE 为 3.197763。
  - **待验证** 在相同零初速下，固定 μ=0 对 ambient 完整 Chord 的验证 CE 有多大影响？
- [lexical-depth-observation](lexical-depth-observation/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，121 个低于普通 vanilla。对照组（深度斜率 value）共 124 个配对点，实验在其中 118 个点领先。1B 终点对普通 vanilla 的改善为 0.063643，占默认 Chord 对 vanilla 改善的 68.40%。 对同等词表容量的普通 VE，终点验证 CE 低 0.001531，测试 CE 高 0.000776。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [lexical-mogrifier](lexical-mogrifier/REPORT.md) · 主动终止 1，已完成 1 · 已复核
  - **实测结论**　复跑 `512b3512` 在 1,000,013,824 tokens 时验证 CE 为 3.226799，测试 CE 为 3.212181。相对普通 vanilla 分别降低 0.065854 和 0.067201。H100 同卡步时比 1.244，验证改善为默认 Chord 改善的 70.8%。
  - **待验证**　在共享参数预算下，交替调制能否比增加相同数量的普通 FFN 参数取得更大改善？
- [operator-probe](operator-probe/REPORT.md) · 已完成 1 · 已复核
  - **实测结论**　62aee5c4 完成 30,518 步、1,000,013,824 tokens。验证 CE 3.214972，普通 vanilla a2793a7e 为 3.292653，改善 0.077681。测试 CE 3.201274，普通 vanilla 为 3.279382，改善 0.078108。H100 同卡步时比 1.1590。总参数 58,728,448，较 vanilla 仅增加 8,192 个跨词共享的查询参数。达到保留线，改善为默认 Chord 的 83.48%，验证 CE 距本轮 90% 目标仍差 0.006063。
- [residual-mechanisms](residual-mechanisms/REPORT.md) · 已完成 4 · 已复核
  - **实测结论** 5 个配置均以 seed 42 完成 1,000,013,824 tokens。在零输出初始化的 vanilla 主干上，基线最终验证 CE 为 3.29265，Chord Next、AttnRes 和 mHC 分别降至 3.19696、3.20451 和 3.23794，对应 ΔCE 为 −0.09569、−0.08814 和 −0.05472。Native 基线的 CE 为 3.16445，但其主干和注意力协议不同，本组缺少可单独衡量 residual 贡献的 native 配对对照。
  - **待验证** 若给 Chord 和 AttnRes 相同的 H100 训练时长，并用多个随机种子做配对复验，Chord 的最终验证 CE 是否仍稳定更低？
- [source-channel](source-channel/REPORT.md) · 已完成 1 · 已复核
  - **实测结论**　[09ffba42](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/09ffba42) 完成 1,000,013,824 tokens。只改变残差读法，验证 CE 3.195651，测试 CE 3.182842。相对普通 vanilla 分别改善 0.097002 和 0.096540。验证改善达到默认 Chord 的 104.25%，超过本次 90% 的目标。未增加按词元查表的参数，增加 8,192 个跨词共享参数，约占全模型的 0.014%。H100 同卡步时为 vanilla 的 1.695 倍，满足 2 倍上限。
- [writer-expiry](writer-expiry/REPORT.md) · 已完成 2 · 已复核
  - **实测结论** 纯写入寿命在 1B、seed 42 下的验证 / 测试 CE 为 3.236663 / 3.224336，相对普通 vanilla 分别改善 0.055990 / 0.055046。在带 VE 的对照中，加入寿命机制分别改善 0.049553 / 0.049198。
  - **待验证** 两组均使用 seed 42，跨种子的重复性尚待验证。

<!-- sync:end -->

## 核心发现与待验证问题

上方按方向汇总已复核的结论和待验证问题。
