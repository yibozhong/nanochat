# Nanochat 1B 研究总览

正式研究使用 [nanochat-1b](https://wandb.ai/yibozhong657-none/nanochat-1b)。默认从零、seed 42，使用同一 packed 数据，30,518 步 × 32,768 tokens。

[每日看板](index.html) · [实验总表](RESULTS.csv) · [同协议排名](LEADERBOARD.md) · [实验规范](../AGENTS.md)

## 研究方向与状态

<!-- sync:begin -->

- [arc-interval](arc-interval/REPORT.md) · 主动终止 1 · 待 Agent 复核结论
- [causal-shear-ffn](causal-shear-ffn/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　H200 上第 7,750 步（253,952,000 tokens）验证 CE 为 3.709281，普通 vanilla 同点为 3.727936，改善 0.018655，低于继续训练要求的 0.06。32 个非零配对点均优于 vanilla，最近 1 亿 tokens 的 13 点平均改善 0.022353。同卡短测单步耗时增加 2.71%。
- [chord-ambient-ablation](chord-ambient-ablation/REPORT.md) · 运行中 2
- [chord-initial-velocity](chord-initial-velocity/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在相同协议和 seed 42 下，三种配置均完成了 1,000,013,824 个训练 tokens。从归一化 h₀ 投影生成初速度的基线（2e37a95d）最终验证 CE 最低，为 3.196963，独立速度表为 3.199604（ΔCE +0.002641），零初速为 3.207224（ΔCE +0.010261）。各自的验证曲线保存在研究目录和 Legacy 归档。
  - **待验证** 在匹配参数预算和优化器设置的多种子配对实验中，h₀ 投影能否在 1B tokens 时稳定取得比独立速度表更低的验证 CE？
- [chord-velocity-geometry](chord-velocity-geometry/REPORT.md) · 已完成 2 · 已复核
  - **实测结论** 在零初速、seed 42 的同协议对照中，两项实验均完成 1,000,013,824 tokens。自由速度版最终验证 CE 为 3.200898，比仅做切向投影的基线 aa44a2d7（3.207224）低 0.006326；平行移动版为 3.207386，比基线高 0.000161。
  - **待验证** 若统一前瞻归一化公式，并在多个种子上配对训练，仅改变速度写入时是否保留径向分量，保留它能否稳定降低 1B tokens 终点的验证 CE？
- [complementary-depth-writes](complementary-depth-writes/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　H100 上第 7,750 步累计 253,952,000 tokens，验证 CE 3.728568，普通 vanilla 同点为 3.727936，候选高 0.000632。32 个非零配对验证点中有 8 个领先，最近 1 亿 tokens 的 13 个点平均高 0.001506。候选与 vanilla 的同卡吞吐量为 435,223 和 489,968 tokens/s，步时增加 12.58%。完整预算与测试集均未评估。
- [conservative-residual](conservative-residual/REPORT.md) · 失败 1 · 已复核
- [context-assignment](context-assignment/REPORT.md) · 主动终止 1 · 已复核
- [counterfactual-key-normalization](counterfactual-key-normalization/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　H200 上从零训练到第 7,750 步、253,952,000 tokens，扣除历史 query 的通用匹配分后，验证 CE 为 3.745535。普通 vanilla 同点为 3.727936。32 个训练后配对点上候选均落后，最后一亿 tokens 平均高 0.014887。第 7,750 步的差为 +0.017600，触发预登记早停。[早停简表](../quarter-stops.csv)
- [depth-area](depth-area/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 训练后的 32 个配对验证点中，路径面积在 24 个点优于普通 vanilla。最后约一亿 tokens 的 13 个点，实验 CE 减去 vanilla 的平均差为 -0.00511。
  - **待验证** 本次曲线截至 25.4% 预算，完整 1B 的效果未知。
- [depth-coalescence](depth-coalescence/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 训练后的 32 个同 token 验证点均优于普通 vanilla，停止时改善为 0.02413。对固定分块 Block AttnRes，三组合并仅在 5 个点领先，停止时 CE 高出 0.03457。
  - **待验证** 已在 25.4% 预算处停止，当前只有早段学习曲线。
- [depth-read-budget](depth-read-budget/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 在 H200 上从零训练至第 7,750 步（253,952,000 tokens），验证 CE 为 3.696625，同点普通 vanilla 为 3.727936，改善 0.031311。训练后的 32 个配对点中有 31 个领先，最后一亿 tokens 的 13 个配对点平均改善 0.028093。第 7,750 步所需改善为 0.06，本次已早停。
- [depth-regression](depth-regression/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 初始化后 124 个同 token 验证点全部优于 vanilla，最后一亿 tokens 中 14 个配对点平均改善 0.03830。终点 dev CE 改善 0.03808，test CE 改善 0.04121。对照默认 Chord 的 dev 改善 0.09305，本实验达到其 40.93%。按已有 LDM 路线的特化保留此方法与权重。
  - **待验证** 可用相同预算分别固定词元斜率或深度坐标，检验收益来源。当前对照使用 seed 42。
- [depth-remainders](depth-remainders/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** H100 上第 7,750 步（253,952,000 tokens）的验证 CE 为 3.760531，普通 vanilla 为 3.727936。候选比基线高 0.032596，按约定早停。初始化后的 32 个同点中仅 1 个领先，最近一亿 tokens 的 13 个配对点平均高 0.030107。
- [depth-scattering](depth-scattering/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** H200 上第 7,750 步（253,952,000 tokens）的验证 CE 为 3.697124，普通 vanilla 为 3.727936，候选低于基线 0.030811。未达到改善 0.06 的继续条件，训练已正常早停。初始化后的 32 个同点中候选有 31 个领先；最近一亿 token 的 13 个同点上，候选 CE 减普通 vanilla CE 的均值为 -0.027382。
- [depth-slope-values](depth-slope-values/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，124 个低于普通 vanilla。在与原深度回归配对的 124 个点中，69 个低于该对照。1B 终点对普通 vanilla 的改善为 0.041684，占默认 Chord 对 vanilla 改善的 44.80%。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [ellipsoidal-depth-read](ellipsoidal-depth-read/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　NVIDIA H100 80GB HBM3 在第 7,750 步、253,952,000 tokens 的 dev CE 为 3.741237，比同点普通 vanilla 3.727936 高 0.013302。32 个非零配对点中有 2 个领先，最后一亿 tokens 平均比同点 vanilla 高 0.012935。同卡步时变化为 +12.03%，新增 24,576 个非词表参数。主配对的 CE 改善低于继续门槛 0.06，已早停。
- [event-age-ffn](event-age-ffn/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 第 7,750 步（253,952,000 tokens）的验证 CE 为 3.724874，同点普通 vanilla 为 3.727936，改善 0.003061，低于继续所需的 0.06，已早停。此前 32 个训练后的同 token 验证点有 30 个领先，最近一亿 tokens 的 13 个配对点平均改善 0.004325。
- [expiry-horizon-read](expiry-horizon-read/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，121 个低于普通 vanilla。对照组（纯写入寿命）共 124 个配对点，实验在其中 123 个点领先。1B 终点对普通 vanilla 的改善为 0.064204，占默认 Chord 对 vanilla 改善的 69.00%。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [ffn-attention-contrast](ffn-attention-contrast/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后的共同验证点中，实验的 CE 仅 2 次略低于 vanilla。最大改善出现在第 50 步，为 0.000223；第 7,750 步为 +0.005203。
  - **待验证** 该组已按预先登记的规则结束。完整预算结果留空。
- [ffn-depth-memory](ffn-depth-memory/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后共同验证点中，仅第 50 步低于 vanilla，改善 0.00156。其余 31 个点的 CE 均更高，到停止点高 0.02162。
  - **待验证** 本实验在 25.4% 预算结束，完整 1B 结果留空。
- [ffn-delayed-write](ffn-delayed-write/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　从零训练的 32 个非零同点均优于普通 vanilla。最大优势出现在第 500 步（CE 降低 0.154871），最近一亿 tokens 的 13 个同点平均降低 0.011540。第 7,750 步候选为 3.718115，普通 vanilla 为 3.727936，改善 0.009821，按 0.06 门槛早停。H100 的同卡步时增加 0.69%，峰值 allocated 显存增加 264 MiB。[早停简表](../quarter-stops.csv)
- [ffn-evidence-consumption](ffn-evidence-consumption/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 第 7,750 步（253,952,000 tokens），限制 FFN 自我强化的验证 CE 为 3.732864，普通 vanilla 为 3.727936，默认 Chord 为 3.637295。实验比 vanilla 高 0.004928，未达到至少降低 0.06 的门槛，作业已停止。初始化后的 32 个配对点中实验有 4 个领先；最近一亿 tokens 的 13 个点平均比 vanilla 高 0.005604。[早停简表](../quarter-stops.csv)
- [ffn-feature-innovation](ffn-feature-innovation/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　H200 上从零训练到第 7,750 步（253,952,000 tokens）。当前验证 CE 为 3.741359，比同点普通 vanilla 的 3.727936 高 0.013423，未达到改善 0.06 的继续条件。32 个非零配对点中有 6 个优于 vanilla，最近一亿 tokens 平均比 vanilla 高 0.011193。参数量与 vanilla 相等，同卡短测单步耗时增加 1.78%。
- [ffn-overlap-credit](ffn-overlap-credit/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　H200 上第 7,750 步（253,952,000 tokens）的验证 CE 为 3.730273，同点普通 vanilla 为 3.727936。候选高 0.002338，按预登记门槛早停。32 个训练后的同点中有 12 个优于 vanilla，最后一亿 tokens 的 13 个配对点平均高 0.000296。候选与对照同为 58,720,256 个参数，同卡步时增加 0.91%，峰值 allocated 显存均为 5.375 GiB。
- [ffn-transition-binding](ffn-transition-binding/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** H200 上第 7,750 步达 253,952,000 tokens。动态绑定的验证 CE 为 3.719447，同点普通 vanilla 为 3.727936，改善 0.008489，低于继续所需的 0.06，作业已正常早停。训练后的 32 个同点中有 28 个领先，最后一亿 token 的 13 个点平均领先 0.011165。
- [frame-transport](frame-transport/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，123 个低于普通 vanilla。对照组（球面单流）共 124 个配对点，实验在其中 123 个点领先。1B 终点对普通 vanilla 的改善为 0.059228，占默认 Chord 对 vanilla 改善的 63.65%。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [future-read-interference](future-read-interference/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　NVIDIA H200 从零训练至第 7,750 步、253,952,000 tokens 的验证 CE 为 3.725548，比普通 vanilla 3.727936 低 0.002388。32 个非零配对点中有 12 个领先；最后一亿 tokens 的 CE 平均比同点 vanilla 低 0.000259。步时相对同卡 vanilla 为 +8.68%，新增 28,704 个非词表参数。25% 改善不足 0.06，已早停。
- [interval-area-values](interval-area-values/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　第 7,750 步（253,952,000 tokens）验证 CE 3.729333，比普通 vanilla 的 3.727936 高 0.001398，未达到改善 0.06 的继续门槛。32 个非零配对点中 16 个较好，末 1 亿 tokens 的 13 点平均 CE 高 0.000899。同 H200 的单步耗时增加 7.44%。
- [latent-write-paths](latent-write-paths/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　H200 上第 7,750 步、253,952,000 tokens 的 dev CE 为 3.690330，比普通 vanilla 的 3.727936 低 0.037606。32 个非零配对点中有 31 个优于 vanilla，最近一亿 tokens 平均比 vanilla 低 0.037228。同卡单步耗时增加 5.37%，新增 8,320 个控制参数。主配对未达到改善 0.06 的继续门槛。
- [legacy-chord-1b](legacy-chord-1b/REPORT.md) · 主动终止 2，已完成 7 · 已复核
  - **实测结论** 在 1B、seed 42 的零初速配对中，完整切向 Chord 的 CE 为 3.207224。固定 μ=0 高 0.002750，仅前瞻高 0.060501，仅球面高 0.054617。更早的四标量查表版最终 CE 为 3.197763。
  - **待验证** 在相同零初速下，固定 μ=0 对 ambient 完整 Chord 的验证 CE 有多大影响？
- [lexical-affine-values](lexical-affine-values/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后的共同验证点中，有 30 个低于 vanilla。最小 ΔCE 为 -0.01545（第 3,500 步），停止点 ΔCE 为 -0.00386。
  - **待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。
- [lexical-belief-transition](lexical-belief-transition/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后的共同验证点中，有 3 个低于 vanilla。最小 ΔCE 为 -0.00740（第 50 步），停止点 ΔCE 为 +0.00347。
  - **待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。
- [lexical-depth-observation](lexical-depth-observation/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，121 个低于普通 vanilla。对照组（深度斜率 value）共 124 个配对点，实验在其中 118 个点领先。1B 终点对普通 vanilla 的改善为 0.063643，占默认 Chord 对 vanilla 改善的 68.40%。 对同等词表容量的普通 VE，终点验证 CE 低 0.001531，测试 CE 高 0.000776。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [lexical-residual-rotation](lexical-residual-rotation/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后的共同验证点中，有 1 个低于 vanilla。最小 ΔCE 为 -0.01329（第 50 步），停止点 ΔCE 为 +0.06786。
  - **待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。
- [lexical-signature-values](lexical-signature-values/REPORT.md) · 已完成 1 · 已复核
  - **实测结论** 在 124 个初始化之后的同 token 验证点中，123 个低于普通 vanilla。在与普通 VE配对的 124 个点中，1 个低于该对照。1B 终点对普通 vanilla 的改善为 0.047672，占默认 Chord 对 vanilla 改善的 51.23%。
  - **待验证** 本组使用 seed 42，额外种子的重复性尚待验证。
- [lexical-tangent-chart](lexical-tangent-chart/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　第 7,750 步、253,952,000 tokens 时，候选验证 CE 为 3.750847，普通 vanilla 为 3.727936，候选高 0.022911。训练后的 32 个共同验证点只有 3 个领先 vanilla，最后一亿 tokens 平均高 0.023936。H100 同卡步时增加 6.92%，峰值 allocated 显存增加 1,028 MiB。按 0.06 门槛早停，保留完整曲线和实现提交 45cf971。[早停简表](../quarter-stops.csv)
- [lexical-transition-operators](lexical-transition-operators/REPORT.md) · 主动终止 1 · 待 Agent 复核结论
- [mention-origin](mention-origin/REPORT.md) · 主动终止 1 · 已复核
- [merge-family-credit](merge-family-credit/REPORT.md) · 主动终止 1 · 已复核
- [nested-feature-bounds](nested-feature-bounds/REPORT.md) · 主动终止 1 · 已复核
- [ngram-activation-response](ngram-activation-response/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后的共同验证点中，有 27 个低于 vanilla。最小 ΔCE 为 -0.06841（第 250 步），停止点 ΔCE 为 -0.00549。
  - **待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。
- [observation-residual](observation-residual/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 第 7,750 步（253,952,000 tokens），验证 CE 为 3.759724，同点普通 vanilla 为 3.727936，候选高 0.031788，未达到降低 0.06 的条件。作业已在此步正常停止。在 H200 的同卡恢复与速度预检中，候选为 462,108 tokens/s，vanilla 为 505,252 tokens/s，候选单步慢 9.34%。
- [parity-marginal-residual](parity-marginal-residual/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　第 7,750 步、253,952,000 tokens 时，四通道偶校验的验证 CE 为 3.783215，普通 vanilla 为 3.727936，候选高 0.055279。训练后 32 个共同验证点中有 1 个领先，最后一亿 tokens 平均高 0.055045。H100 同卡步时增加 13.29%，峰值 allocated 显存多 2.50 GiB。按 0.06 门槛早停。[早停简表](../quarter-stops.csv)
- [prefix-frame-ffn](prefix-frame-ffn/REPORT.md) · 主动终止 1 · 已复核
- [procedural-pretraining](procedural-pretraining/REPORT.md) · 主动终止 5，等待同步 1
- [readout-inverse-feedback](readout-inverse-feedback/REPORT.md) · 主动终止 1 · 已复核
- [residual-admission](residual-admission/REPORT.md) · 主动终止 1 · 已复核
- [residual-cancellation](residual-cancellation/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后的共同验证点中，有 17 个低于 vanilla。最小 ΔCE 为 -0.00506（第 3,750 步），停止点 ΔCE 为 +0.00067。
  - **待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。
- [residual-hysteresis](residual-hysteresis/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　第 7,750 步、253,952,000 tokens 时 dev CE 3.730156，普通 vanilla 同点 3.727936，候选高 0.002220，未过改善至少 0.06 的门槛。32 个非零配对点只有 5 个领先，最近 1 亿 tokens 平均高 0.003359。H200 同卡吞吐候选 457,498、vanilla 499,612 tokens/s，步时增加 9.21%。
- [residual-mechanisms](residual-mechanisms/REPORT.md) · 已完成 4 · 已复核
  - **实测结论** 5 个配置均以 seed 42 完成 1,000,013,824 tokens。在零输出初始化的 vanilla 主干上，基线最终验证 CE 为 3.29265，Chord Next、AttnRes 和 mHC 分别降至 3.19696、3.20451 和 3.23794，对应 ΔCE 为 −0.09569、−0.08814 和 −0.05472。Native 基线的 CE 为 3.16445，但其主干和注意力协议不同，本组缺少可单独衡量 residual 贡献的 native 配对对照。
  - **待验证** 若给 Chord 和 AttnRes 相同的 H100 训练时长，并用多个随机种子做配对复验，Chord 的最终验证 CE 是否仍稳定更低？
- [reversed-affine-writes](reversed-affine-writes/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论**　H200 上第 7,750 步、253,952,000 tokens 的 dev CE 为 3.714867，比普通 vanilla 的 3.727936 低 0.013068。32 个非零配对点中有 31 个领先，最近一亿 tokens 平均比 vanilla 低 0.011826。同卡单步耗时增加 9.14%，新增 16,640 个分组参数。主配对未达到改善 0.06 的继续门槛。
- [secant-bracket](secant-bracket/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 训练后的 32 个同 token 验证点中，割线修正在 0 个点优于普通 vanilla。最后约一亿 tokens 的 13 个点，本方法减去 vanilla 的平均 CE 差为 +0.01585。
  - **待验证** 学习曲线截至 25.4% 预算，完整 1B 的效果未知。
- [source-covariance](source-covariance/REPORT.md) · 主动终止 1 · 已复核
- [suffix-expert-evidence](suffix-expert-evidence/REPORT.md) · 主动终止 1 · 已复核
  - **实测结论** 32 个训练后的共同验证点中，有 32 个低于 vanilla。最小 ΔCE 为 -0.44927（第 50 步），停止点 ΔCE 为 -0.00519。
  - **待验证** 本组在 25.4% 预算结束，完整 1B 的验证和测试结果留空。
- [surface-form-depth](surface-form-depth/REPORT.md) · 主动终止 1 · 已复核
- [writer-expiry](writer-expiry/REPORT.md) · 已完成 2 · 已复核
  - **实测结论** 纯写入寿命在 1B、seed 42 下的验证 / 测试 CE 为 3.236663 / 3.224336，相对普通 vanilla 分别改善 0.055990 / 0.055046。在带 VE 的对照中，加入寿命机制分别改善 0.049553 / 0.049198。
  - **待验证** 两组均使用 seed 42，跨种子的重复性尚待验证。

<!-- sync:end -->

## 核心发现与待验证问题

上方按方向汇总已复核的结论和待验证问题。首次实验前可打开对应 REPORT 查看假设、对照和判据。
