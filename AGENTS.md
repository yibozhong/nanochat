# Chord residual

新实验中，“Chord”或“ChordRes”默认指 token-dependent 六系数 BF16、球面 h 和切向速度 v（`project_only`）。每次写入时，将旧速度和实际弦位移投到新位置的切面，再沿投影后的旧速度分解位移。每个子层根据当前 token 的 h 调制系数。Static 六系数版本供显式指定的消融使用。两版共用 vanilla 主干、τ=0.05 的 soft force 和同一个 update-based 球面更新。

| 用户称呼 | 1B 提交参数 | 现有参数文件的初速度 |
| --- | --- | --- |
| Chord、ChordRes、token-dependent 或 Next Chord | 默认，可显式指定 `--recipe chord_next_bf16` | 独立 token 速度表。[模型参数](research/connections/ngpt/chord.args) |
| static 或 scalar 消融 | `--recipe chord_scalar_bf16` | 独立 token 速度表。[模型参数](research/connections/ngpt/chord_scalar.args) |

消融只改用户点名的设置，其余继承当前默认配方。例如“static 查表”仅将六个系数改为各子层内跨 token 共享，仍保留可学习的前瞻和双步长。

完整 Chord 默认用独立速度表（`--velocity-init token`），查到的向量先投到 h0 的切面。也可从归一化的 h0 生成初速（`projected_h0`），或从静止开始（`zero`）。比较控制方式时匹配初速度和速度几何。默认切面投影可显式指定 `--project-only`。自由速度消融用 `--ambient-velocity`，token-dependent 的平行移动消融用 `--parallel-transport`。速度表沿用输入 embedding 的 AdamW 组，W_v 沿用主干矩阵 Muon 组，六系数及 token 调制使用 nanochat routing AdamW 组。历史实验使用各自的 manifest 和归档配方。[Chord 说明](research/connections/ngpt/CHORD.md)

## autoresearch

- 探索 Chord 这类基础改进时，主实验使用普通 vanilla（1B 对照 `a2793a7e`），只启用待测方法。VE（value embeddings）、smear 及普通 vanilla 之外的其他现有增强保持关闭。提交前核对实际模型入口、配置和参数量。
- 在相同训练预算和评估口径下，用「普通 vanilla 的验证 CE − 仅加新方法的验证 CE」衡量独立收益，并与同一基线上的 Chord 改善量比较。
- 优先探索沿用 vanilla 输入 embedding、无需新增 embedding 或按词元查表参数的方法。小模型上，一张额外词表就可能大幅增加参数量并降低 CE。单一规模的改善不足以判断扩大模型后能否保留收益。
- 若额外 embedding 是方法的核心，记录其用途、参数量及占总参数的比例，注明有无同容量对照和去表消融。独立收益以去表配对为准，可扩展性以跨规模实测为准。
- 已有组合结果按其实际配方单列。例如在 VE 上加入新方法的增量用普通 VE 作对照。只有用户明确要求组合实验时才提交相应作业。

### 机制筛选

- 立项前写出最简更新式，对照最接近的已有工作和本地结果，说明主要收益可能来自哪一步。避免与 AttnRes、mHC 等已有方法本质相同或高度相似的选题，未能分清时先在笔记中完成归约。
- 若核心是供接收层选择、重加权或组合各层历史写入，按 AttnRes 同类处理。更换查询、归一化、符号或用路径变换生成键仍可能属于此类。若核心是多路残差的读写、混合与路由，按 mHC 同类处理。稀疏性、守恒约束、转移矩阵的参数化变化本身不足以另立方向。
- 判断时保留实际的约束和可用信息。普通加法可形式化为线性组合，辅助状态也未必承担多路路由。检验能否给出相同信息条件下的直接归约，或通过配对单独检验实质不同的机制。落入已有机制的候选记下理由、换题，保留已跑数据，不作为独立新方法达标。

### 默认 goal

在 NanoChat 新方法探索中，用户说“开 goal”“激活 goal”或将 autoresearch goal 设为 active 时，若未另给目标，直接以以下默认探索 prompt 和本节现行约定作为目标与完成条件。当次明确指定的目标、预算和停止条件优先。恢复已有 goal 时沿用该 goal 的进度。

默认探索 prompt（按最新 25% 门槛更新）

> 这个会话进行一些对于vanilla改进，需要按照约定protocl对方法分类整理。我们主要的核心是：挑战一些基本的假设，得到一些fundemental的改进，看看效果会不会更好，可以是架构也可以和data结合起来，总之计算量不差太多的同时比vanilla明显好。选题先明确一条 vanilla 的基本假设、替代它的机制和可证伪的对照。单独调参、叠加已有模块或对上一方案做局部变体，不单列为新 idea。（完整 1B 的验证 CE 比普通 vanilla 至少低 0.03 可保留）。注意方法要调研一下，不要有直接的前作（前作如果没有在modern llm pretrain setting用过那么不直接算前作，这种情况可以拿来跑我们的nanochat看看）。训练过程中：训练开始之后估计ETA然后等到ETA时间附近再轮询监测，训练之前可以定期监测看看有没有实现问题导致训练没有跑上来。训练到 25% 左右（按 ETA 到点检查），如果验证 CE 比普通 vanilla 在同一 token 点降低不足 0.05，就停止这个 idea 的 run，回退实现并清理专属 checkpoint。本地留一条含方法、run ID、步数/tokens、同点实验与基线 CE、改善量及停训原因的简要记录后，删除对应 W&B run。如果达到要求那就可以等待跑完（不要一直监控，估计ETA），然后报告最后的效果，咱们有leaderboard的。

达到研究目标的结束条件沿用用户的简短 prompt：

> 按照nanochat repo的agents.md里面的autoresearch goal的指示，继续探索idea，直到一个可以和chord类似并且不依赖额外embed的idea出现，goal结束

判定达标时，使用只含 vanilla 原有 embedding 的完整 1B run。若某个版本新增了按词元查表的参数，只有去表版本本身达到下列 Chord 门槛，才算完成 goal。

现行 1B 配方的执行与完成条件

- 提交前查现代因果语言模型预训练中的直接前作，在专题报告中登记研究问题、已有工作的区别、配对基线和判据。训练按下节的 1B 工作流执行。
- 单独验证待测方法，按上文的纯 vanilla 和 embedding 规则归因。用同卡短测控制计算代价，新实验的单步耗时最多比普通 vanilla 增加 100%（同卡步时比 ≤ 2.00，恰好 2.00 通过）。
- 开训前定期检查调度及实现错误。正式开训后估计 ETA，到约 25%（当前第 7,750 步）与普通 vanilla 在同一 token 点比较验证 CE。改善至少 0.05 时继续，按基线未舍入值计算，当前要求验证 CE ≤3.6779356122。改善小于 0.05 时停止该 run，回退该路线并清理专属 checkpoint。核对实际早停后，在[早停简表](research/quarter-stops.csv)留一行配对结果，随后删除该项目中对应的 W&B run。历史结果按各自在当时登记的门槛认定。通过则更新 ETA，在终点附近核验完整结果。
- 同协议完整 1B 验证 CE 改善至少 0.03 的方法可保留。一个新方法单独达到默认 Chord 对普通 vanilla 改善量的 90% 即可结束本次 goal。当前 8×512 参照为 vanilla `a2793a7e`（3.292653）与 Chord `7337b20d`（3.199604），按未舍入数据对应终点 CE ≤3.2089092。报告验证 / 测试 CE、同卡开销与配对关系，并更新专题报告、总表和对应协议的 leaderboard。
- 只有核实达到目标，或用户明确指定停止，才结束 goal。思路耗尽、单项早停或暂时没有在途任务均不能结束 goal。一个方向结束后记录边界，继续查找早期工作或列出 vanilla 基本假设逐项挑战。优先选择主要收益机制不同的设计，避免仅换查询、打分或局部实现就视为新方法。

## 1B 实验工作流

六系数 Chord 的初速度比较见[初速度报告](research/chord-initial-velocity/REPORT.md)。旧四标量实验，以及以零初速切向 Chord（aa44a2d7）为参照的固定 μ、仅前瞻、仅球面三条六系数消融，已按 run ID 冻结在 [Legacy](research/legacy-chord-1b/REPORT.md)。六系数切向基线 aa44a2d7（零初速）、2e37a95d（h0 生成）也从此归档读取。归档保留原协议、配置、指标和曲线，活动 leaderboard 按现行研究分组。

本仓库新授权的正式训练默认从零、seed 42、1B tokens。所有新 1B 配方默认将每层 Attention 输出投影和 FFN down 投影置零。历史作业按其保存的配置恢复。packed FineWeb-Edu 下每步 32,768 tokens，共 30,518 步、1,000,013,824 tokens，warmup 和衰减使用 30,518 步日程。正式训练每满 1 小时（3,600 秒）通过 exit 85 回传 checkpoint；不足一小时完成的作业直接在结束时回传。每 500 步滚动写入本地 latest，best 单独保留。作业恢复沿用自身正式 checkpoint 和 run ID。GPU 诊断仍在同一分配内独立执行，只写本地文件。

- 正式研究只使用 W&B 的 [nanochat-1b 项目](https://wandb.ai/yibozhong657-none/nanochat-1b)。旧 nanochat 项目归档在原处。新协议的同步、分析和排名仅读取新项目。
- 一个 group 对应一个研究问题，使用稳定的英文短名，如 `chord-initial-velocity`。一个 run 对应一个配置，名称说明架构、改动和 seed。提交前在 `research/<group>/REPORT.md` 写清假设、配对基线、改变的变量和判据；先查已有报告，保留停训及负结果。
- 正式入口为 `research/connections/native/chord/submit.py`。指定 `--recipe`、`--group` 和 `--baseline-run`，可用 `--name` 定制名称。基线填 `self`，实验组填写该项目基线的 run ID。新配方复用这一入口和 `scripts.connection_train`。仅在获得训练授权后提交。来自旧项目的 CE 不参与新协议对照。残差研究组用 `--recipe residual_suite --group residual-mechanisms --baseline-run self` 提交一个顺序作业。先预检六个配置，再逐条正式训练，各自保存 checkpoint 和 W&B run。
- W&B 和本地配置快照记录完整模型、训练和优化器超参数、实际参数量、数据及 tokenizer 版本、seed、GPU、Git commit 和预算。终止作业时在作业目录写入含对应 `run_id` 的 `STOPPED.json` 与原因，以区分主动终止、失败和分段恢复。
- [总览](research/OVERVIEW.md)记录核心发现、状态和待验证问题；[总表](research/RESULTS.csv)保存客观指标；[leaderboard](research/LEADERBOARD.md)按协议分榜。每个方向在自己的 REPORT 内保留假设、实验设计、结果、分析和结论。报告写中文，技术术语可保留英文。区分实测事实、解释和未验证假设。
- 每次成功同步后，原子更新[单页研究看板](research/index.html)，作为 nanochat-1b 的日常阅读入口。Overview 汇总研究方向与结论，Leaderboard 沿用同协议完整预算排名，Experiments 内嵌专题报告和曲线，Running 显示调度状态与已训练 tokens，Archive 区分运行失败、主动终止、中断和完整配对后最终 CE 高于基线的结果。结论尚未复核时注明状态。页面使用同步器的同一批数据，可离线打开；同步失败时保留上一次成功生成的页面。
- 用 `uv run --no-project --script scripts/research_sync.py --review-ended` 刷新。脚本通过 W&B API 分页读取全部 validation CE，以训练 tokens 为横轴，生成每组的曲线图、原始曲线、配置快照及客观结果。AP 定时执行这一命令；组内已登记作业均结束后，Agent 解读完整曲线并更新 REPORT 与 OVERVIEW。数值同步失败、离线未上传、分析待复核应单独标记。已结束组的同一结果只复核一次。需要全量重读历史曲线时加 `--refresh`。
- ΔCE = 当前配置验证 CE − 基线在同一 token 点的验证 CE，负值表示改善。协议匹配包含数据划分、tokenizer、主干、输出初始化、精度、训练预算、LR 日程、主干优化器、seed 和验证口径。缺基线或缺同 token 验证点则留空。leaderboard 只列达到完整预算、通过相同协议核验的最终验证结果。早停或失败仍保留已观测曲线。
- 算力栏记录累计理论训练 FLOPs 及估算范围，吞吐量为训练 tokens 除以累计训练步耗时，显存为各恢复分段中最大的 allocated bytes。性能对比需要相同 GPU；不同协议分别解释。CSV 空值表示尚无有效观测。
- 自动事实区和已复核的分析区有 HTML 标记。手工备注写在标记外；新报告可沿用 [Chord 初速度报告](research/chord-initial-velocity/REPORT.md) 的结构。集群 job/PID、授权与停止操作继续记入 home 的 RESEARCH_HISTORY.md。
