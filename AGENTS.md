# Chord residual

新实验中，“Chord”或“ChordRes”默认指 token-dependent 六系数 BF16、球面 h 和切向速度 v（`project_only`）。每次写入时，将旧速度和实际弦位移投到新位置的切面，再沿投影后的旧速度分解位移。每个子层根据当前 token 的 h 调制系数。Static 六系数版本供显式指定的消融使用。两版共用 vanilla 主干、τ=0.05 的 soft force 和同一个 update-based 球面更新。

| 用户称呼 | 1B 提交参数 | 现有参数文件的初速度 |
| --- | --- | --- |
| Chord、ChordRes、token-dependent 或 Next Chord | 默认，可显式指定 `--recipe chord_next_bf16` | 独立 token 速度表。[模型参数](research/connections/ngpt/chord.args) |
| static 或 scalar 消融 | `--recipe chord_scalar_bf16` | 独立 token 速度表。[模型参数](research/connections/ngpt/chord_scalar.args) |

消融只改用户点名的设置，其余继承当前默认配方。例如“static 查表”仅将六个系数改为各子层内跨 token 共享，仍保留可学习的前瞻和双步长。

完整 Chord 默认用独立速度表（`--velocity-init token`），查到的向量先投到 h0 的切面。也可从归一化的 h0 生成初速（`projected_h0`），或从静止开始（`zero`）。比较控制方式时匹配初速度和速度几何。默认切面投影可显式指定 `--project-only`。自由速度消融用 `--ambient-velocity`，token-dependent 的平行移动消融用 `--parallel-transport`。速度表沿用输入 embedding 的 AdamW 组，W_v 沿用主干矩阵 Muon 组，六系数及 token 调制使用 nanochat routing AdamW 组。历史实验使用各自的 manifest 和归档配方。[Chord 说明](research/connections/ngpt/CHORD.md)

## autoresearch

### 默认 goal

用户开启 NanoChat autoresearch 时，寻找**机制独立、沿用 vanilla 原有 embedding、完整 1B 验证 CE 收益达到默认 Chord 的 90%** 的单一方法。当前 8×512、seed 42 的普通 vanilla 为 `a2793a7e`（3.292653），Chord 为 `7337b20d`（3.199604）。按未舍入数据计算，目标 CE ≤ 3.2089092。只有核实达标或用户指定停止才结束 goal。单项失败、暂无任务或思路耗尽时继续选题。用户当次指定的目标、预算和停止条件优先。

### 机制筛选

1. **找方向。** 挑战一条 vanilla 基本假设，或从历史工作中找尚未在现代因果语言模型预训练中验证的机制。查直接前作，写出最简更新式、收益来源和可以证伪的配对。
2. **查两份记录。** 在[成功记录](research/INSIGHTS.md)和[失败与未验证记录](research/failure.md)中按假设找近邻，包括早停项。纸面写出两者同时启用的流程，分别关掉一项，检查另一项的输入、更新和读出能否原样恢复。再检查同等信息下是否能相互归约。只能互换或实质重复的，合并到原记录并换题。工程限制单列，纸面组合不授权实跑。
3. **判定实质差异。** 接收层重加权历史写入优先归入 AttnRes，多路残差读写和混合优先归入 mHC。只换查询、参数化、打分或局部实现不另立方向。两者能独立开关时，写清各自改变了什么，已有配对才报告实测增量。

### 训练与归档

- **对照。** 改善量 = 同 token 普通 vanilla 验证 CE − 实验验证 CE。只开待测机制，关闭 VE、smear 等增强。同卡步时比 ≤ 2.00。优先复用输入 embedding。额外查表须列用途、参数占比和同容量对照，去表版本独立达标才算完成目标。跨规模结论须有跨规模证据。组合实验仅按用户明确授权提交。
- **开训。** [STATE.md](/home/yzhong239/nanochat-experiments/STATE.md) 只记当前候选、最近对照、正交判断、在途任务和下一步。提交前查重，获授权的独立任务队列总量保持在 10 个以下。先查调度和启动错误，正式开训后按 ETA 在门槛和终点附近核验。
- **25% 门槛。** 当前第 7,750 步，253,952,000 tokens。用未舍入的同点验证 CE 比较，改善 ≥ 0.05（当前实验 CE ≤ 3.6779356122016907）即在 INSIGHTS.md 记「已过线」和 run ID，继续到 1B。改善不足立即早停。缺少可比数据时先补核验。历史记录保留当次门槛。
- **终点。** 完整同协议 1B 改善 ≥ 0.03，更新为「完整验证」，在成功页链接唯一一份详细笔记，报告验证与测试 CE、同卡开销和相对 Chord 的收益。过线、完整有效和完成 goal 分开标记。
- **失败。** 未过线、其他早停、训练失败或终点未达保留线，先停对应作业和自动化。按 run ID 在 failure.md 对应假设下合并一行，记核心思路、近邻、步骤或 tokens、配对 CE、改善量和原因。撤掉对应临时成功记录。未训练、筛查和不可比结果明确标注。成功复跑按新 run ID 单列。
- **清理。** 保留文字证据后，回退失败路线专属改动，删除独立笔记、分支及工作树、作业包和 checkpoint（含专属 staging 文件）。保留基线、成功复跑、所需消融、共享依赖及在途恢复文件。门槛早停另留[同点数据](research/quarter-stops.csv)，核实已停和本地记录后删除对应早停 W&B run。不要沿共享链接删除目标。

## 1B 实验工作流

六系数 Chord 的初速度比较见[初速度报告](research/chord-initial-velocity/REPORT.md)。旧四标量实验，以及以零初速切向 Chord（aa44a2d7）为参照的固定 μ、仅前瞻、仅球面三条六系数消融，已按 run ID 冻结在 [Legacy](research/legacy-chord-1b/REPORT.md)。六系数切向基线 aa44a2d7（零初速）、2e37a95d（h0 生成）也从此归档读取。归档保留原协议、配置、指标和曲线，活动 leaderboard 按现行研究分组。

本仓库新授权的正式训练默认从零、seed 42、1B tokens。所有新 1B 配方默认将每层 Attention 输出投影和 FFN down 投影置零。历史作业按其保存的配置恢复。packed FineWeb-Edu 下每步 32,768 tokens，共 30,518 步、1,000,013,824 tokens，warmup 和衰减使用 30,518 步日程。正式训练每满 1 小时（3,600 秒）通过 exit 85 回传 checkpoint；不足一小时完成的作业直接在结束时回传。每 500 步滚动写入本地 latest，best 单独保留。作业恢复沿用自身正式 checkpoint 和 run ID。GPU 诊断仍在同一分配内独立执行，只写本地文件。

- 正式研究只使用 W&B 的 [nanochat-1b 项目](https://wandb.ai/yibozhong657-none/nanochat-1b)。旧 nanochat 项目归档在原处。新协议的同步、分析和排名仅读取新项目。
- 一个 group 对应一个研究问题，使用稳定英文短名。一个 run 对应一个配置，名称说明架构、改动和 seed。假设、对照、变量和判据在提交前写一次，候选阶段放在 STATE.md。
- 正式入口为 `research/connections/native/chord/submit.py`。指定 `--recipe`、`--group` 和 `--baseline-run`，可用 `--name` 定制名称。基线填 `self`，实验组填写该项目基线的 run ID。新配方复用这一入口和 `scripts.connection_train`。仅在获得训练授权后提交。来自旧项目的 CE 不参与新协议对照。残差研究组用 `--recipe residual_suite --group residual-mechanisms --baseline-run self` 提交一个顺序作业。先预检六个配置，再逐条正式训练，各自保存 checkpoint 和 W&B run。
- W&B 和本地配置快照记录完整模型、训练和优化器超参数、实际参数量、数据及 tokenizer 版本、seed、GPU、Git commit 和预算。终止作业时在作业目录写入含对应 `run_id` 的 `STOPPED.json` 与原因，以区分主动终止、失败和分段恢复。
- [总表](research/RESULTS.csv)保存数值，[榜单](research/LEADERBOARD.md)按协议分榜。表中 ΔCE = 实验 CE − 同 token 基线 CE，负值表示改善。匹配数据、tokenizer、主干、输出初始化、精度、预算、学习率、主干优化器、seed 与评估口径，缺配对留空。只给完整配对排名。
- AP 定时执行 `uv run --no-project --script scripts/research_sync.py --review-ended`，生成[总览](research/OVERVIEW.md)、[看板](research/index.html)、配置和曲线。只复核新结束的结果。手写结论放在自动标记外，区分实测、解释和待验证假设。成功方法可直接用 `research/<group>/REPORT.md` 作为详细笔记，避免抄写和手工重建索引。
- 失败组在 [failure.md](research/failure.md) 在表格首列用 `<a id="idea-组名"></a>组名 run_id` 标识，同组的多个 ID 以空格分隔，原始 CSV、JSON 放 `research/archive/<group>/`，移除专题报告和图。同步保留数值，跳过已归档的专题。混合组只移除失败 run 的专属产物。授权、job/PID 和停止操作记入 home 的 RESEARCH_HISTORY.md。
