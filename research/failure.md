# NanoChat 失败与未验证记录

选题先查本页和[成功记录](INSIGHTS.md)。按问题找直接对照，分别开关两套核心操作。若只能替换对方，或在原信息下可相互归约，归入已有机制。

早停记失败。未训练、筛查、对照不匹配和配套消融分别标明。复跑独立计，旧 run 保留停止记录。原始指标见[实验总表](RESULTS.csv)和[早停表](quarter-stops.csv)。

[跨层读取](#history) · [多路残差](#routes) · [位置与方向](#state) · [原词与语境](#lexical) · [写入的可见时长](#lifetime) · [观测与约束](#constraints) · [写入次序](#order) · [跨层求解](#solver) · [通道对应](#addresses) · [前馈层何时写](#timing) · [神经元间的作用](#ffn) · [注意力与前馈](#coupling) · [前缀与局部变换](#local) · [相邻词和路径](#relations) · [注意力如何分配](#attention) · [距离与边界](#positions) · [可修改的前文](#memory) · [复现与后继](#recurrence) · [可复用的片段](#patterns) · [词元粒度](#granularity) · [输出词之间的竞争](#choice) · [标签的归属](#labels) · [未来监督](#targets) · [训练目标](#scores) · [误差归谁](#credit) · [参数更新](#optimization) · [样本与批次](#data) · [收益的归因](#evidence)

<a id="history"></a>

## 跨层读取

**把历层写入相加，会不会丢掉接收层仍需选择的来源？**　接收层若仍在按自身需要组合旧写入，更换查询、符号、键、求解器或缓存压缩方式只算变体。先固定历史，检查额外作用能否脱离这组权重。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-projected-ffn-depth-mix"></a>projected-ffn-depth-mix b81d9d2d | 停止，缺验证 | 在末层用带投影的跨层注意力读取早先的 FFN 激活。H200 同卡步时为 1.36 倍，正式作业终止，总表没有可配对的终点。 本次作业已停止。 | early-attnres　在末层 FFN 激活重读中加入 QKVO 投影。撤掉旧激活的选择，投影就失去该用途。 |
| <a id="idea-arc-interval"></a>arc-interval 270614d5 | 只做过预检 | 按残差轨迹走过的弧长选取一段写入。同卡步时达 4.04 倍，预检停止，未正式训练。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://arxiv.org/abs/2606.05014) 本次作业已停止。 | early-attnres　用弧长限制读者可选的历史区间，仍由接收者选旧写入。预检耗时超线，不能从速度判定收益。 |
| <a id="idea-coalition-read"></a>coalition-read 3d49476b | 早停失败 | 按一组来源补全两类线索的边际贡献分配跨层读取权重。25% 改善 0.04227，未达当次 0.05 门槛，早停。 [前作1](https://doi.org/10.1287/mnsc.18.5.64) [前作2](https://arxiv.org/abs/2603.18761) 7750 步，CE 3.685669，对照 3.727936。 | early-attnres　对来源集合算边际贡献只改变读取权重，取消历史值的组合后没有单独输出。 |
| <a id="idea-complementary-depth-writes"></a>complementary-depth-writes f6e77899 | 早停失败 | 用两笔写入的角色差异选择互补来源，降低重复信息的权重。25% 落后 0.00063，未达当次 0.06 门槛，早停。 [前作1](https://aclanthology.org/D19-5412/) [前作2](https://arxiv.org/abs/2603.15031) 7750 步，CE 3.728568，对照 3.727936。 | early-attnres　用联合角色差产生读权，工作对象仍是接收层要组合的旧写入。 |
| <a id="idea-contractive-reads"></a>contractive-reads 52f783e6 | 早停失败 | 限制任意来源组合的总平方增益，让已共同读取的写入留出差异方向。25% 改善 0.03783，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/html/2610.18809v1) [前作2](https://arxiv.org/abs/2512.24880) 7750 步，CE 3.690104，对照 3.727936。 | early-attnres　约束所有接收层读权的总增益，移除按来源读取就失去约束对象。 |
| <a id="idea-counterfactual-depth"></a>counterfactual-depth 9cfee3b9 | 早停失败 | 按不同的写入子集解释原词，保留同一次观测中未被解释的部分。第 6,000 步落后 0.02210，提前终止。 [前作1](https://proceedings.mlr.press/v97/oberst19a.html) [前作2](https://proceedings.neurips.cc/paper_files/paper/2021/file/e143c01e314f7b950daca31188cb5d0f-Paper.pdf) 196608000 tokens，CE 3.784340，对照 3.762243，改善 -0.022096。 | early-attnres　共享噪声决定两种解释的耦合，实际读数仍为原词加各层旧写入乘后验权重差。脱离带符号的历史读取后，耦合没有独立输出。 |
| <a id="idea-defeasible-writes"></a>defeasible-writes 0cdcff3a | 早停失败 | 允许新写入否决先前的否决，使更早的证据恢复作用。25% 改善 0.01318，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2605.18855) 7750 步，CE 3.714754，对照 3.727936。 | early-attnres　否决可以被后来的否决撤销，最终作用仍是为接收者选择各历史来源。 |
| <a id="idea-depth-agreement"></a>depth-agreement 310ee0db | 早停失败 | 用联合二元分布决定各层写入能否互相支持、一起被采用。25% 改善 0.04832，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://arxiv.org/abs/2606.31859) 7750 步，CE 3.679616，对照 3.727936。 | early-attnres　以联合二元分布推断采纳概率，边缘概率继续作为旧写入的读权。 |
| <a id="idea-depth-coalescence"></a>depth-coalescence 78b40d28 | 早停失败 | 根据内容把历史写入压缩到三个可合并的来源组。25% 改善 0.02413，未达当次 0.03 门槛，早停。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://arxiv.org/abs/2606.06564) 7750 步，CE 3.703809，对照 3.727936。 | early-attnres　历史来源先压为三个组再读。组数限制了可选集合，主要操作仍是跨深度加权。 |
| <a id="idea-depth-expectile"></a>depth-expectile 418cfc75 | 早停失败 | 让模型逐词决定高估与低估某特征的相对代价，再读取不对称均值。25% 改善 0.02487，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2610.37450) 7750 步，CE 3.703070，对照 3.727936。 | early-attnres　固定不对称损失的活跃集后，分通道期望分位数是历史来源的加权均值。 |
| <a id="idea-depth-extension"></a>depth-extension 96eb4eeb | 早停失败 | 从已有写入的函数值延拓出下层读数，使重复观测不改变结果。25% 落后 0.02773，未达当次 0.05 门槛，早停。 [前作1](https://proceedings.mlr.press/v40/Kyng15.html) [前作2](https://arxiv.org/pdf/1903.04873#page=9) 7750 步，CE 3.755667，对照 3.727936。 | early-attnres　由距离和函数值决定哪些来源构成延拓读数。接收者仍组合过去的提议，重复点约束保留为差异。 |
| <a id="idea-depth-innovation-basis"></a>depth-innovation-basis 2b1c3bfd | 早停失败 | 逐笔消除已出现的方向，让后层直接选择正交基上的坐标。25% 改善 0.03423，未达当次 0.06 门槛，早停。 [前作1](https://doi.org/10.1002/nla.1839) [前作2](https://arxiv.org/abs/2505.11881) 7750 步，CE 3.693705，对照 3.727936。 | early-attnres　历史向量的正交化改写所用基底，接收者选坐标依旧决定各旧写入的组合。 |
| <a id="idea-depth-interference"></a>depth-interference 4d935f64 | 早停失败 | 保留跨层来源的带符号振幅，让读权相同的历史仍有不同的后续相互作用。25% 落后 0.07976，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://arxiv.org/abs/2604.02309) 7750 步，CE 3.807698，对照 3.727936。 | early-attnres　隐振幅能影响下一次读权，不能等同无状态打分。最终仍按历史来源取值，作为有状态变体。 |
| <a id="idea-depth-read-budget"></a>depth-read-budget 1fe02b23 | 早停失败 | 固定每笔写入的跨层读取总额，让当前使用量影响后续可用量。25% 改善 0.03131，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://arxiv.org/abs/2410.17980) 7750 步，CE 3.696625，对照 3.727936。 | early-attnres　给历史消息的接收权重设总预算。额度跨读者耦合，仍与历史读取共用同一组系数。 |
| <a id="idea-depth-ring"></a>depth-ring ac4c4856 | 早停失败 | 用邻层间的相对偏好在环上求稳态分布，决定各写入的读权。25% 改善 0.04341，未达当次 0.05 门槛，早停。 [前作1](https://doi.org/10.1021/j150544a010) [前作2](https://aclanthology.org/Q18-1005/) 7750 步，CE 3.684525，对照 3.727936。 | early-attnres　用环上稳态分布代替直接打分，没有改变接收者对来源的加权读出。 |
| <a id="idea-ellipsoidal-depth-read"></a>ellipsoidal-depth-read 7b09c033 | 早停失败 | 在统一平方和预算内微调历史写入的系数，让读者看到曾互相抵消的方向。25% 落后 0.01330，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) 7750 步，CE 3.741237，对照 3.727936。 | early-attnres　给接收者调整各来源系数设椭球预算。去掉跨层选择后预算没有独立作用。 |
| <a id="idea-exclusive-depth"></a>exclusive-depth 975033b0 | 早停失败 | 在接收层间分配每笔写入，当前层取走的部分留不到下一层。25% 改善 0.03562，未达当次 0.05 门槛，早停。 [前作1](https://doi.org/10.1007/BF01877590) [前作2](https://arxiv.org/abs/1702.00887) 7750 步，CE 3.692317，对照 3.727936。 | early-attnres　一笔只能用一次并对分配路径求平均，是跨层读总额约束下的另一种分配规则。 |
| <a id="idea-ffn-depth-mix"></a>ffn-depth-mix 81ac1b10 | 早停失败 | 让末层下投影直接混合该词在各层的 FFN 激活。25% 落后 0.00148，未达当次 0.06 门槛，早停。 7750 步，CE 3.729420，对照 3.727936。 | early-attnres　历史来源变为各层 FFN 激活，接收者是末层下降投影。改变值空间不改变按层重读。 |
| <a id="idea-forecast-depth"></a>forecast-depth 7249f7e2 | 早停失败 | 按各层此前预测后继词特征的表现选择当前应读的层。25% 改善 0.04195，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2108.05036) [前作2](https://arxiv.org/abs/2603.15031) 7750 步，CE 3.685986，对照 3.727936。 | early-attnres　用先前预测表现确定历史来源权重，地址证据变化，接收层仍做加权读取。 |
| <a id="idea-forecast-subsets"></a>forecast-subsets 53a18d04 | 早停失败 | 枚举旧写入子集，保留能重现输出头主方向预测的组合。25% 改善 0.04125，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/html/2611.39477v1#S4.SS2) [前作2](https://arxiv.org/abs/2406.16254) 7750 步，CE 3.686682，对照 3.727936。 | early-attnres　子集选择由输出主方向上的拟合质量决定，读取仍是旧写入的组合。 |
| <a id="idea-future-read-interference"></a>future-read-interference 09f163ec | 早停失败 | 按未来读者的地址调整写入，限制对其他读者预期输入的连带影响。25% 改善 0.00239，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2601.00417) [前作2](https://arxiv.org/abs/2603.15031) 7750 步，CE 3.725548，对照 3.727936。 | observation-residual　预先计算未来地址，按其他读者会受到的干扰修正本次写入。只拟合当前观测不用未来读者地址。 |
| <a id="idea-latent-write-paths"></a>latent-write-paths 8d40ed53 | 早停失败 | 用隐状态路径联合推断各次写入是否仍有效，允许后层改变早先判断。25% 改善 0.03761，未达当次 0.06 门槛，早停。 [前作1](https://proceedings.neurips.cc/paper_files/paper/2020/hash/1325cdae3b6f0f91a1b629307bf2d498-Abstract.html) [前作2](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) 7750 步，CE 3.690330，对照 3.727936。 | early-attnres　隐状态路径给出每笔历史写入的采纳边缘概率，所有路径共享相同旧值，读者据此加权。 |
| <a id="idea-phase-memory"></a>phase-memory d8fccf3a | 早停失败 | 给写入绑定相位后叠加，在接收层按相位解码。25% 落后 0.00503，未达当次 0.06 门槛，早停。 [前作1](https://proceedings.mlr.press/v48/danihelka16.html) [前作2](https://proceedings.mlr.press/v202/alam23a.html) 7750 步，CE 3.732961，对照 3.727936。 | early-attnres　复数相位的绑定与解码展开为按地址差选择历史的线性注意力，压缩存储不改变读者对各来源调权。 |
| <a id="idea-reciprocal-depth"></a>reciprocal-depth f0ef6607 | 早停失败 | 要求调换查询与测量方向后内积变化相等，使跨层读写满足互易性。25% 落后 0.02555，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/html/2506.22696v1) [前作2](https://arxiv.org/abs/2610.18809) 7750 步，CE 3.753490，对照 3.727936。 | observation-residual　储存支持查询互换的对称算子，约束交换后的内积。普通方向观测没有这项对偶要求。 |
| <a id="idea-residual-bracketing"></a>residual-bracketing 601e5b04 | 早停失败 | 保留写入次序，让不同的树形分组产生不同读数。25% 改善 0.00401，未达当次 0.05 门槛，早停。 [前作1](https://aclanthology.org/N19-1116/) [前作2](https://arxiv.org/abs/2506.10918) 7750 步，CE 3.723922，对照 3.727936。 | early-attnres　以树形括号组合历史，展开父子增益仍给各叶写入分配不同读权。分组次序决定权重。 |
| <a id="idea-residual-tournament"></a>residual-tournament 0d226818 | 早停失败 | 通过多轮两两竞争为旧写入分配读权，允许出现循环优势。25% 改善 0.01694，未达当次 0.05 门槛，早停。 [前作1](https://doi.org/10.1070/SM1993v076n02ABEH003423) [前作2](https://arxiv.org/abs/0902.4207) 7750 步，CE 3.710999，对照 3.727936。 | early-attnres　循环胜负决定历史来源的读出比例，仍需按接收层选择此前写入。 |
| <a id="idea-storkey-depth"></a>storkey-depth 4253956b | 早停失败 | 用同一词的跨层联想记忆加强同次出现的特征，写入时扣除间接联系。25% 改善 0.01383，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/html/2506.22696v1) [前作2](https://arxiv.org/html/2610.18809v1) 7750 步，CE 3.714105，对照 3.727936。 | reciprocal-depth　扣除间接关联后写入联想记忆。即使在对称矩阵约束下也可以关闭扣除步骤，保留相互影响的区别。 |
| <a id="idea-write-deconvolution"></a>write-deconvolution c363acc9 | 早停失败 | 联合解码相邻层的重复贡献，按后续证据估计回声符号。25% 改善 0.03544，未达当次 0.05 门槛，早停。 [前作1](https://proceedings.mlr.press/v162/chen22t.html) [前作2](https://arxiv.org/html/2610.18809v1#S3.SS2) 7750 步，CE 3.692499，对照 3.727936。 | early-attnres　按相邻回声系数逆滤波并重读已有写入，固定系数后是历史的带符号线性组合。 |
| <a id="idea-ffn-depth-learned-query"></a>ffn-depth-learned-query 60d0ce3f | 未见优势 | 让最后一层通过共享查询选择浅层 FFN 的激活。1B 验证 CE 高 0.00354，没有观察到改善。 1000013824 tokens，CE 3.296190，对照 3.292653，改善 -0.003537。 | early-attnres　共享查询把 FFN 中间激活当历史值。去掉层间选择后，查询没有独立用途。 |
| <a id="idea-early-archive-retired-20261101-dfwr"></a>early-archive-retired-20261101-dfwr | 早期研究与议题 | 让每个位置沿深度在线更新小型 SwiGLU，用函数读出替代残差加法。秩 32 的正式作业在开训前取消，未取得质量对照。 [前作1](https://arxiv.org/abs/2610.18809) | early-attnres　用历次写入在线改变非线性函数参数。要与线性历史读取区分，需检验同一历史的非线性查询响应。 |
| <a id="idea-question-depth-reuse"></a>question-depth-reuse | 早期研究与议题 | 允许后层直接选择早先表示，检验普通残差加法对复用信息的影响。跨层注意力已有先例，加法本身不能证明信息必然丢失。 [前作1](https://arxiv.org/abs/2502.06785) [前作2](https://arxiv.org/abs/2603.15031) | early-attnres　具体可执行操作是直接选择早先层表示，后由跨层注意力专题覆盖。 |
| <a id="idea-depth-causal-closure"></a>depth-causal-closure | 未训练 | 读取一笔写入时沿最强依赖路径同时取回相关旧写入。无信息的随机打分也会系统性偏向浅层，故排除。 [前作1](https://doi.org/10.1016/S0020-0255(71) [前作2](https://arxiv.org/abs/2606.09951) | early-attnres　保留按层读取历史写入，把直连分数提高到所有依赖路径的最大瓶颈值。与可推翻旧依赖的规则相反，十四个中间点时无信息的平均读权已从 0.50 增至 0.85。 |
| <a id="idea-depth-circulation"></a>depth-circulation | 未训练 | 把不同层的写入累积在三角形的边上，按边权拟合节点差。读数只沿三条边的和改变，一个标量门就能复现，故排除。 [前作1](https://arxiv.org/abs/0811.1067) | early-attnres　三条边轮流累积写入，读者改变各边的拟合权重。三角图的解严格等于一条边减去环流总和乘标量门，环流为零时所有读者一致，图结构缺少独立作用。 |
| <a id="idea-depth-hull"></a>depth-hull | 未训练 | 把历次提议状态组成凸包，让每层读取最接近目标的点。重复提议不改结果的约束与零初始化处的可学习性冲突，故排除。 [前作1](https://proceedings.mlr.press/v80/niculae18a.html) [前作2](https://arxiv.org/abs/2602.13804) | early-attnres　投到旧提议的凸包后仍是按接收者选择历史的凸组合。重复顶点不改变前向，零写入重合时复制不变与对称可微的要求冲突。 |
| <a id="idea-depth-records"></a>depth-records | 未训练 | 按随机优先级删除末尾较弱的旧写入，再读幸存写入的期望和。保留条件与本地已测随机树的祖先关系相同，不另立项。 | early-attnres　用随机优先级弹出连续较弱的末端写入。保留概率就是旧随机树最右链的祖先概率，改为逐项求和只替换读出，未形成独立的撤销规则。 |
| <a id="idea-levinson-synthesis"></a>levinson-synthesis | 未训练 | 按跨层间隔递推共享的偏相关系数，用历次新信息合成残差更新。标量验证通过，但早期误差会反复进入后层，暂缓。 [前作1](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) [前作2](https://arxiv.org/abs/2609.02672) | early-attnres　固定偏相关后仍按深度对旧写入作带符号的三角加权。多阶暂存使同一间隔的系数相关相等，替成原始延迟写入可打破该约束，两者在零系数附近一阶相同。 |
| <a id="idea-linear-dependency-replay"></a>linear-dependency-replay | 未训练 | 让旧写入引用共享变量，变量变化时按线性关系重算历史贡献。维护一个矩阵和偏置即可复现全部读数与梯度，故排除。 [前作1](https://doi.org/10.1145/2166.357218) [前作2](https://proceedings.mlr.press/v267/wu25j.html) | early-attnres　线性重算旧表达式等价于累加常量项和外积矩阵，再按当前变量收缩。逐项重放与压缩读出的实数梯度也相同，输入相关键未改变矩阵读写。 |
| <a id="idea-phase-binding"></a>phase-binding | 未训练 | 用两组不同旋转把写入累加到两份记忆，读取时靠相位匹配提取消息。核心与本地已测相位记忆相同，不再训练。 [前作1](https://proceedings.mlr.press/v48/danihelka16.html) [前作2](https://arxiv.org/abs/2609.02672) | early-attnres　两份写入各自按相位旋转并累加，读取时仍靠相消筛出旧消息。固定相位、只令两套旋转平面相同可辨别新增作用，未另做实验。 |
| <a id="idea-prediction-moments"></a>prediction-moments | 未训练 | 调整各层读取权重，让平均写入在词表主轴上的投影接近目标。MoTA已在下一词预训练中使用同一软矩匹配目标，故排除。 [前作1](https://arxiv.org/html/2611.39477v1#S4.SS2) [前作2](https://arxiv.org/html/2611.39477v1#S4.SS3) | early-attnres　以词表头四个主轴给历史写入定位，求解后仍是动态查询的深度加权。MoTA 取均匀先验即得相同目标，原文用一步阻尼牛顿更新。 |
| <a id="idea-prefix-planned-depth"></a>prefix-planned-depth | 未训练 | 用前一词的浅层状态一次确定当前词全部跨层读取权重。DAGFormer已实现整张连接图的预测，仅前移控制位置不再立项。 [前作1](https://proceedings.mlr.press/v267/xiao25d.html) [前作2](https://arxiv.org/abs/2603.15031) | early-attnres　由前一位置预定本词整张深度加权图。给定系数后用三角变换即可改写为 DAGFormer 的有符号层混合，仅前移控制源未给出新连接类型。 |
| <a id="idea-preserved-depth-reads"></a>preserved-depth-reads | 未训练 | 限制新写入只能使用旧查询张成空间以外的方向，保持所有旧读数。这是已有深度最小二乘记忆的极限情形，数值代价更高，故排除。 [前作1](https://arxiv.org/html/2610.18809v1) | early-attnres　把新键投到旧键空间的正交补，精确保留旧读数。键独立时等于 Depth Memory 的零正则最小二乘极限，键近共线时修正可任意大。 |
| <a id="idea-secant-metric"></a>secant-metric | 未训练 | 用注意力与 FFN 配成割线条件，更新各层可查询的正定矩阵。归约为协方差更新和历史写入加权重读，与已有机制过近，排除。 [前作1](https://arxiv.org/abs/2609.07816) [前作2](https://arxiv.org/abs/2610.18809) | early-attnres　按每块注意力和前馈输出配成割线更新正定矩阵。可见部分恰是标量观测加秩一噪声的协方差更新，读者仍按自身查询加权重读旧写入。 |
| <a id="idea-attnres-ellipsoid-coefficient-projection"></a>attnres-ellipsoid-coefficient-projection | 筛查／诊断 | 用两条写入投影近似 AttnRes 的跨层权重。即使投影可参考原路由，验证 CE 仍上升 4.184551，近似失效。 | ellipsoidal-depth-read　检查两笔写入上的椭球系数能否近似旧读数，不另计一种已训读法。 |
| <a id="idea-attnres-frozen-source-score-profiles"></a>attnres-frozen-source-score-profiles | 筛查／诊断 | 给每笔写入保留一个动态分数和一套离散的读者偏好。64 类仅保留 AttnRes 优势的 81.6%，未达近似标准。 [前作1](https://arxiv.org/abs/2407.12820) [前作2](https://arxiv.org/abs/2603.15031) | early-attnres　固定来源分数并测试有限套读取模式，属于历史权重压缩证据。 |
| <a id="idea-attnres-frozen-source-score-rank"></a>attnres-frozen-source-score-rank | 筛查／诊断 | 按来源提取 AttnRes 各读者分数的主成分。前两维保留 49.0% 的优势，前四维保留 78.2%，均未达标。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://arxiv.org/abs/2607.09694) | attnres-frozen-source-score-profiles　估计分数矩阵的秩，保留为来源压缩的维数依据。 |
| <a id="idea-attnres-future-read-eviction"></a>attnres-future-read-eviction | 筛查／诊断 | 按删除写入对后层读数的影响淘汰旧写入。四槽方案比完整 AttnRes 高 0.191867 CE，六槽仍高 0.019096。 [前作1](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract.html) [前作2](https://arxiv.org/abs/2603.15031) | writer-expiry　从接收层删除历史值来测可淘汰性，非写入者新学到的寿命分配。 |
| <a id="idea-attnres-prospective-address-predictability"></a>attnres-prospective-address-predictability | 筛查／诊断 | 用词身份预估 AttnRes 后续读数的四维子空间。保留原收益的 91.1%，达到近似标准，加入语境仅增至 93.0%。 | attnres-prospective-read-rank　用词身份估计后续读取地址，检验历史选择的可预测性。 |
| <a id="idea-attnres-prospective-read-rank"></a>attnres-prospective-read-rank | 筛查／诊断 | 用四个代表性读者压缩 AttnRes 的后续读数。保留对 vanilla 优势的 94.0%，支持按读数压缩。 [前作1](https://arxiv.org/abs/2610.06927) [前作2](https://arxiv.org/abs/2406.09519) | early-attnres　压缩历史读者数量，测量原读数的恢复程度。 |
| <a id="idea-attnres-word-conditioned-receiver-profiles"></a>attnres-word-conditioned-receiver-profiles | 筛查／诊断 | 按当前词身份复用 AttnRes 的平均读者偏好。比同频错词降低 0.050516 CE，但仍比全维高 0.027397，未达标。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://aclanthology.org/D19-1006/) | attnres-prospective-address-predictability　复用词条件的接收者模式，归入同一历史读取证据。 |
| <a id="idea-channel-marginal-screen"></a>channel-marginal-screen | 筛查／诊断 | 用层均值或位置均值替换 Source Channel 的动态边际反馈。验证 CE 分别升高 0.222508 和 0.149159，静态校准不足。 | source-channel　按层或位置替换用途边际量，检验来源读取的必要成分。 |
| <a id="idea-depth-array"></a>depth-array | 筛查／诊断 | 用前文各层写入的二阶矩校正 AttnRes 的当前读数。验证 CE 上升 0.003620，真实前文未胜过其他行同位置的统计量。 [前作1](https://arxiv.org/html/2610.18809v1#S3.SS2) [前作2](https://arxiv.org/abs/2611.23896) | early-attnres　引入前文二阶矩后仍只改接收层的跨层读权，关掉历史选择便没有独立读出。真实前文与错配前文对照未支持这项附加信息。 |
| <a id="idea-depth-writer-corroboration-screen"></a>depth-writer-corroboration-screen | 筛查／诊断 | 裁剪缺少其他层佐证的单组极端写入。选出的强度为零，固定半强度使 CE 从 3.292715 升至 3.412117。 [前作1](https://arxiv.org/abs/2409.19606) [前作2](https://arxiv.org/abs/2603.15031) | early-attnres　由其他层的佐证决定裁剪哪些旧写入，是历史贡献加权的一种约束。 |
| <a id="idea-nonlinear-witness"></a>nonlinear-witness | 筛查／诊断 | 扣除其余层可线性复制的分量，检测跨层非线性信号。vanilla 的相对剩余评分为 0.1691，去掉末次读取仅 0.0723，后续损失检验未过。 [前作1](https://arxiv.org/abs/2005.01597) [前作2](https://arxiv.org/abs/2606.11722) | witness-direction-screen　检查历史读数在线性可复制空间外的剩余，作为按剩余分量选源的依据。 |
| <a id="idea-observed-depth-forecast-screen"></a>observed-depth-forecast-screen | 筛查／诊断 | 按已揭晓后继的预测表现调整各层混合权重。独立选择保留末层，精确历史在固定浅层先验下使 CE 升至 4.402168。 [前作1](https://arxiv.org/abs/2404.16710) | forecast-depth　在冻结模型中重放按已揭晓后继选择历史层的候选，归入同一选源问题。 |
| <a id="idea-operator-error-path-screen"></a>operator-error-path-screen | 筛查／诊断 | 分别替换 operator-probe 前十四次和末两次读数，再分离旧七笔合成和最新系数。末两读单换最新系数 CE 升 0.26484，单换旧七笔升 0.02096，优先研究最新写入强度。 | operator-probe　跟踪读数误差沿后续层传播，保留为算子读取的消融。 |
| <a id="idea-operator-final-scalar-screen"></a>operator-final-scalar-screen | 筛查／诊断 | 拆解末块对历史标量与当前向量内积的依赖。所属跨层重读方向已收束，仅留计划，未提交。 | operator-probe　拆出末层标量与当前状态的内积，检验历史来源可简化程度。 |
| <a id="idea-operator-local-read"></a>operator-local-read | 筛查／诊断 | 训练片拟合跨层读取系数，验证时只看当前一笔写入，不再给出原读数。自由线性拟合的读数误差仅 1.82%，完整替换 CE 却从 3.21491 升到 3.58589。五种替换都未通过。 [前作1](https://arxiv.org/html/2611.02436v1#S5.SS1) [前作2](https://arxiv.org/html/2606.07980v1) | operator-probe　用局部拟合替代跨层系数，检查相似读数能否保持原 CE。 |
| <a id="idea-operator-read-sign"></a>operator-read-sign | 筛查／诊断 | 用原有写入重建 operator-probe 的读数，比较全非负和每对层预先固定符号。自由重算 CE 3.21492，全非负为 9.08792，固定符号为 3.22338，消除前一约束所致损失的 99.86%。 [前作1](https://arxiv.org/abs/2603.15031) [前作2](https://arxiv.org/abs/2610.18809) | operator-probe　替换历史来源符号检验带符号重读的作用。 |
| <a id="idea-terminal-write-readout"></a>terminal-write-readout | 筛查／诊断 | 用固定的逐层逐通道系数在末端重读 17 笔写入。留出验证无改善，合并样本上该读法的 CE 改善上界为 0.029762。 [前作1](https://arxiv.org/abs/2303.08112) [前作2](https://arxiv.org/abs/2402.02622) | early-attnres　把接收者限制到末端，按层和通道固定增益。结构仍依赖分别取得每个来源。 |
| <a id="idea-witness-direction-screen"></a>witness-direction-screen | 筛查／诊断 | 按非线性剩余得分调整末次读出时八笔写入的权重。vanilla 的 CE 升高 0.000238，未同时胜过原生、反向和线性对照。 | nonlinear-witness　检验用非线性余量给历史写入调权是否超过线性对照，作为同一选源证据。 |
| <a id="idea-depth-slope-values"></a>depth-slope-values | 组合结果 | 让注意力的值包含来源位置随深度变化的斜率。1B 改善 0.04168，未达 Chord 量级。 [前作1](https://arxiv.org/html/2610.18809v1) [前作2](https://arxiv.org/abs/2608.01075) | depth-regression　把同一深度斜率另送往跨词 V 路径。与父模型可对照，作为历史回归的值路径扩展。 |
| <a id="idea-lexical-depth-observation"></a>lexical-depth-observation | 组合结果 | 让新增的词元观测同时校正深度回归的截距和斜率。1B 改善 0.06364，包含额外词表容量，不能单独归给回归。 [前作1](https://arxiv.org/html/2610.18809v1) [前作2](https://doi.org/10.1214/aoms/1177729893) | depth-regression　在深度斜率读取中加入新词表观测，同时改变截距与斜率。需同容量 VE 对照，不能按去表收益计入。 |
| depth-changepoint b2a32f4b | 早停失败 | vanilla-depth-changepoint-s42-1b。第 7750 步改善 0.05943，未达当次 0.06。 7750 步，CE 3.668503，对照 3.727936。 | 只记本次停止，其他配置单独判断。 |

<a id="routes"></a>

## 多路残差

**同一条残差流是否必须同时服务于寻址和内容传递？**　区分多条持久状态之间的读写路由与分支内部的分工。稀疏化、正交化、改守恒条件都可能只是在换混合矩阵。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-winding-current"></a>winding-current 9e5549ee | 已撤回 | 将通道的三条边记为累计流量，扣留和转移可展开为三路状态的稀疏混合。与 mHC 多流路由接近，预检前撤回，零训练步。 [前作1](https://arxiv.org/abs/2512.24880) [前作2](https://arxiv.org/abs/2609.05309) | residual-mechanisms　虽能记录存量复原后的循环量，展开每步仍是三路状态的稀疏行随机混合加新写入。与 mHC 的双随机约束不同，预检前已撤回，零训练步。 |
| <a id="idea-depth-stack"></a>depth-stack 7ad96fdc | 早停失败 | 让子层挂起当前状态处理局部任务，再返回先前状态。25% 改善 0.04463，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1503.01007) [前作2](https://proceedings.neurips.cc/paper_files/paper/2015/hash/b9d487a30398d42ecff55c228ed5652b-Abstract.html) 7750 步，CE 3.683304，对照 3.727936。 | residual-mechanisms　多槽状态由压栈、弹栈和保持动作路由。限定邻槽转移仍靠持久槽间搬运。 |
| <a id="idea-ffn-population-contrast"></a>ffn-population-contrast 37e99497 | 早停失败 | 把 FFN 总活性能解释的部分保留给值通路，本地只写递归回归残差。25% 改善 0.00064，未达当次 0.05 门槛，早停。 [前作1](https://doi.org/10.1111/j.2517-6161.1975.tb01532.x) [前作2](https://arxiv.org/abs/2506.05233) 7750 步，CE 3.727292，对照 3.727936。 | routing-content-separation　FFN 的群体公共分量与余项分别供内容和本地计算，核心仍是拆分消息的寻址与值用途。 |
| <a id="idea-routing-content-separation"></a>routing-content-separation 5aa809e3 a2ea500c | 早停失败 | 分别维护生成查询与键的寻址流，以及提供值、FFN 和词表输入的内容流。第 23,000 步按报告同点比较落后 0.00670，提前终止。 | attention-induced-ffn　单独维护寻址和内容状态。两者用途固定，需另行证明是否能化为一般多流混合，暂保留边界。 |
| <a id="idea-conservative-residual"></a>conservative-residual 4c210b15 | 训练失败 | 每层只在成对通道间重新分配非负量，强制总量守恒。最后验证落后约 0.143，第 6,319 步出现非有限值，训练失败。 [前作1](https://proceedings.mlr.press/v139/hoedt21a.html) [前作2](https://arxiv.org/abs/2512.24880) 204800000 tokens，CE 3.887766，对照 3.744918，改善 -0.142847。 | residual-mechanisms　正负池之间的通道配对转移改变多路状态的混合约束。固定总量不产生独立于路由的操作。 |
| <a id="idea-early-archive-retired-20261101-channel-partition"></a>early-archive-retired-20261101-channel-partition | 早期研究与议题 | 把词表分成四组，让各组拼接四流的对应通道，并另测加宽读出。两项旧训练分别在第 16794 和 9500 步留档，均提前停止。 | residual-mechanisms　把对四流的选择固定到各词表分区，在多路读出内部改变通道分工。 |
| <a id="idea-early-archive-retired-gates-20261107-gated-hc"></a>early-archive-retired-gates-20261107-gated-hc | 早期研究与议题 | 用同一通道的四流数值生成 SiLU 门，先调节各流再混合。早期版本通过 25 项检查和 128 步恢复测试，后续已撤下动态门。 | residual-mechanisms　四流的 SiLU 门作用于混合之前，移除多流路由即失去控制对象。 |
| <a id="idea-early-channel-mixing"></a>early-channel-mixing | 早期研究与议题 | 由各通道的四流状态独立产生带正负号的混合矩阵，省去双随机归一化。旧协议约 5.12B 词元时验证 CE 比原 mHC 低 0.0314。 | residual-mechanisms　从共享路由变成每通道矩阵并放开符号，仍在多路残差之间读写。 |
| <a id="idea-early-compact-routing"></a>early-compact-routing | 早期研究与议题 | 只投影四流读写所需的八个系数，省去补零计算。旧 Stream MLP 整步耗时下降 2.10%，逐通道混合尚缺同等测量。 | residual-mechanisms　只省去混合系数投影的补零计算，数学读写对象不变。 |
| <a id="idea-early-depth"></a>early-depth | 早期研究与议题 | 冻结三种完成旧 10B 训练的八层模型，逐层跳过计算分支。三者都依赖后半层，mHC 较普通模型更依赖末两层，较少依赖首层。 [前作1](https://arxiv.org/html/2505.13898v3) [前作2](https://proceedings.mlr.press/v306/liu26bt.html) | residual-mechanisms　逐层跳过分支用于检查原模型依赖，不提供新的训练更新。 |
| <a id="idea-early-hc-channel-diagnostic"></a>early-hc-channel-diagnostic | 早期研究与议题 | 冻结两种无双随机约束的 HC，替换或打乱混合路径的通道缩放。旧模型依赖具体通道分配，只有半数位置的有效秩提高。 | residual-mechanisms　打乱混合通道检验已训练的 HC 是否使用通道分派，作为多流路由证据。 |
| <a id="idea-early-profile"></a>early-profile | 早期研究与议题 | 逐个分析 mHC 的连接投影、双随机归一化与混合内核耗时。旧实现的投影反传每步占 42.55 毫秒，约占新增内核时间的 62%。 [前作1](https://arxiv.org/html/2512.24880v2#S4.SS3) [前作2](https://arxiv.org/html/2512.24880v2#A1.T5) | residual-mechanisms　分析 mHC 投影、归一化和混合的耗时，未提出另一组信息通路。 |
| <a id="idea-early-torch-projection"></a>early-torch-projection | 早期研究与议题 | 保持 mHC 数学定义不变，用原生和编译后的 PyTorch 替换连接投影。旧同卡测量中编译版比官方版缩短 14.96% 步时，额外预留 4.36 GiB 显存。 | residual-mechanisms　用原生或编译算子替换同一连接投影，不改变混合规则。 |
| <a id="idea-extrinsic-depth-messages"></a>extrinsic-depth-messages | 未训练 | 让注意力与前馈层分别累加写入，每次只读取另一方的历史。两路更新与已有可逆加法耦合逐层等价，故排除。 [前作1](https://doi.org/10.1109/ICC.1993.397441) [前作2](https://arxiv.org/pdf/2001.04451) | Reformer　注意力和前馈各自累积写入，只读对方的历史。把原词向量分别加到两路状态，逐层递推即为 Reformer 的可逆加法耦合，端点读法可以完全配平。 |
| <a id="idea-lexical-waveguide"></a>lexical-waveguide | 未训练 | 让输入词决定特征向两个方向传播时的旋转方式。固定平移会隔开奇偶通道，尚无真实数据支持这种连接，暂缓。 [前作1](https://arxiv.org/abs/1207.7283) [前作2](https://arxiv.org/abs/2508.12787) | residual-mechanisms　用原词确定两条旧状态的正交混合，再沿通道环反向平移。去掉平移仍保留双流读写，保留平移则单通道脉冲在奇数步无法回到原通道。 |
| <a id="idea-token-polar"></a>token-polar | 未训练 | 把隐藏向量分成几行，用极分解使每次更新后的行彼此正交。多行时仍在对长期保留的各行做动态混合，单行时退化为球面归一化，排除。 [前作1](https://arxiv.org/abs/2611.00593) | residual-mechanisms　把各行和本次写入一起左乘由行内积决定的逆平方根，仍在混合多条长期保留的向量。系数可负且不受双随机约束，单行退化为球面归一化。 |

<a id="state"></a>

## 位置与方向

**仅靠当前位置，能否知道下一笔写入应该沿哪里走？**　保持位置相同只改速度，或保留两根轴的内积只改转角。初速度与系数变化并入 Chord。同一组状态上的旋转写回优先作一族检查。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-uniform-flow"></a>uniform-flow c3bc7959 | 25% 早停 | 将每个分支的写入均摊到含当前步的全部剩余步，两个状态，速度从零开始。第 7,750 步验证 CE 3.795728，vanilla 3.727936，高 0.067793，未达到严格降低的要求。同卡步时比 1.019。[曲线](archive/uniform-flow/curves.csv) | 与方向拆分的选择性延期相比，这里将整个写入按剩余步数均分，等价于单位动量配合变步长。 |
| <a id="idea-direction-split"></a>direction-split 5c39afd0 | 25% 早停 | 按新写入与剩余位移的对齐程度分摊写入，保留最终位移和。第 7,750 步验证 CE 3.740130，vanilla 3.727936，高 0.012195，未达到严格降低的要求。同卡步时比 1.031。[曲线](archive/direction-split/curves.csv) | Token MeanFlow 根据 h 预测标量门，这里用写入结果决定延期方向。 |
| <a id="idea-mean-flow"></a>mean-flow 9d8279b9 | 用户提前停止 | 15 个 token 门把 f 分成即时写入和均摊到剩余子层的速度。第 7,250 步验证 CE 3.735011，vanilla 3.730597，高 0.004414。最后记录 7,280 步，未到 25% 判定点。[曲线](archive/mean-flow/curves.csv) | Endpoint Flow 学逐层推进比例，这里根据归一化 h 选取每个词的即时写入量。 |
| <a id="idea-endpoint-flow"></a>endpoint-flow 9606fbf2 | 用户主动停止 | 每个子层更新归一化终点，当前位置按剩余深度推进。第 6,000 步验证 CE 3.784164，对照 3.762243，高 0.021921。末次日志为第 6,060 步。[曲线](archive/endpoint-flow/curves.csv) | Chord 记录切向速度，Endpoint Flow 记录终点并学习每层推进比例。 |
| <a id="idea-frame-expiry-promotion"></a>frame-expiry-promotion 0f434e96 | 只做过预检 | 让后来的证据决定哪些临时消息应转为长期状态。H100 同卡步时增加 23.1%，超过当时 15% 上限，只做了预检。 [前作1](https://arxiv.org/abs/2601.00417) | writer-expiry　先给临时份额留队，再决定是否转入双轴永久状态。改变的是两部分的交接规则。 |
| <a id="idea-residual-double-bracket"></a>residual-double-bracket 4d7bb903 | 已撤回 | 用双交换子抑制旧状态与当前写入不相容的分量。已按用户要求在排队时撤回，未做 GPU 预检，正式 0 步。 [前作1](https://arxiv.org/abs/2601.20925) [前作2](https://aclanthology.org/2024.naacl-long.116/) | relation-products　只看旧状态与一笔新输出，通过双交换子改变不相容分量。与跨层关系乘积在可见历史和交换对称性上不同。 |
| <a id="idea-cotangent-shear"></a>cotangent-shear 714191e6 | 早停失败 | 特征按线性变换更新，判别方向同步做逆转置变换，保持内积。第 2,750 步落后 0.24531，提前终止。 [前作1](https://arxiv.org/pdf/2512.02056#page=5) [前作2](https://arxiv.org/abs/2304.14802) 90112000 tokens，CE 4.139953，对照 3.894640，改善 -0.245313。 | frame-transport　伴随向量用逆转置随状态更新，保留对偶配对。两根正交轴共同旋转只涵盖等距特例，几何动机重叠。 |
| <a id="idea-depth-lstm"></a>depth-lstm dbeffeb7 | 早停失败 | 用沿深度运行的 LSTM 分开控制记忆的保留、写入和公开。25% 改善 0.03141，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2007.06257) [前作2](https://aclanthology.org/2024.lrec-main.1231.pdf) 7750 步，CE 3.696528，对照 3.727936。 | chord-initial-velocity　沿深度保留单元记忆并用输出门公开信息，门控留存没有速度方向分解。属于已有 LSTM 递推。 |
| <a id="idea-lexical-gram"></a>lexical-gram 18ea68ec | 早停失败 | 保持每个词输入时的部分长度和内积，允许上下文改写其余自由度。第 3,000 步落后 0.06151，提前终止。 [前作1](https://arxiv.org/abs/2009.13333) [前作2](https://arxiv.org/abs/2410.01131) 98304000 tokens，CE 3.930724，对照 3.869216，改善 -0.061509。 | frame-transport　每个词把成对通道锁在自己的初始 Gram 矩阵上。与双轴旋转共用保内积约束，词相关不变量需另测。 |
| <a id="idea-lexical-tangent-chart"></a>lexical-tangent-chart 344b4057 | 早停失败 | 始终在原词向量的固定切平面累加位移，再映回球面。25% 落后 0.02291，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2410.01131) [前作2](https://arxiv.org/abs/2309.04082) 7750 步，CE 3.750847，对照 3.727936。 | chord-initial-velocity　固定在原词的切面累积再回到球面。与逐步移动切面共用几何更新位置，旧坐标系不再搬运。 |
| <a id="idea-spin-pulses"></a>spin-pulses 07dafb56 | 早停失败 | 把每个通道放在三维球面上，用注意力和 FFN 绕不同轴的转动记录写入次序。第 1,750 步落后 0.10558，提前终止。 [前作1](https://doi.org/10.1103/PhysRev.70.460) [前作2](https://arxiv.org/abs/2609.02672) 57344000 tokens，CE 4.109007，对照 4.003423，改善 -0.105584。 | frame-transport　两者都用分支输出驱动旋转并持久保存方向。逐通道固定转轴与全局双轴旋转对同一写入规定不同的守恒对象，原规则无法同时保留。仅归同族，保序作用待辨。 |
| <a id="idea-chord-ambient-ablation"></a>chord-ambient-ablation 5ab93140 | 消融或其他配对 | 比较速度投影到切面与保留环境空间分量，并检查零初速下的前瞻。查表时去掉投影比默认 Chord 高 0.00067，零初速固定前瞻系数为零时高 0.01842。 本次作业已停止。 | chord-initial-velocity　改速度投影和前瞻开关，仍由位置与速度共同决定一步位移。作为 Chord 内部消融。 |
| <a id="idea-frame-message-transport"></a>frame-message-transport fb60d1d7 | 筛查／诊断 | 让临时消息随长期坐标系一起转动。冻结时原方向 CE 3.21056，四种旋转均更差，未训练。 [前作1](https://proceedings.mlr.press/v139/sukhbaatar21a.html) | writer-expiry　依赖双轴轨迹和有限寿命消息同时存在，测试消息是否也要随坐标系搬运。 |
| <a id="idea-chord-value-embeddings"></a>chord-value-embeddings | VE 上的增量 | 在共同启用 VE 的条件下比较两种 Chord 和普通残差。逐词、静态版对 VE 基线的 1B 改善分别为 0.07748、0.07720。 | 普通VE　VE 在词元值路径查表，Chord 改位置和速度。保留两个基线的单独对照，组合不算去表结果。 |
| <a id="idea-early-momentum"></a>early-momentum | 早期研究与议题 | 把重球动量沿球面平行移动到新切面，再控制速度尺度。旧版短测通过 57 项检查，步时比直接保留速度高 4.53%，正式训练提前停止。 [前作1](https://arxiv.org/html/2410.01131) | chord-initial-velocity　沿深度保存并投影速度，是球面动量的前身。早期更新和后来的弦位移不等价，实验口径分列。 |
| <a id="idea-early-ngpt"></a>early-ngpt | 早期研究与议题 | 在球面上更新位置，把旧速度和实际弦位移投到新切面。现行 1B 默认查表初速比普通模型改善 0.09305，零初速改善 0.08544。 | chord-initial-velocity　旧档同时包含归一化位置和后来的速度写回，按球面位置与动量谱系留档。 |
| <a id="idea-lexical-landmark-attention"></a>lexical-landmark-attention | 早期研究与议题 | 借用四张既有值嵌入表，约束注意力写入前后到两个词法参照点的距离，允许 FFN 自由写入。只保留设计，未启动正式训练。 [前作1](https://arxiv.org/abs/2410.01131) [前作2](https://arxiv.org/abs/2505.11881) | lexical-gram　沿用词法几何约束，改为保持到两个参照点的距离且另用词表。约束位置和容量需分别匹配。 |
| <a id="idea-single-write-orthogonal"></a>single-write-orthogonal | 未训练 | 把每个子层的输出投影到与当前残差正交的方向。本地已经测过球面状态与切向写入，只改投影顺序不另立项。 | chord-initial-velocity　只复用切面投影这一步，先扣去新写入沿当前状态的分量再相加。完整 Chord 另有球面位置和跨层速度，已有速度消融未单独量出一次写入的收益。 |
| <a id="idea-chord-controls"></a>chord-controls | 消融或其他配对 | 对照逐词调节六个 Chord 系数与层内共享常数。同用速度表，静态版 1B 验证 CE 3.19273，比逐词版低 0.00688。 | chord-initial-velocity　静态与逐词控制共用同一组位置和速度更新，只改变系数的生成方式。 |
| <a id="idea-chord-depth-scaling"></a>chord-depth-scaling | 消融或其他配对 | 固定宽度 256，在 32、64、128 层分别训练 vanilla 和两种 Chord。九项均完成 1B，静态和逐词版改善都在 32 层最大，分别为 0.10535 和 0.09422。 | chord-initial-velocity　网络深宽变化不改变位置与速度的递推。按规模保留配对结果。 |
| <a id="idea-chord-expiry"></a>chord-expiry | 消融或其他配对 | 让 Chord 部分写入在预定层数后失效。1B 比默认 Chord 再改善 0.00143，组合增益很小。 | expiry-horizon-read　只有永久份额用于 Chord 位移，临时份额交给寿命队列。两者共用一笔写入并分流，组合不另计。 |
| <a id="idea-chord-expiry-bypass"></a>chord-expiry-bypass | 消融或其他配对 | 让短期消息绕过 Chord 的长期状态更新，按剩余寿命单独传递。1B 验证 CE 3.18482，比默认 Chord 低 0.01478，属于组合结果。 | writer-expiry　保留整笔 Chord 写入，额外复制短期消息送读者。短期副本与纯写入寿命的分流规则不同。 |
| <a id="idea-chord-initial-velocity"></a>chord-initial-velocity | 消融或其他配对 | 比较查表、输入投影和零初速，检验 Chord 对独立速度表的依赖。查表 1B 验证 CE 3.199604，输入投影还低 0.00264，无须靠新增词表达到目标。 | early-momentum　速度参与方向分解并由实际弦位移更新。初速、搬运和系数都可消融，统一为 Chord 代表。 |
| <a id="idea-chord-velocity-geometry"></a>chord-velocity-geometry | 消融或其他配对 | 在零初速下比较切向投影、平行移动和环境空间速度。1B 环境空间版比切向投影低 0.00633，平行移动高 0.00016。 | chord-initial-velocity　平行搬运、切面投影和环境速度替换同一速度写回步骤，归为几何消融。 |
| <a id="idea-chord-context-gain-profile"></a>chord-context-gain-profile | 筛查／诊断 | 在相同目标词上比较完整前缀和 128 词截断。默认 Chord 的 CE 优势从 0.09571 增至 0.69516，截断也移除了起始符。 | chord-initial-velocity　对比长短前缀下同一目标的差距，只分摊已训练模型的收益。 |
| <a id="idea-chord-context-state-swap"></a>chord-context-state-swap | 筛查／诊断 | 交换零初速 Chord 第四层的上下文状态，分解前 128 词的恢复收益。位置贡献 0.100291 CE，速度仅 0.025632，位置占主导。 [前作1](https://arxiv.org/abs/2309.16042) | chord-context-gain-profile　交换层间上下文状态以定位影响位置，不提出新递推。 |
| <a id="idea-chord-hidden-affine-transfer-screen"></a>chord-hidden-affine-transfer-screen | 筛查／诊断 | 拟合共享仿射映射，把 vanilla 顶层状态转向零初速 Chord 的预测。已知仿射目标的 KL 降低 85.18%，真实验证 CE 和排序均无改善。 | chord-initial-velocity　测试两个模型间的仿射迁移，重构损失不充当独立训练效果。 |
| <a id="idea-chord-input-embedding-transfer"></a>chord-input-embedding-transfer | 筛查／诊断 | 把零初速 Chord 的输入词向量方向迁入 vanilla，保留主干和输出头。选出的强度为零，完全替换使 CE 升至 5.418204。 [前作1](https://aclanthology.org/2023.acl-long.893/) [前作2](https://aclanthology.org/2024.insights-1.1/) | chord-hidden-affine-transfer-screen　单独替换输入词向量方向，补充分辨状态和表征来源。 |
| <a id="idea-chord-matched-context-assignment"></a>chord-matched-context-assignment | 筛查／诊断 | 按末词配对两个前缀，把预测拆成选择后继词对和分配归属。零初速 Chord 的 CE 改善中，选词对占 0.086336，分配仅占 0.003521。 | context-assignment　用同词比较选词集合与归属的贡献，支持训练目标归因。 |
| <a id="idea-chord-midpoint-source-discrimination"></a>chord-midpoint-source-discrimination | 筛查／诊断 | 用原词向量或更早位移补足 Chord 第四层速度回归。原词向量降低 0.009242 CE，但比真实速度仍高 0.009603，未过线。 | chord-midpoint-velocity-reconstruction　比较原词和早期位移是否还对中段重构有帮助。 |
| <a id="idea-chord-midpoint-velocity-reconstruction"></a>chord-midpoint-velocity-reconstruction | 筛查／诊断 | 用位置和最近位移重建零初速 Chord 的第四层速度。与真实速度的平均余弦达 0.8925，验证 CE 仍高 0.018885，重建不充分。 | chord-initial-velocity　用位置和最近位移估计速度，只测隐藏状态冗余。 |
| <a id="idea-chord-prefix-depth-attribution"></a>chord-prefix-depth-attribution | 筛查／诊断 | 逐层替换前缀，测量后缀状态已传递的前文收益。第四层零初速 Chord 占 28.24%，vanilla 占 24.14%，第六层差异反向。 [前作1](https://arxiv.org/abs/2309.16042) | chord-context-gain-profile　逐层交换前缀定位跨词信息传递路径。 |
| <a id="idea-chord-prefix-vocabulary-partition"></a>chord-prefix-vocabulary-partition | 筛查／诊断 | 按前缀是否见过及匹配长度划分候选，拆解零初速 Chord 的收益。组内选词贡献 0.069748 CE，占总改善的 81.6%。 | chord-context-gain-profile　按词是否出现与后缀匹配分解收益，保留为前缀诊断。 |
| <a id="idea-chord-prefix-word-interaction"></a>chord-prefix-word-interaction | 筛查／诊断 | 交换前文与当前词，分离零初速 Chord 的词和语境交互。交互贡献 0.011280 CE，占改善的 15.3%，区间跨零。 [前作1](https://arxiv.org/abs/1801.05453) | chord-matched-context-assignment　交叉置换原词和前文，分离词与上下文共同决定的收益。 |
| <a id="idea-chord-rival-odds-attribution"></a>chord-rival-odds-attribution | 筛查／诊断 | 按两模型联合排名拆分错误候选对真实词赔率的影响。前 16 名贡献零初速 Chord 改善的 48.1%，未见明显集中。 | chord-initial-velocity　按竞争候选的排名分解赔率，检查选词收益来自哪里。 |
| <a id="idea-chord-unordered-continuation"></a>chord-unordered-continuation | 筛查／诊断 | 枚举后续三词的排列，拆分选词与排序收益。零初速 Chord 每词改善 0.113638 CE，选词及次数贡献 90.2%。 [前作1](https://proceedings.neurips.cc/paper_files/paper/2019/hash/dc6a7e655d7e5840e66733e9ee67cc69-Abstract.html) [前作2](https://aclanthology.org/D18-1324/) | marginal-order　枚举续文排列，分离选词集合和顺序，复用作边缘次序损失依据。 |
| <a id="idea-chord-velocity-side-state-width"></a>chord-velocity-side-state-width | 筛查／诊断 | 用少数主轴补充位置和位移未能预测的 Chord 中层速度。32 维比随机轴改善 0.002658 CE，仍比真实速度高 0.014661。 | chord-midpoint-velocity-reconstruction　估计重构速度所需的额外方向，作为压缩速度的上限信息。 |
| <a id="idea-chord-vocabulary-span-inverse"></a>chord-vocabulary-span-inverse | 筛查／诊断 | 反解输出软截断，逐前缀用 vanilla 词表头逼近零初速 Chord。复现 92.04% 的 CE 收益，自重建 KL 为 0.000073，通过核验。 [前作1](https://arxiv.org/abs/2507.01693) | chord-vocabulary-span-screen　反解软截断复核输出头的可达空间，不是另一项训练。 |
| <a id="idea-chord-vocabulary-span-screen"></a>chord-vocabulary-span-screen | 筛查／诊断 | 逐前缀求解 vanilla 隐状态以拟合零初速 Chord 的完整预测。复现 94.23% 的 CE 收益，但自重建 KL 达 0.084910，未过线。 | chord-initial-velocity　以原词表投影是否能表示另一模型分数为检验对象。 |
| <a id="idea-residual-affine-radius-screen"></a>residual-affine-radius-screen | 筛查／诊断 | 用固定线性投影从单位方向恢复残差长度，分离同词内差异。预测 log RMS 只损失 0.004578 CE，词内误差降低 68.57%，两项通过。 [前作1](https://arxiv.org/abs/2402.17762) [前作2](https://arxiv.org/abs/2603.05498) | residual-radius-screen　固定方向预测长度，只做几何相关性检验。 |
| <a id="idea-residual-radius-last-block-screen"></a>residual-radius-last-block-screen | 筛查／诊断 | 第七层方向和长度的交互来自最后两笔写入还是末端读出？末层 FFN 抵消 0.030365，相加分数产生与真实标签无关的 0.008079，已覆盖原交互 0.007624。 [前作1](https://arxiv.org/abs/2507.02559) | residual-radius-swap-screen　固定末层写入、重算分数，测几何交互来自网络还是损失曲率。 |
| <a id="idea-residual-radius-screen"></a>residual-radius-screen | 筛查／诊断 | 用当前残差和原词、上一步的夹角，估计归一化前的长度。仅挽回位置估计损失的 27.0%，13/15 处同词内误差上升，暂缓。 [前作1](https://arxiv.org/abs/2606.06735) [前作2](https://arxiv.org/abs/2603.05498) | residual-radius-swap-screen　用原词和前一步夹角预测残差长度，为交换检验提供估计量。 |
| <a id="idea-residual-radius-swap-screen"></a>residual-radius-swap-screen | 筛查／诊断 | 同词跨语境分别替换长度和能预测长度的角坐标，比较配套替换。第七层一起换比单换损失之和少 0.007703，超过等角度随机轴 0.007624。 [前作1](https://arxiv.org/abs/2311.17030) [前作2](https://arxiv.org/abs/2602.11169) | residual-radius-screen　同词间分别交换方向与长度，检验读出是否依赖二者匹配。 |
| <a id="idea-frame-write-expiry"></a>frame-write-expiry | 组合结果 | 让双轴旋转维护长期状态，暂时消息按到期顺序送给接收层。1B 改善 0.08207，接近九成线，属于两项机制的组合。 [前作1](https://proceedings.mlr.press/v139/sukhbaatar21a.html) | expiry-horizon-read　永久份额旋转双轴，临时份额由读者按剩余寿命调权。两种单项都有对照，分流也会改变旋转幅度。 |
| legacy-chord-1b 62357991 | 停止 | chord-scalar-lookahead-only-v0zero-s42-1b。本次配置主动停止。 | 只记本次停止，其他配置单独判断。 |
| legacy-chord-1b da4e2ef3 | 停止 | chord-scalar-sphere-only-v0zero-s42-1b。本次配置主动停止。 | 只记本次停止，其他配置单独判断。 |

<a id="lexical"></a>

## 原词与语境

**已加入残差的原词，是否还需要在每次读取时单独参与？**　固定词和上下文写入，判断新增效果能否由词特征上的条件门复现。另查保持原词身份、调制读数和改变持久更新能否分别开关。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-lexical-belief-transition"></a>lexical-belief-transition 5f3c7bdb | 早停失败 | 让每个特征先向词元特有的平衡概率回转，再把分支输出作为新证据。25% 落后 0.00347，未达当次 0.03 门槛，早停。 [前作1](https://doi.org/10.1109/5.18626) [前作2](https://arxiv.org/abs/1505.00387) 7750 步，CE 3.731406，对照 3.727936。 | lexical-mogrifier　用词元平衡概率吸引历史信念，再累积观测证据。原词门控重读保留普通写入和，缺少这种先验回转。 |
| <a id="idea-lexical-refit"></a>lexical-refit e83b9284 | 早停失败 | 以语境调节原词各坐标的拟合权重，只读后续相对首轮的校正。25% 改善 0.01310，未达当次 0.05 门槛，早停。 [前作1](https://aclanthology.org/Q18-1034/) [前作2](https://arxiv.org/abs/2410.16443) 7750 步，CE 3.714831，对照 3.727936。 | lexical-mogrifier　重新拟合词元坐标的可信度后调节读取。与交替门共用原词和上下文调制接口，求解器不同，未证明等价。 |
| <a id="idea-lexical-residual-rotation"></a>lexical-residual-rotation 46a2a74d | 早停失败 | 让输入词决定写入向量的旋转角度，使相同更新对不同词作用不同。25% 落后 0.06786，未达当次 0.03 门槛，早停。 [前作1](https://aclanthology.org/D12-1110/) [前作2](https://aclanthology.org/2022.cmcl-1.2/) 7750 步，CE 3.795800，对照 3.727936。 | lexical-affine-values　按当前词的固定旋转改写各分支输出。跨词 V 相对坐标变换看得到发送词，信息条件不同。 |
| <a id="idea-singleton-effect"></a>singleton-effect 34148368 | 训练失败 | 同时运行只看当前词的轨迹，分开读取孤立词状态和上下文偏移。第 1,250 步落后 0.36133，最后有限步为 1,310，随后出现非有限值。 [前作1](https://aclanthology.org/2024.naacl-short.69/) [前作2](https://arxiv.org/abs/2605.06216) 40960000 tokens，CE 4.478317，对照 4.116983，改善 -0.361334。 | lexical-mogrifier　持续运行孤立词的独立轨迹，直接读原词向量没有这一额外分支响应。原词与上下文分离的收益可能重叠。 |
| <a id="idea-lexical-diodes"></a>lexical-diodes | 不单列 | 让输入词规定通道原有次序，次序翻转时在相邻通道间交换部分写入。小写入下修正很弱，先查真实轨迹上的改变量。 [前作1](https://doi.org/10.1080/14786445108561361) [前作2](https://doi.org/10.1109/81.788812) | lexical-halfspaces　都在原词边界被越过时修正读数。把联合投影换成单向电导后，联立求解与逐边门控的差异在小写入算例中消失。 保留原词、通道边及电导，联合解与独立开关使用同一写入。统计实际发生分歧的频率。 |
| <a id="idea-lexical-halfspaces"></a>lexical-halfspaces | 未训练 | 让当前词规定两条边界，只在累计写入越界时联合修正。可归约为两组词特征门控，联合求解的独立价值未明，暂缓。 [前作1](https://proceedings.mlr.press/v70/amos17a) | lexical-mogrifier　把语境投到原词规定的两个半空间交集，修正可写成两条词特征各乘一个条件门。联合解和顺序修正可以不同，尚缺等幅门控对照。 |
| <a id="idea-lexical-permutahedron"></a>lexical-permutahedron | 未训练 | 把词和语境的联合提议投影到词坐标排列的凸包。可直接写成双随机混合，投影本身未显示独立作用，按 mHC 近邻排除。 [前作1](https://proceedings.mlr.press/v119/blondel20a.html) | lexical-head-assignment　输出可写成双随机矩阵乘固定原词，单看这个形式不能推出多路持久路由。原词凸包约束可先于多流混合单独实施。沿用筛除决定，投影增量未证。 |
| <a id="idea-lexical-wiener"></a>lexical-wiener | 未训练 | 按语境给两个词义分量指定方差，在和等于原词的前提下求最小代价分解。精确等于对原词和交换坐标后的原词分别做门控，与已有词调制过近，排除。 [前作1](https://aclanthology.org/Q18-1034/) [前作2](https://arxiv.org/abs/2410.16443) | lexical-mogrifier　最小代价分解的读数可精确展开为语境分别给原词及交换坐标后的原词加门。两分量没有独立用途，未证明绑定两门比自由门更有效。 |
| <a id="idea-lexical-crossed-screen"></a>lexical-crossed-screen | 筛查／诊断 | 交叉置换词与前文，分解深层值向量按词补偿的收益。三个强模型中词身份均贡献逾 50%，但单用它仅零初速 Chord 受益。 | ffn-value-content-screen　交叉交换原词与语境测 V 的依赖，分开原词公共分量和前缀变化。 |
| <a id="idea-lexical-isolation"></a>lexical-isolation | 筛查／诊断 | 用孤立词的 FFN 响应估计真实文本中的词均值。加起始符后三个强模型只恢复 18.9% 至 41.5% 的补偿收益，均未达标。 [前作1](https://aclanthology.org/2023.cl-2.7/) | ffn-value-content-screen　只根据孤立词估计值均值，检验共同补偿需要多少语境。 |
| <a id="idea-lexical-mantissa"></a>lexical-mantissa | 筛查／诊断 | 只凭隐藏向量能解出原词，是否足以判定模型能用上它？改写 15 个 BF16 正常数的尾数最低位已能区分全词表，普通投影的反应却可极小，保留为反例。 | lexical-sign-budget-screen　用 15 个正规数的尾数末位可无误读回整张词表的编号，主干线性响应却可很小。该反例区分可解码性和预测用途，未作为训练方法。 |
| <a id="idea-lexical-rebound-screen"></a>lexical-rebound-screen | 筛查／诊断 | 深层原词找回率回升时，等角度扰动 K 或 V 投影输入，比较后文 CE。V 推离原词比推离错词多损失 0.00210–0.00374，固定随机轴损失更大。两个方向都未达标。 [前作1](https://arxiv.org/abs/1908.04211) [前作2](https://arxiv.org/abs/2602.14760) | lexical-crossed-screen　比较原词找回率上升时 K、V 等角扰动的代价。 |
| <a id="idea-lexical-sign-budget-screen"></a>lexical-sign-budget-screen | 筛查／诊断 | 限制隐藏状态与原词的符号差异个数，优先翻转幅度最小的不一致项。主臂最低找回率从 34.29% 升至 80.84%，CE 增 0.004329，未达 95% 线。 [前作1](https://arxiv.org/abs/2610.23616) [前作2](https://proceedings.mlr.press/v97/anil19a.html) | lexical-gram　将原词符号翻转数量设上限。保持 Gram 矩阵允许成组翻转，保符号也不保证内积。 |
| <a id="idea-lexical-veto-ffn-screen"></a>lexical-veto-ffn-screen | 筛查／诊断 | 用同词参照中活跃、实际语境中关闭的神经元补充第四层 FFN。独立选点保留零增益，验证 CE 仍为 3.292715。 [前作1](https://aclanthology.org/2022.emnlp-main.3/) | lexical-linearization　看同词参照里被语境关掉的单元，并额外补偿漏掉的写入。固定斜率不需要检测这次开关。 |
| <a id="idea-mogrifier-context-screen"></a>mogrifier-context-screen | 筛查／诊断 | 按词固定门控系数，分离词身份和当前语境对交替调制的贡献。高频词仅固定原词系数和上下文系数分别使 CE 升 0.136777 和 0.006811，第三门内部仍用原生 β。 | lexical-mogrifier　将原词门固定为词均值，分离静态词条件与当前语境作用。 |
| <a id="idea-mogrifier-inner-beta-screen"></a>mogrifier-inner-beta-screen | 筛查／诊断 | 单独固定送入第三门的上下文系数，检验内部调制是否也能按词固定。高频词内路按词固定损失 0.000175，内外一起固定损失 0.007268，支持静态作用。 | mogrifier-context-screen　拆分内部上下文门与最终输出，检验交替门的读取路径。 |
| <a id="idea-mogrifier-lexical-geometry-screen"></a>mogrifier-lexical-geometry-screen | 筛查／诊断 | 分开去掉语境引起的原词贡献平行分量与正交分量。去掉正交分量 CE 上升 0.112842，平行上升 0.015220，等长同词供体也不能恢复。 | mogrifier-context-screen　将原词变化拆为平行与正交分量并交换同词供体，测量方向作用。 |
| <a id="idea-mogrifier-lexical-prediction-screen"></a>mogrifier-lexical-prediction-screen | 筛查／诊断 | 只给上下文能预测 16 维原词偏移吗？上下文线性恢复 72.16%，再给原词向量提高到 78.19%，额外节约 0.006805 CE。 | mogrifier-lexical-rank-screen　仅用当时可见的信息预测低维码，检验重构收益能否落实为预测。 |
| <a id="idea-mogrifier-lexical-rank-screen"></a>mogrifier-lexical-rank-screen | 筛查／诊断 | 原词的语境偏移需要多少个跨词共享的方向？恢复 80% 删除损失，直接压缩需 128 维，按词符号对齐需 32 维，按调制系数对齐 16 维恢复 85.06%。 [前作1](https://aclanthology.org/D19-1006/) [前作2](https://aclanthology.org/2021.conll-1.7/) | mogrifier-lexical-geometry-screen　在不同词坐标下压缩正交改变量，恢复率只衡量冻结重放。 |
| lexical-mogrifier 41b71577 | 早停失败 | vanilla-lexical-mogrifier-s42-1b。第 7750 步改善 0.05595，未达当次 0.06。 7750 步，CE 3.671985，对照 3.727936。 | 只记本次停止，其他配置单独判断。 |

<a id="lifetime"></a>

## 写入的可见时长

**一笔信息一旦写入，是否应该一直可见？**　直接删除、延迟交付和允许读取后降权会留下不同的可用历史。把同一笔消息过期后能否再读作为判据。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-depth-scattering"></a>depth-scattering 56901f40 | 早停失败 | 把新写入与上次暂存量做能量守恒的混合，分批交付。25% 改善 0.03081，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2609.02672) 7750 步，CE 3.697124，对照 3.727936。 | residual-admission　一份暂存与新写入按能量守恒分为当期和延迟交付。与未接纳池都推迟写入，但守恒对象不同。 |
| <a id="idea-expiry-private-kv"></a>expiry-private-kv 6729b141 | 早停失败 | 让临时信息只进入当前查询与 FFN，把直接对外传递限制在长期状态。第 6,000 步改善 0.04294，提前终止。 [前作1](https://arxiv.org/abs/1906.08237) [前作2](https://arxiv.org/abs/2405.05254) 196608000 tokens，CE 3.719301，对照 3.762243，改善 +0.042942。 | writer-expiry　只限临时份额进入 K、V 的权限，撤掉寿命分流就没有可单独屏蔽的临时信息。 |
| <a id="idea-expiry-typed-ffn"></a>expiry-typed-ffn 05040e0b | 早停失败 | 在 FFN 下投影前就给神经元分派不同寿命，让各寿命能写出不同内容。25% 改善 0.03011，未达当次 0.06 门槛，早停。 [前作1](https://aclanthology.org/2024.blackboxnlp-1.15/) [前作2](https://arxiv.org/abs/2603.15031) 7750 步，CE 3.697827，对照 3.727936。 | writer-expiry　把寿命分派提前到 FFN 降维之前，允许各时长写出不同方向，仍在决定同一笔写入的存续。 |
| <a id="idea-ffn-delayed-write"></a>ffn-delayed-write 330ea590 | 早停失败 | 允许 FFN 把已算出的特征交给之后的词使用。25% 改善 0.00982，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1901.10430) [前作2](https://arxiv.org/abs/2109.08668) 7750 步，CE 3.718115，对照 3.727936。 | writer-expiry　交付发生在后续词，深度寿命只改变同一位置的直达时长，两个轴可独立干预。 |
| <a id="idea-loop-erasure"></a>loop-erasure 15f0c487 | 早停失败 | 重访旧判断时替换其结果，同时撤回之后依赖该判断的推导。25% 改善 0.04372，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2003.09055) [前作2](https://aclanthology.org/2020.conll-1.41/) 7750 步，CE 3.684214，对照 3.727936。 | latent-write-paths　重访后实际撤掉依赖片段，被撤销的值无法由后层重新读取。与保留全历史再调读权有信息差。 |
| <a id="idea-residual-admission"></a>residual-admission a6e971f9 | 早停失败 | 把写入中未被读者接纳的部分单独保留，允许后层再取用。25% 改善 0.01270，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2601.00417) [前作2](https://arxiv.org/html/2610.18809v1) 7750 步，CE 3.715239，对照 3.727936。 | depth-scattering　保存未接纳的余量，完整新写入已进主残差。能量守恒暂存则改变当期交付量，保留为相邻假设。 |
| <a id="idea-diagonal-residual"></a>diagonal-residual | 未训练 | 每过一层就把部分残差向后移一个词，让早期消息直达后续预测。并行循环Transformer已在预训练中采用这条路径，故排除。 [前作1](https://arxiv.org/abs/2305.13048) [前作2](https://arxiv.org/pdf/2510.24824) | Parallel Loop Transformer　将半数残差通道每层再前移一词，当前词重新注入。单次延迟可以停在下一词，持续平移的核心路径已用于跨轮预训练，改用独立层和半宽不足以区分。 |
| <a id="idea-staggered-ffn-relay-screen"></a>staggered-ffn-relay-screen | 筛查／诊断 | 交错安排各位置的 FFN 和注意力，让后词提前读到同层写入。验证 CE 比原模型高 0.026154，比切断传递高 0.001191。 [前作1](https://aclanthology.org/2020.acl-main.270/) [前作2](https://arxiv.org/abs/2204.02311) | diagonal-residual　把跨层向后移一词的通信限定到 FFN 与注意力交错的位置，作用在同一对角路径上。 |
| <a id="idea-expiry-horizon-read"></a>expiry-horizon-read | 组合结果 | 按剩余寿命和是否即将到期分别调节读取幅度。1B 改善 0.06420，比只由写入者定寿命的改善大约 0.0082。 [前作1](https://proceedings.mlr.press/v139/sukhbaatar21a.html) [前作2](https://arxiv.org/abs/2603.15031) | early-attnres　写入者仍决定寿命，另由读者给将到期和其他临时项两组增益。比纯寿命多了按历史分组重读。 |
| learned-expiry-duration e03a418a | 早停失败 | vanilla-expiry-layer-duration-s42-1b。第 7750 步改善 0.05352，未达当次 0.06。 7750 步，CE 3.674412，对照 3.727936。 | 只记本次停止，其他配置单独判断。 |
| learned-expiry-duration c97e4cae | 早停失败 | vanilla-expiry-token-duration-s42-1b。第 7750 步改善 0.05899，未达当次 0.06。 7750 步，CE 3.668944，对照 3.727936。 | 只记本次停止，其他配置单独判断。 |

<a id="constraints"></a>

## 观测与约束

**层输出是直接相加的增量，还是需要同时满足的观测或边界？**　保持观测和值域，检查是否退化为最小二乘、固定投影或标量门。冲突观测、约束次序和主动集合各自是否影响结果？

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-margin-read"></a>margin-read dd71b795 | 早停失败 | 把写入看成要满足的条件，对重复且已满足的条件减少修正。25% 改善 0.00133，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2308.16898) [前作2](https://proceedings.mlr.press/v80/niculae18a.html) 7750 步，CE 3.726610，对照 3.727936。 | observation-residual　只对尚未满足的条件写入修正。与观测求解都受已有证据限制，但已满足区间的响应可区分两者。 |
| <a id="idea-morphological-memory"></a>morphological-memory 2f750e13 | 早停失败 | 跨层记忆按通道重建，重复写入同一键值只生效一次。25% 落后 0.01947，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2505.17190) [前作2](https://arxiv.org/abs/2610.18809) 7750 步，CE 3.747401，对照 3.727936。 | observation-residual　对相同键值重复写入具有幂等性。累积观测精度的方案会因重复输入改变后续响应。 |
| <a id="idea-nested-feature-bounds"></a>nested-feature-bounds 0247a745 | 早停失败 | 让各层逐步排除不合适的特征值，按剩余区间构造表示。25% 落后 0.06449，未达当次 0.06 门槛，早停。 [前作1](https://aclanthology.org/P18-1025/) [前作2](https://aclanthology.org/2023.emnlp-main.12/) 7750 步，CE 3.792428，对照 3.727936。 | margin-read　把可行区间本身保存在状态中。边界收紧可改变后续可写范围，即使当前位置无需修正。 |
| <a id="idea-observation-residual"></a>observation-residual 3a8ae9f1 | 早停失败 | 把写入视为有方向和精度的观测，在每次读出时求累计最小二乘解。25% 落后 0.03179，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2506.05233) [前作2](https://arxiv.org/abs/2601.00417) 7750 步，CE 3.759724，对照 3.727936。 | depth-regression　解的是特征方向的共同估计，置信度会改变以后写入的作用。仅改变历史写入标量系数不保留完整方向精度。 |
| <a id="idea-affine-phase-retrieval"></a>affine-phase-retrieval | 不单列 | 将子层写入视为带参照的投影强度，后续联合恢复方向。相容测量下直接读一阶量已足够，完整反演只在冲突或异质查询下可能有用，暂缓。 [前作1](https://doi.org/10.1364/AO.21.002758) [前作2](https://arxiv.org/abs/1608.06117) | observation-residual　两者对同一批观测求一个读数。一阶解已覆盖相容情形，完整反演替换了原求解，冲突时的独立修正量还未隔离。 保持同一批观测与读取范数，把联合非线性反演换成一阶解。只在观测冲突时比较差值。 |
| <a id="idea-unilateral-depth"></a>unilateral-depth | 待辨 | 沿旧写入方向设单侧约束，允许后层撤回多余部分但保留先前承诺。暂存作冻结回放候选，仍需检查近共线约束的稳定性和解算速度。 [前作1](https://doi.org/10.1007/978-3-642-10960-7_7) [前作2](https://doi.org/10.1016/0022-0396(77) | nested-feature-bounds　可同时限制固定特征范围和沿实际位移的半空间。删除一类约束后另一类仍可执行，需只计新法向带来的作用。 固定法向量和终点，扰乱约束生效次序。单列近共线情况，检查修正是否稳定且超过直接截断。 |
| <a id="idea-alias-forest"></a>alias-forest | 未训练 | 用生成森林表示多种特征绑定关系，按树内均值合并观测。只读期望等价于二次拟合，逐种绑定计算非线性又超预算，故排除。 [前作1](https://aclanthology.org/2020.acl-main.141/) [前作2](https://arxiv.org/abs/math/0602575) | observation-residual　矩阵森林定理把树内取均值再求期望精确化为沿通道差方向加入零值观测的最小二乘解，梯度也相同。只有先逐森林激活再平均才保留分歧。 |
| <a id="idea-poisson-features"></a>poisson-features | 未训练 | 让各层写入特征之间的目标差，再按图上边权还原特征值。固定还原可并入输出投影，动态版接近已有观测求解，故排除。 [前作1](https://arxiv.org/abs/2510.14146) | observation-residual　把逐层观测改成通道间的目标差，读者仍求加权最小二乘解。树上的差可全部满足，固定权重可并回投影，三角图只剩一条冲突方向。 |

<a id="order"></a>

## 写入次序

**总和相同的两段写入，是否应该得到同一状态？**　交换次序或成对抵消，检查保留下来的是顺序、幅度、方向还是绕行次数。只换坐标表达不另立。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-depth-area"></a>depth-area b60ea957 | 早停失败 | 保留四维特征组的有向面积，让后层区分总和相同的不同写入次序。25% 改善 0.00639，未达当次 0.06 门槛，早停。 [前作1](https://proceedings.mlr.press/v139/morrill21b.html) [前作2](https://arxiv.org/abs/2405.20799) 7750 步，CE 3.721545，对照 3.727936。 | interval-area-values　面积来自同位置的深度路径，可在相同写入总和下区分顺序。序列区间面积则改变跨词的值。 |
| <a id="idea-depth-remainders"></a>depth-remainders f7bc488e | 早停失败 | 只传各通道的周期余数，让接收层用本地信息消解歧义。25% 落后 0.03260，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2402.02622) [前作2](https://arxiv.org/abs/2603.15031) 7750 步，CE 3.760531，对照 3.727936。 | residual-hysteresis　写入后只保留周期余数，接收层需解码绕圈次数。迟滞状态保留方向记忆，无法由余数唯一恢复。 |
| <a id="idea-paired-evidence"></a>paired-evidence 98e79553 | 早停失败 | 在两笔写入互相抵消时，保留它们曾同时支持哪些特征的信息。25% 落后 0.05171，未达当次 0.05 门槛，早停。 [前作1](https://doi.org/10.1109/18.910572) [前作2](https://arxiv.org/abs/2606.12478) 7750 步，CE 3.779649，对照 3.727936。 | parity-marginal-residual　成对特征保存共现证据，即使有符号和为零仍能影响后续边缘概率。与校验约束共同使用时需另证增量。 |
| <a id="idea-parity-marginal-residual"></a>parity-marginal-residual 1761af3b | 早停失败 | 让四个二值特征满足偶校验，从联合分布读出各特征的边缘期望。25% 落后 0.05528，未达当次 0.06 门槛，早停。 [前作1](https://doi.org/10.1109/18.910572) 7750 步，CE 3.783215，对照 3.727936。 | paired-evidence　对联合二值特征施加偶校验再读边缘概率。改变因素图的约束范围，主操作仍是联合证据到边缘读出。 |
| <a id="idea-relation-products"></a>relation-products 95de5900 | 早停失败 | 把不同层的写入视为小型关系矩阵，乘出跨两层的新关系。25% 改善 0.02821，未达当次 0.05 门槛，早停。 [前作1](https://proceedings.neurips.cc/paper_files/paper/1987/file/a0a81eed87dd44d6504fed5f81f6de5a-Paper.pdf) [前作2](https://proceedings.neurips.cc/paper/2017/file/0e55666a4ad822e0e34299df3591d979-Paper.pdf#page=3) 7750 步，CE 3.699729，对照 3.727936。 | depth-area　历史关系矩阵的乘积可组合两段映射，面积只保留反对称部分。对称乘积非零时可以区分。 |
| <a id="idea-residual-cancellation"></a>residual-cancellation 0115337c | 早停失败 | 同时记录有符号和与绝对值和，让读者知道各通道曾抵消多少。25% 落后 0.00067，未达当次 0.03 门槛，早停。 [前作1](https://proceedings.mlr.press/v48/shang16.html) [前作2](https://arxiv.org/abs/2603.15031) 7750 步，CE 3.728606，对照 3.727936。 | depth-area　逐通道记录绝对值和与有符号和。改变写入先后不影响二者，能与有向面积分别开关。 |
| <a id="idea-residual-hysteresis"></a>residual-hysteresis 29e33323 | 早停失败 | 在累加值外保留有界迟滞状态，区分先增后减与先减后增。25% 落后 0.00222，未达当次 0.06 门槛，早停。 7750 步，CE 3.730156，对照 3.727936。 | depth-remainders　同一累计值对应不同迟滞状态，取决于最近一段移动的方向与幅度。单纯余数无法区分。 |
| <a id="idea-reversed-affine-writes"></a>reversed-affine-writes a87b40de | 早停失败 | 把写入看成仿射操作，给后层同时提供正序与逆序复合的结果。25% 改善 0.01307，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2109.08449) [前作2](https://proceedings.colm.cc/paper_files/paper/2026/file/c48dcd605cfb17d5b4f94ce106a915f7-Paper-Conference.pdf) 7750 步，CE 3.714867，对照 3.727936。 | relation-products　同时保存前后两种顺序的仿射复合。去掉平移或逆序时可分离与普通关系乘积共享的部分。 |
| <a id="idea-feature-star"></a>feature-star | 未训练 | 让一组二值特征通过中心变量交换证据，回读时排除自身的贡献。中心只传一个二值变量，与已测特征边缘化过近，故排除。 [前作1](https://arxiv.org/abs/2405.15943) [前作2](https://proceedings.neurips.cc/paper_files/paper/2023/hash/57a9b97477b67936298489e3c1417b0a-Abstract.html) | paired-evidence　把二值特征的联合边缘化改成星图，叶子接收时扣除自己发出的消息。两点时叶子、中心和乘积恰成偶校验，多叶仍仅共享一个二值中心。 |

<a id="solver"></a>

## 跨层求解

**上一层算完就应提交更新，还是可以利用响应差或边界来修正？**　固定每次分支求值。分清由历史差分推断步幅、额外试算、重解边界和选择历史的区别。非线性解要与一次代入比较。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-anderson-depth"></a>anderson-depth d064a780 | 早停失败 | 按同类注意力或 FFN 的历次响应差做 Anderson 外推，估计下一次位移。25% 改善 0.03006，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1909.01377) 7750 步，CE 3.697873，对照 3.727936。 | secant-bracket　由同类分支的多次输入与响应外推下一点，需要历史差分。单笔试探的割线步长不保留这些差分。 |
| <a id="idea-schur-depth"></a>schur-depth dcd04e0d | 早停失败 | 把跨层写入当作反射界面，让读者选择频率获取多次往返的响应。25% 落后 0.05794，未达当次 0.05 门槛，早停。 7750 步，CE 3.785877，对照 3.727936。 | depth-scattering　界面反射会使同一写入多次参与频率响应，单次延迟交付不重算多次反射，线性极限有重叠。 |
| <a id="idea-secant-bracket"></a>secant-bracket 3a25c6b4 | 早停失败 | 用下一子层在试探点的反向响应修正前一步步长，再提交剩余位移。25% 落后 0.01548，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2606.31859) [前作2](https://arxiv.org/abs/2203.09176) 7750 步，CE 3.743415，对照 3.727936。 | anderson-depth　用后一层试探结果决定前一步写入量。外推历史差分无法直接获得当前试探点的响应。 |
| <a id="idea-nonlinear-depth-boundary"></a>nonlinear-depth-boundary | 不单列 | 让不同接收层指定末端条件，重新求解同一段跨层写入的非线性路径。小写入时校正较弱，先核对实际改变量和耗时。 [前作1](https://arxiv.org/abs/2403.00400) [前作2](https://arxiv.org/abs/1909.01377) | schur-depth　两套规则都从同一段写入求读者边界响应。改用非线性平衡会替换反射递推，跨轴效应还未和一次代入分开。 给定相同边界和历史，比较完整解与单次代入。只看固定求解步数贡献，另报成本。 |
| <a id="idea-question-conditional-energy"></a>question-conditional-energy | 早期研究与议题 | 让各层对条件能量求真实梯度并更新隐藏状态，只用末端预测损失训练。旧千步对照中最佳能量版验证 CE 仍比调过学习率的基线高 0.27863。 | gradformer　每层更新由标量能量的实际梯度生成，和学习预测最终损失梯度的约束不同。 |
| <a id="idea-round-trip-depth"></a>round-trip-depth | 未训练 | 让新层改变旧层的边界条件，求解消息多次往返后的读数。标量形式等价于重新加权，矩阵推广又有相近递推，故排除。 [前作1](https://openreview.net/forum?id=KQeEM4Wda1) | schur-depth　与 Schur 读取共用边界反射递推。标量版本可累计为一个加权和与反射系数，改变边界只给旧贡献同一增益，不能分别修订旧写入。 |
| <a id="idea-ffn-scalar-potential-screen"></a>ffn-scalar-potential-screen | 筛查／诊断 | 保留原 FFN 径向做功，用标量势的梯度替换写入。比镜像干预好，但完全替换仍使 CE 上升 2.829961，未过线。 [前作1](https://openreview.net/pdf?id=TNw5KrKppB) | question-conditional-energy　冻结权重后用标量势梯度替代 FFN 输出，检验局部保守分量。 |

<a id="addresses"></a>

## 通道对应

**旧状态与新写入同编号的通道真是最佳对应吗？**　先说明谁决定写入的目的地。同一笔写入的两种分配方案若互相替代，只保留一个入口。词到头的派发可以单独关掉。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-lexical-head-assignment"></a>lexical-head-assignment 6fd13bd8 | 早停失败 | 保持各头内容之和，让语境决定源词各部分由哪一个头发送。25% 改善 0.02378，未达当次 0.05 门槛，早停。 [前作1](https://proceedings.mlr.press/v118/mena20a.html) [前作2](https://arxiv.org/abs/2006.15055) 7750 步，CE 3.704154，对照 3.727936。 | lexical-affine-values　同一源词把内容在头间重新分配且和不变。每头内改变相对坐标时，可以固定这一跨头分派。 |
| <a id="idea-channel-correspondence"></a>channel-correspondence | 未训练 | 按内容相似度给写入和旧状态的通道组配对后相加。零初始化使所有组收到相同梯度，始终无法分工，故排除。 [前作1](https://arxiv.org/abs/2512.24880) | lexical-head-assignment　这一步在残差相加时匹配旧通道和新通道，按头派发则决定源词用哪个头发送，二者能分别开关。零初始化的写入使匹配组首步梯度相同，未再推进。 |
| <a id="idea-rank-address"></a>rank-address | 未训练 | 先给旧通道按值排序，再按名次分配本次写入。两项接近同分时极小扰动也会让更新目的地突变，暂缓。 [前作1](https://proceedings.mlr.press/v97/anil19a.html) | channel-correspondence　两者都替同一笔写入指定通道。按旧值排序要求新通道有固定编号，内容配对则要求它们无序。串联会破坏编号或置换不变性。只保留同分跳变与置换对照。 |
| <a id="idea-virtual-reference-rank"></a>virtual-reference-rank | 未训练 | 让分支只写入相对固定合成样本的逐通道软排名。真实词仍可一起偏移，冻结后又等价于单调激活，故排除。 [前作1](https://arxiv.org/pdf/1606.03498#page=4) [前作2](https://arxiv.org/html/2405.11573v1) | null-trajectory　将真实分支与多条合成参考逐通道软比较，冻结后可折成单调激活，单轨相减则可折成偏置。参考均值守恒仍允许真实词一起偏移至幅度上限。 |
| <a id="idea-ordinal-residual-state-screen"></a>ordinal-residual-state-screen | 筛查／诊断 | 每次残差写入后只保留旋转坐标中的通道次序。验证 CE 上升 0.149919，补存一个均方根标量可挽回 75.4% 的损失。 [前作1](https://doi.org/10.1093/bioinformatics/19.2.185) [前作2](https://arxiv.org/abs/2404.00456) | rank-address　在层间只保留名次，会丢掉幅度。按名次分配写入保留通道值，两者可分别干预。 |

<a id="timing"></a>

## 前馈层何时写

**神经元必须在所属层立即给出唯一一次响应吗？**　分开检验推迟写回、重算旧响应、保存有符号预激活和等待证据。只变一次额度的触发条件归到同一族。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-deferred-ffn"></a>deferred-ffn b2b4519e | 早停失败 | 让后四层重判浅层保存的预激活，修订旧 FFN 写入。25% 落后 0.00849，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2607.11990) [前作2](https://arxiv.org/abs/2606.16825) 7750 步，CE 3.736425，对照 3.727936。 | ffn-depth-memory　后层重算已经写出的浅层 FFN 并减回旧值。保存预激活本身不要求撤销旧输出。 |
| <a id="idea-ffn-depth-memory"></a>ffn-depth-memory a9919b79 | 早停失败 | 把 FFN 扩展维度中的有符号预激活保留给后层。25% 落后 0.02162，未达当次 0.03 门槛，早停。 [前作1](https://arxiv.org/abs/2611.21608) [前作2](https://arxiv.org/abs/2607.11990) 7750 步，CE 3.749551，对照 3.727936。 | ffn-depth-mix　保留下一 FFN 可用的有符号预激活，负值在平方整流后的历史混合中已经丢失。 |
| <a id="idea-ffn-excursions"></a>ffn-excursions 1797d95e | 早停失败 | 沿深度重测同一神经元，按经历过的最大上升与回落决定响应。25% 落后 0.00155，未达当次 0.05 门槛，早停。 [前作1](https://proceedings.mlr.press/v28/goodfellow13.pdf) [前作2](https://arxiv.org/abs/1806.03536) 7750 步，CE 3.729485，对照 3.727936。 | ffn-stopping　记录激活的最大上升与回落，不能由一次写回的等待概率还原两侧极值。 |
| <a id="idea-ffn-stopping"></a>ffn-stopping 8d0ce678 | 早停失败 | 让浅层神经元跨层等待，根据各次激活决定何时写回。第 6,250 步改善 0.00295，提前终止。 [前作1](https://arxiv.org/pdf/2407.07848#page=4) [前作2](https://arxiv.org/abs/2508.17734) 204800000 tokens，CE 3.741973，对照 3.744918，改善 +0.002945。 | writer-expiry　同一浅层检测器跨层重测，决定首次写回时刻。写后到期和写前等待可以各自取消。 |
| <a id="idea-unpaired-projections"></a>unpaired-projections dfecacbd | 早停失败 | 跨层保存注意力和 FFN 压缩前的输出，让接收层决定如何投影。第 6,000 步落后 0.03798，提前终止。 [前作1](https://arxiv.org/abs/2610.41711) [前作2](https://arxiv.org/abs/2611.31350) 196608000 tokens，CE 3.800224，对照 3.762243，改善 -0.037980。 | ffn-depth-memory　在压缩前累计历史特征，延后决定投影。扩展到注意力并改变投影者，仍是保留被压缩信息。 |
| <a id="idea-question-adaptive-depth"></a>question-adaptive-depth | 早期研究与议题 | 让模型在潜空间循环计算，按位置难度分配有效深度。已有循环深度研究，选题尚未在本地核验同等预算下的收益。 [前作1](https://arxiv.org/abs/2502.05171) | early-attnres　讨论按词分配循环计算次数，和选择历史读数可分别改变，尚未固定本地配对实现。 |
| <a id="idea-ffn-first-passage"></a>ffn-first-passage | 未训练 | 给每组前馈层一次写入额度，让它随输入在多个深度分配。逐神经元的相关实验停止时只改善0.002945，整组方案暂存。 [前作1](https://arxiv.org/abs/1603.08983) [前作2](https://arxiv.org/abs/2107.05407) | ffn-stopping　沿用跨层重算并分配一次写入额度，改由整组正部能量累计触发。可与固定时刻表和复用初次输出区分。用户叫停的是逐神经元实验，整组版本未训练。 |
| <a id="idea-ffn-silence-priors"></a>ffn-silence-priors | 未训练 | 让神经元等到首次出现正响应的层再写入一次。冻结回放中首层沉默者只有0.6804%在第三或第五层转正，暂缓硬触发方案。 [前作1](https://arxiv.org/pdf/2407.07848#page=4) [前作2](https://aclanthology.org/2024.findings-acl.75/) | ffn-stopping　把逐神经元一次性软分配改成首次正响应即用尽额度，微小过零会跳过后续强响应。冻结首层沉默者仅 0.6804% 在第三或第五层转正，硬规则未训练。 |
| <a id="idea-ffn-width-reallocation"></a>ffn-width-reallocation | 未训练 | 把沉默的 FFN 宽度移给中层，或在训练中动态回收再分配。固定分配已有语言模型预训练，动态删减和复制也有近邻，搁置。 [前作1](https://arxiv.org/abs/2508.17734) [前作2](https://arxiv.org/abs/2611.32782) | BARTER 与跨层静态宽度重分配　在固定总宽度下把浅层容量移给中层，静态版已有因果预训练。按梯度回收并复制单元的动态版已有视觉实验，须和相同终点宽度的静态模型配对。 |
| <a id="idea-ffn-active-depth-screen"></a>ffn-active-depth-screen | 筛查／诊断 | 统计各层 FFN 的响应并清零首两层。vanilla 的 CE 仅升 0.00311，三个强模型升 1.91 至 3.68，浅层失活值得优先研究。 | ffn-silence-source-screen　对比首层激活和逐层清零代价，诊断浅层依赖。 |
| <a id="idea-ffn-delivery-path-screen"></a>ffn-delivery-path-screen | 筛查／诊断 | 重放三组分支输出的八种组合，检验前缀浅层 FFN 通过哪条路径改变高层 V。后续 FFN 输出在三个强模型中解释 56.65% 到 86.77% 的这项 CE 差距，均超过原写入的直接作用。 | ffn-prefix-delivery-screen　拆开前缀 FFN 经后层传递与直接值写入两条路径。 |
| <a id="idea-ffn-prefix-delivery-screen"></a>ffn-prefix-delivery-screen | 筛查／诊断 | 分别清零当前词和严格前缀的首两层 FFN，拆分后文收益。四个模型的前缀贡献占 81% 至 85%，主要影响后文。 | ffn-active-depth-screen　对前缀和当前词分别清零首两层 FFN，定位传递位置。 |
| <a id="idea-ffn-silence-source-screen"></a>ffn-silence-source-screen | 筛查／诊断 | 分解 vanilla 首层 FFN 的平均负偏移。注意力贡献 94.45%，直接减去平均注意力输出反使 CE 上升 6.8296。 | ffn-active-depth-screen　分解首层负偏移的注意力与输入来源，和唤醒神经元的训练分开记。 |

<a id="ffn"></a>

## 神经元间的作用

**前馈层各通道独立激活再相加，是否重复分配了证据？**　先锁定正负响应和作用边，检查负响应补偿、相互扣除、直接传递和多跳传播能否拆开。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-ffn-curl"></a>ffn-curl add3e37f | 早停失败 | 让每个 FFN 神经元在读向量和写向量张成的平面内推动状态转向。25% 落后 0.05555，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2002.05202) [前作2](https://arxiv.org/abs/1802.05642) 7750 步，CE 3.783490，对照 3.727936。 | ffn-evidence-consumption　在检测和写入方向组成的平面内改变局部状态。单独删掉自强化投影得不到完整转动。 |
| <a id="idea-ffn-disinhibition"></a>ffn-disinhibition b53f8dd7 | 早停失败 | 根据一组神经元的负响应估计共同抑制量，在整流前做补偿。25% 改善 0.00033，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2210.06313) [前作2](https://aclanthology.org/2024.findings-acl.75/) 7750 步，CE 3.727609，对照 3.727936。 | FFN偏置　根据当前负预激活估计共同抑制量，固定偏置在不同输入上无法复现这个校正。 |
| <a id="idea-ffn-evidence-consumption"></a>ffn-evidence-consumption b9741052 | 早停失败 | 限制神经元强化自己已检测到的特征，允许在其他方向自由写入。25% 落后 0.00493，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2012.14913) [前作2](https://arxiv.org/abs/2505.17936) 7750 步，CE 3.732864，对照 3.727936。 | ffn-curl　去掉写入沿自身检测方向的分量，直接约束 FFN 的写向量。旋转整段状态不需要该投影。 |
| <a id="idea-ffn-overlap-credit"></a>ffn-overlap-credit 413b0d70 | 早停失败 | 让两个同时激活的神经元均分较小的重叠响应，避免重复计入。25% 落后 0.00234，未达当次 0.06 门槛，早停。 [前作1](https://proceedings.mlr.press/v28/goodfellow13.html) [前作2](https://proceedings.mlr.press/v97/anil19a.html) 7750 步，CE 3.730273，对照 3.727936。 | ffn-disinhibition　已经激活的单元扣除共有响应。对负预激活的共同补偿不负责分摊正响应。 |
| <a id="idea-rectangle-ffn"></a>rectangle-ffn abc50e51 | 早停失败 | 让 FFN 用矩形另外三角的响应预测当前格，只传出例外部分。25% 落后 0.03270，未达当次 0.05 门槛，早停。 [前作1](https://aclanthology.org/2025.emnlp-main.230/) [前作2](https://arxiv.org/abs/2605.26647) 7750 步，CE 3.760639，对照 3.727936。 | ffn-overlap-credit　用其余三格预测当前响应，保留矩形交互残差。仅分配两单元重叠量缺少另外两格。 |
| <a id="idea-ffn-local-cascade"></a>ffn-local-cascade | 待辨 | FFN 内每四个神经元排成短链，按原激活顺序接力传递修订后的响应。多跳能唤醒沉默神经元，初测幅度为普通激活 RMS 的 2.89%，先比较单跳。 [前作1](https://proceedings.mlr.press/v139/yu21a.html) [前作2](https://arxiv.org/abs/2302.13939) | ffn-overlap-credit　可先扣共有响应，再沿有向链传播修正。固定第一次扣除量后仍能单独阻断第二跳。 保留边和参数，只禁止前一跳的修正继续传递，逐位置匹配输出模长。若无差异，多跳没有独立证据。 |
| <a id="idea-ffn-angular-coverage"></a>ffn-angular-coverage | 未训练 | 每对特征沿八个交错方向投影，保证非零输入至少三项激活。同一批神经元仍可全程沉默，和已有单射层接近，搁置。 [前作1](https://proceedings.mlr.press/v48/shang16.html) | 单射 ReLU 与正负成对投影　在可学投影后固定八个方向，每个非零二维输入至少三项开启。但不同词仍可共用同一组活跃单元，投影也可坍缩，且失去四分之三可学上投影参数。 |
| <a id="idea-null-trajectory"></a>null-trajectory | 未训练 | 让真实输入和无信息输入共用网络，读取两条轨迹的差。固定参考可折成偏置，逐词修正变体在25%处只改善0.000326，已早停。 [前作1](https://arxiv.org/abs/1704.02685) [前作2](https://arxiv.org/abs/2102.09690) | ffn-disinhibition　固定参照可折回普通主干或偏置。保留的逐词方案按负响应拟合共同抑制再整流，与已测专题公式相同，第 7750 步只改善 0.000326。 |
| <a id="idea-ffn-common-amplitude"></a>ffn-common-amplitude | 筛查／诊断 | 检验源位置只发送一个数，能否沿固定方向恢复后四层 16 个头的 V。三个强模型仅挽回均值补偿后 CE 损失的 1.09% 至 2.72%，均不通过。 [前作1](https://arxiv.org/abs/2610.07661) [前作2](https://arxiv.org/abs/2605.03953) | ffn-value-content-screen　只保留来源沿固定方向的幅度，检查低维值是否足够。 |
| <a id="idea-ffn-self-evidence-screen"></a>ffn-self-evidence-screen | 筛查／诊断 | 删除 FFN 神经元沿自身检测轴的写入。只删负向使 CE 从 3.354602 升至 5.041327，破坏大于只删正向。 | ffn-evidence-consumption　消去自身检测轴的分量，在冻结模型中检验写入方向。 |
| <a id="idea-paired-tangent"></a>paired-tangent | 筛查／诊断 | 成对设置相互抵消的 FFN 写入，剔除现有输出列能复现的方向后比较跨文档梯度。训练片改善 0.00381，独立 dev 反升 0.00153，比随机方向还差 0.00054，不推进。 [前作1](https://arxiv.org/pdf/2201.05125#page=3) [前作2](https://arxiv.org/pdf/1905.07777#page=7) | ffn-evidence-consumption　成对安排初值抵消，用局部切向方向估计学习效果。单个检测轴投影不要求参数成对。 |

<a id="coupling"></a>

## 注意力与前馈

**注意力先读，前馈再处理，两次计算之间只需要一次交接吗？**　保留相同的求值次数，分别切断试算对寻址的影响和前馈对注意力变化的响应。仅改变响应差的使用位置要检查复用。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-path-midpoint"></a>path-midpoint d2f9a1ad | 25% 早停 | 取 Attention 写入前后两个归一化读点的中点，只计算一次 FFN。第 7,750 步验证 CE 3.737574，vanilla 3.727936，高 0.009639，未达到严格降低的要求。同卡步时比 1.006。[曲线](archive/path-midpoint/curves.csv) | 直接在输入侧取均值，省去 path-average 的第二次上投影，也去掉了沿途变化对激活的贡献。 |
| <a id="idea-path-excess"></a>path-excess 2ca34c89 | 25% 早停 | 保留 FFN 末点输出，再加路径积分与中点响应之差。第 7,750 步验证 CE 3.729884，vanilla 3.727936，高 0.001948，未达到严格降低的要求。同卡步时比 1.056。[曲线](archive/path-excess/curves.csv) | path-average 直接用路径平均替换末点，这里保留了写入方向和末点响应。 |
| <a id="idea-path-average"></a>path-average b477366a | 25% 早停 | 沿 Attention 归一化输入到写入后归一化读点的线段精确平均 FFN 响应。第 7,750 步验证 CE 3.738834，vanilla 3.727936，高 0.010898，未达到严格降低的要求。同卡步时比 1.052。[曲线](archive/path-average/curves.csv) | attention-induced-ffn 用两端的差值更新寻址，这里单路写入整段的平均值。 |
| <a id="idea-attention-induced-ffn"></a>attention-induced-ffn 4ad2fe75 | 早停失败 | 只有本层注意力引起的 FFN 变化直接改变寻址，完整输出另供内容和词表头使用。25% 改善 0.01110，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/pdf/2204.02311#page=5) [前作2](https://arxiv.org/html/2603.07461v1#S2.SS1) 7750 步，CE 3.716832，对照 3.727936。 | routing-content-separation　同层注意力开关后两次计算的 FFN 差决定寻址写入，寻址与内容分开本身不能算出反事实差值。 |
| <a id="idea-ffn-attention-contrast"></a>ffn-attention-contrast 029035a1 | 早停失败 | 让半数 FFN 神经元读状态与注意力更新的和，另半数读差。25% 落后 0.00520，未达当次 0.03 门槛，早停。 [前作1](https://arxiv.org/abs/2305.13297) [前作2](https://arxiv.org/abs/2302.00456) 7750 步，CE 3.733138，对照 3.727936。 | attention-induced-ffn　同一 FFN 分区读和与差；不会重算无注意力的完整 FFN，也不专门改变下一层寻址。 |
| <a id="idea-ffn-preview-replay"></a>ffn-preview-replay | 待辨 | 让前馈层先试算以引导本层注意力，取回证据后撤销试算再重算。尚无证据表明撤销优于保留两次结果，暂不训练。 [前作1](https://doi.org/10.1145/2166.357218) [前作2](https://arxiv.org/abs/1906.02762) | attention-induced-ffn　同层注意力可读试算结果，后层可读重算与试算的差。撤掉同层预览时仍可算差，撤掉传差时仍可预览。 保持两次 FFN 计算，分别保留或撤销第一次结果。再独立阻断它对注意力地址的影响。 |
| <a id="idea-attributed-values"></a>attributed-values | 未训练 | 把 FFN 在词与前文之间的边际贡献分给原词，只有它的份额对后文可见。近似已有的值通路分流，线性时退化为无上下文的值，未训练。 [前作1](https://arxiv.org/abs/1801.05453) [前作2](https://arxiv.org/html/2603.07461v1#S2.SS1) | attention-induced-ffn　沿用寻址与内容分流及反事实前馈差分，把两种加入顺序的词贡献平均后只交给值通路。旧方案限制的是寻址，线性前馈下新分配完全忽略上下文。 |
| <a id="idea-edge-activation-witness"></a>edge-activation-witness | 未训练 | 记录移除或单独保留某条注意力边时神经元能否开启，供后层读取。新旧层关注位置的重合度限制信号强度，逐边存储又昂贵，故排除。 [前作1](https://aclanthology.org/2021.findings-acl.81/) [前作2](https://arxiv.org/abs/2405.18719) | source-challenge　比较单读某来源与剔除它时神经元是否跨零，由下一层沿新地址读取证据。旧对照在本层改赔率。保留旧边的额外效应受两次地址重合度限制，均匀时极小。 |
| <a id="idea-ffn-attention-support-screen"></a>ffn-attention-support-screen | 筛查／诊断 | 在固定投影下，只改变注意力来源最多能唤醒多少首层 FFN 单元？均值方向选源令 26.978% 转正。只改投一半权重时，逐单元理论上界为 4.746%。 [前作1](https://arxiv.org/abs/2309.04827) | ffn-active-depth-screen　固定投影只换可见来源，量化首层响应的可达上界。 |
| <a id="idea-ffn-commutator"></a>ffn-commutator | 筛查／诊断 | 把相邻词 FFN 变换按两种次序复合，取差写回。选出的强度为零，固定强度 0.05 使 CE 升高 0.000866。 [前作1](https://arxiv.org/abs/2404.05892) [前作2](https://arxiv.org/abs/2607.26775) | causal-shear-ffn　相邻词的两种 FFN 复合顺序产生差值。保持坐标不动也能改变计算次序。 |
| <a id="idea-ffn-response-path-screen"></a>ffn-response-path-screen | 筛查／诊断 | 按两种背景分别干预 FFN 神经元的开关、共同激活部分的幅度和相对比例。相对比例对 AttnRes 和零初速 Chord 分别占 54.35%、54.86%，Operator Probe 的开关占 58.25%。 | ffn-active-depth-screen　区分激活集合、总幅度和相对分量，解释神经元响应作用。 |
| <a id="idea-ffn-value-content-screen"></a>ffn-value-content-screen | 筛查／诊断 | 替换后四层前缀的值向量，恢复起始符后再补普通词的共同均值。三个强模型收回剩余损失的 50.04% 至 66.48%，共同成分重要。 | ffn-prefix-delivery-screen　将前缀值替换为共同均值并恢复起始符，测量内容缺失代价。 |
| <a id="idea-ffn-value-gate-screen"></a>ffn-value-gate-screen | 筛查／诊断 | 比较按查询动态缩放和固定幅度补偿前缀值向量。三个强模型的动态额外收益最多占 7.38%，低于 20% 门槛。 | ffn-value-content-screen　比较接收端门控与固定幅度补偿，分离值强度和方向。 |
| <a id="idea-source-challenge"></a>source-challenge | 筛查／诊断 | 由本层 FFN 对比一条来源和剔除它后的读数，修改注意力分配。一阶改善 0.00031，比直接重读多 0.00017，两项区间均含零，暂缓。 | edge-activation-witness　沿注意力来源执行去除前后的 FFN 反事实对照，完整响应差与只记开关的信息量不同。 |

<a id="local"></a>

## 前缀与局部变换

**同一组前馈特征是否应在所有前缀下使用相同阈值和坐标？**　查明哪一段输入决定斜率、折点和基底。先用固定折点、前缀矩或逆变换复现，再看额外信息。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-causal-shear-ffn"></a>causal-shear-ffn 59e72eee | 早停失败 | 把相邻词变换到共同坐标中运行 FFN，再逆变换写回。25% 改善 0.01865，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1410.8516) [前作2](https://arxiv.org/abs/2109.08668) 7750 步，CE 3.709281，对照 3.727936。 | prefix-frame-ffn　相邻词先做可逆剪切再运行 FFN，逆变换会跨位置回写。前缀决定的局部基变换可在各位置另行开关。 |
| <a id="idea-event-age-ffn"></a>event-age-ffn 073b0929 | 早停失败 | 给 FFN 神经元提供离上次学到的事件有多远的信息。25% 改善 0.00306，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1609.01704) [前作2](https://arxiv.org/abs/2405.18719) 7750 步，CE 3.724874，对照 3.727936。 | ffn-feature-innovation　跨词记录距上次神经元事件的时间，可固定局部响应趋势只改变事件间隔。 |
| <a id="idea-factorial-ffn"></a>factorial-ffn a5343327 | 早停失败 | 分别计算原词、累积上下文及其交互对同一 FFN 神经元的影响。25% 改善 0.01253，未达当次 0.05 门槛，早停。 [前作1](https://proceedings.mlr.press/v267/park25d.html) [前作2](https://arxiv.org/abs/2012.14913) 7750 步，CE 3.715402，对照 3.727936。 | lexical-mogrifier　在同一神经元分开评估原词、上下文与交叉项，可固定读取门单独去掉交叉响应。 |
| <a id="idea-ffn-feature-innovation"></a>ffn-feature-innovation a61108ac | 早停失败 | 让部分神经元报告本次响应偏离上一词局部趋势的程度。25% 落后 0.01342，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2109.08668) 7750 步，CE 3.741359，对照 3.727936。 | event-age-ffn　同一检测器对相邻词的响应变化成为新特征。固定事件间隔仍能改变变化幅度。 |
| <a id="idea-ffn-transition-binding"></a>ffn-transition-binding c374aaba | 早停失败 | 按前文中检测器与下一位置特征的关联调整 FFN 的输出方向。25% 改善 0.00849，未达当次 0.06 门槛，早停。 [前作1](https://aclanthology.org/2021.emnlp-main.446/) [前作2](https://aclanthology.org/2022.emnlp-main.661/) 7750 步，CE 3.719447，对照 3.727936。 | lexical-transition-operators　左侧检测器和下一位置特征的绑定改变 FFN 方向，来源不限同一个词，和按词估计后继可分别开关。 |
| <a id="idea-lexical-linearization"></a>lexical-linearization 79fba016 | 早停失败 | 让同一词元在所有语境中沿用固定的 FFN 激活集合和斜率。25% 落后 0.07551，未达当次 0.06 门槛，早停。 [前作1](https://aclanthology.org/W19-5211/) [前作2](https://aclanthology.org/2021.emnlp-main.446/) 7750 步，CE 3.803444，对照 3.727936。 | factorial-ffn　固定同词的 FFN 活跃集合与斜率。原词和上下文的响应分解本身并不锁定整流区间。 |
| <a id="idea-prefix-frame-ffn"></a>prefix-frame-ffn cf178638 | 早停失败 | 由文本前缀选取局部坐标，让 FFN 在该坐标里读写特征。25% 落后 0.00461，未达当次 0.06 门槛，早停。 [前作1](https://proceedings.mlr.press/v202/kaba23a.html) [前作2](https://arxiv.org/abs/2604.14430) 7750 步，CE 3.732549，对照 3.727936。 | causal-shear-ffn　用因果前缀决定本地 FFN 的坐标，逆变换在本地完成。相邻词剪切可在坐标变换之外进行。 |
| <a id="idea-word-innovation"></a>word-innovation 8f4d58a2 | 早停失败 | 让前一位置预测当前词的原始表示，突出词向量中超出预期的部分。25% 改善 0.00756，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1605.08104) [前作2](https://arxiv.org/abs/2602.14760) 7750 步，CE 3.720372，对照 3.727936。 | lexical-mogrifier　用上一词预测当前词表示，预测时还不知道真实词。原词与累计写入互调始于当前词可见之后。 |
| <a id="idea-empirical-hinge-ffn"></a>empirical-hinge-ffn | 待辨 | 用前文各词的预激活设定多个阈值，平均各阈值下的响应变化。枚举全部历史成本高，缩短窗口又接近已测方案，暂缓。 [前作1](https://arxiv.org/abs/1412.6830) [前作2](https://arxiv.org/abs/2003.10027) | ffn-feature-innovation　可先由历史分布决定激活折点，再对相邻位置的响应作差。固定折点或取消作差都保留另一项。 统一阈值窗口和零输入补偿，用低阶矩生成的折点替换完整历史折点。检查分布形状是否有独立贡献。 |
| <a id="idea-prefix-rigid-motion"></a>prefix-rigid-motion | 待辨 | 对每对通道用前文的写前和写后状态做配准，消去共同平移和旋转。各向同性的小更新下旋转只去掉约 0.098% 的能量，暂缓。 [前作1](https://arxiv.org/abs/2607.18348) [前作2](https://arxiv.org/html/2404.08801v1) | prefix-frame-ffn　前馈层可先换基并换回，随后独立扣除前缀共有运动。保持两处坐标相同时能分别取消。 保持前缀平移校正，只开关共同旋转，再与等角随机旋转比较。先看真实写入的改变量。 |
| <a id="idea-prefix-affine-compiler"></a>prefix-affine-compiler | 未训练 | 只看前文就确定每层如何对当前词向量做仿射变换。这样会使当前词无法即时改变注意力检索，尚无足够收益证据，暂存。 [前作1](https://arxiv.org/abs/2505.21749) [前作2](https://arxiv.org/abs/2411.19574) | lexical-linearization　同一批 FFN 斜率若只由前缀指定，便不能再按当前词锁定。两个控制源只能替换。把寻址也提前是可拆出的差异，需单独固定斜率检验，整案不再单列。 |
| <a id="idea-relative-thresholds"></a>relative-thresholds | 未训练 | 把当前预激活分别减去前文各词的预激活，再平均激活值。与历史阈值方案仅差一项统计量，响应率还随前缀增长，故排除。 [前作1](https://arxiv.org/html/2404.08801v1) [前作2](https://arxiv.org/pdf/2611.24963) | empirical-hinge-ffn　沿用历史预激活作折点，只删去零输入时的前缀均值项，改变历史梯度但保留当前导数。独立连续噪声到第 2048 词也有 99.95% 响应率。 |
| <a id="idea-lexical-alternative-screen"></a>lexical-alternative-screen | 筛查／诊断 | 用前一位置中层预测的替代词和实际词的向量差修正当前状态。选出的强度为零，固定强度 0.05 使 CE 升至 3.297433。 [前作1](https://arxiv.org/abs/2609.33405) [前作2](https://arxiv.org/abs/2602.14760) | word-innovation　沿用当前词相对上一步预期的差，只将预期来源换为中层替代词。 |
| <a id="idea-predictable-value-innovation-screen"></a>predictable-value-innovation-screen | 筛查／诊断 | 从首层值向量中扣除看到该词之前可预测的均值。完全扣除使 CE 升高 5.32783，保留原值更好。 [前作1](https://openreview.net/pdf?id=8P4V7V1cs4) [前作2](https://arxiv.org/abs/2609.38149) | word-innovation　按上一位置的预期扣除可预测成分，干预点从原词改成首层 V，仍检验同一创新项。 |

<a id="relations"></a>

## 相邻词和路径

**只保存每个词当下的值，会漏掉有用的关系和传播次序吗？**　固定两端内容和距离，改变中间词、经过的注意力次数或边的次序。能由固定间距的已有消息复现时归并。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-attention-path-count"></a>attention-path-count 8e42a4f9 | 早停失败 | 让后层区分信息经注意力转发的次数和直接到达的路径。25% 改善 0.01415，未达当次 0.05 门槛，早停。 [前作1](https://openreview.net/attachment?id=u6JLh0BO5h&name=pdf) [前作2](https://proceedings.mlr.press/v139/dong21a.html) 7750 步，CE 3.713790，对照 3.727936。 | routing-content-separation　必须记录实际经过几次注意力的路径贡献。按寻址或内容分流时，同一流仍可含多种路径长度。 |
| <a id="idea-burg-residual"></a>burg-residual 7ac086fa | 早停失败 | 让相邻片段的两个端点互相预测，只保留各自的预测误差。25% 改善 0.00124，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2611.21608) [前作2](https://arxiv.org/abs/2612.03907) 7750 步，CE 3.726693，对照 3.727936。 | depth-scattering　同时修正相邻词的前后预测误差。只有跨深度的暂存与释放时，不能访问左邻词的反向残差。 |
| <a id="idea-contrast-addresses"></a>contrast-addresses a64796cf | 早停失败 | 让注意力直接检索相邻片段的有向变化，保留原有词地址。25% 落后 0.00364，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2409.12924) [前作2](https://arxiv.org/abs/2606.06564) 7750 步，CE 3.731577，对照 3.727936。 | edge-analogy　地址改为相邻片段差，决定到哪里取值。值端用词对做类推可以单独开关。 |
| <a id="idea-dimer-ffn"></a>dimer-ffn af1fa3d9 | 早停失败 | 用互斥的相邻词配对更新短语切分，让 FFN 只补上重分段带来的变化。25% 落后 0.00753，未达当次 0.05 门槛，早停。 [前作1](https://aclanthology.org/P02-1001.pdf) [前作2](https://aclanthology.org/P19-1645/) 7750 步，CE 3.735462，对照 3.727936。 | causal-shear-ffn　互斥配对决定一词与哪位邻居构成短语，剪切变换本身不需要在两套分段之间择一。 |
| <a id="idea-edge-analogy"></a>edge-analogy 601d532a | 早停失败 | 用历史词对之间的变化类推当前词需要的内容。25% 落后 0.00541，未达当次 0.05 门槛，早停。 [前作1](https://proceedings.mlr.press/v202/alam23a/alam23a.pdf) [前作2](https://aclanthology.org/P19-1145/) 7750 步，CE 3.733342，对照 3.727936。 | contrast-addresses　从词对的有向变化生成值，给定相同检索地址也能更改送达内容。 |
| <a id="idea-interval-area-values"></a>interval-area-values 1581ddd0 | 早停失败 | 把来源和接收位置之间的有向路径面积加入值，传递中间词序。25% 落后 0.00140，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1803.02155) [前作2](https://arxiv.org/abs/2405.18719) 7750 步，CE 3.729333，对照 3.727936。 | depth-area　沿词序累积有向面积，再取来源到查询的区间。与深度面积共用数学量，但覆盖不同边，可分别开关。 |
| <a id="idea-lexical-signature-values"></a>lexical-signature-values 683a4773 | 未见优势 | 将最近三个词的顺序和组合关系编码到原有 VE 容量中。1B 比普通 VE 高 0.01444，短语编码未带来增益。 [前作1](https://doi.org/10.1017/S1351324921000206) [前作2](https://arxiv.org/abs/2608.29314) 1000013824 tokens，CE 3.244981，对照 3.230541，改善 -0.014440。 | 普通VE　在固定查表预算内为前三词的顺序与组合编码。与只取当前词的值表竞争同一容量，保留作受限配对。 |
| <a id="idea-projected-neighbor-pairs"></a>projected-neighbor-pairs | 待辨 | 按查询筛选前缀词，再读留下来的相邻词对。近高斯初始分数下，固定距离对照已解释 94.51% 的核能量，暂缓。 [前作1](https://aclanthology.org/P11-2011/) [前作2](https://aclanthology.org/D15-1180/) | edge-analogy　先按查询确定相邻边，再在选中边上计算类比。固定边集或改回普通值传递能分别关闭。 保持两端词和距离，替换中间词。若固定距离权重可复现，查询筛选没有独立作用。 |
| <a id="idea-adjacent-frame-prediction"></a>adjacent-frame-prediction | 未训练 | 用早层相邻词间的旋转预测晚层下一词的写入。相邻词变换类比已能构造同一算子，暂留跨层预测问题，不单列架构。 [前作1](https://proceedings.mlr.press/v202/alam23a.html) [前作2](https://arxiv.org/abs/2604.05030) | edge-analogy　把相邻词四元数变换限制到复平面，按前驱长度跨层汇合再定长即可求共同转角。跨层复用仍有区别，但含噪匀速例中正转胜过反转仍输给恒等。 |
| <a id="idea-edge-wedge"></a>edge-wedge | 未训练 | 把相邻词对编码为反对称矩阵，让注意力汇总后作用于当前词。单条关系也会丢失同向分量，存储还需扩宽，故排除。 [前作1](https://arxiv.org/abs/2612.14672) [前作2](https://arxiv.org/abs/2501.12352) | edge-analogy　按注意力汇合相邻词的反对称外积，再作用于当前方向。原四元数变换能从起点恢复终点，此处必丢平行分量，四维组还需传六个数。 |
| <a id="idea-path-position"></a>path-position | 未训练 | 沿文本依次累积每个词的反射变换，用区间内的变换编码相对位置。PaTH已在语言模型中采用该机制，故排除。 [前作1](https://arxiv.org/abs/2505.16381) | PaTH　沿文本累积逐词反射，把两位置间的复合变换写入相对位置注意力，PaTH 已采用同一机制。本地旋转查询沿深度积累变换，用于跨层读出。 |
| <a id="idea-sequence-allpass"></a>sequence-allpass | 未训练 | 让当前输出与上一词暂存量做能量守恒的混合，沿词序延迟交付。可化为受约束的状态空间递推，与跨层散射亦接近，未训练。 [前作1](https://arxiv.org/abs/2312.00752) | depth-scattering　同样正交混合写入与暂存量，但暂存来自上一词，可与同词跨层交付独立开关。沿词序的公式直接化为带受限直通项的对角选择性状态空间递推。 |
| <a id="idea-two-hop-veto"></a>two-hop-veto | 未训练 | 用上一层的两跳路径权重降低下一层直接读取原词的概率。同层两跳并不保证消息已经送达，稠密计算量还随长度立方增长，故排除。 [前作1](https://arxiv.org/abs/2112.00578) [前作2](https://aclanthology.org/2025.findings-emnlp.578.pdf) | common-antecedent-routing-screen　按同一层两条有向边的权重积惩罚下一层直读，近邻则比较两位置的共同来源。同层并行使中间词尚未送出新消息，两跳权重再高也不保证实际转述。 |
| <a id="idea-paired-source-index"></a>paired-source-index | 筛查／诊断 | 记录浅层两头同时读取的地址，供后层从一端回查另一端。验证 CE 升高 0.000011，与同头和错时对照的差异均不显著。 [前作1](https://proceedings.mlr.press/v119/katharopoulos20a.html) [前作2](https://arxiv.org/abs/2405.14831) | live-references　保留两头的联合地址并查找组合，单头边缘地址无法区分相同边缘下的不同配对。 |

<a id="attention"></a>

## 注意力如何分配

**注意力头独立选来源，再各取一次加权平均，信息够用吗？**　固定被选地址，查差异是来自候选约束、头间作用、归一化、估计偏差还是额外统计量。注意力白化须先排除已有同类方法。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-query-channel-attention"></a>query-channel-attention 6fdcbfae | 停止，缺验证 | 让查询和键共同调节按值通道归一化的注意力。40 步短测吞吐比只用键下降 6.1%，按要求撤下，未取得终点。 本次作业已停止。 | channel-normalized-attention　让查询也参与通道权重计算，仍按值通道分别归一化。覆盖原方案，不另计来源选择。 |
| <a id="idea-channel-normalized-attention"></a>channel-normalized-attention 2feb87dd | 对照不匹配 | 各个 value 通道独立归一化，改变同一来源对不同特征的影响。1B 验证 CE 3.261675，协议未匹配，缺少可靠的配对增益。 | 普通注意力　改变各值通道对来源的归一化分母，保留同一个因果来源集。区别于逐头只有一个来源分布。 |
| <a id="idea-counterfactual-key-normalization"></a>counterfactual-key-normalization 214434cf | 早停失败 | 用之前的查询估计每个键有多容易匹配，再校正当前寻址分数。25% 落后 0.01760，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1702.03859) [前作2](https://arxiv.org/abs/1601.04811) 7750 步，CE 3.745535，对照 3.727936。 | 普通注意力　按旧查询估计每个键的普遍吸引力，再改前向分数。可与仅改 QK 梯度的方案分开。 |
| <a id="idea-first-recipient"></a>first-recipient 9d1c053e | 早停失败 | 让先前查询取走的注意力质量影响后来查询能从同一位置取得的内容。25% 落后 0.00201，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/1601.04811) [前作2](https://arxiv.org/abs/2410.17980) 7750 步，CE 3.729941，对照 3.727936。 | depth-read-budget　预算按跨词检索的先后来扣，不按接收层分配。不同位置共享的历史容量无法由深度预算恢复。 |
| <a id="idea-head-demixing"></a>head-demixing 2f0f57ad | 早停失败 | 根据多头在来源上的重叠程度，联合估计每头应取回的内容。第 6,250 步落后 0.00129，提前终止。 [前作1](https://arxiv.org/abs/2003.02436) [前作2](https://arxiv.org/abs/2405.08553) 204800000 tokens，CE 3.746209，对照 3.744918，改善 -0.001291。 | source-covariance　按头间地址重叠消除重复值。单头保留特征协方差仍不能提供两头的来源重合度。 |
| <a id="idea-sigma-depth"></a>sigma-depth 0f365919 | 早停失败 | 用两个有方向的采样点传播每个词的均值与秩一协方差。25% 改善 0.00533，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2512.24880) 7750 步，CE 3.722608，对照 3.727936。 | residual-mechanisms　提供均值和方差时要对两次非线性分支求值。只对残差做线性流间混合不能恢复双点的非线性矩。 |
| <a id="idea-source-covariance"></a>source-covariance e1bbbd96 | 早停失败 | 在均值外传递同一注意力来源中多个特征共同变化的信息。25% 改善 0.00828，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1803.10963) [前作2](https://arxiv.org/abs/2602.04941) 7750 步，CE 3.719651，对照 3.727936。 | early-moments　在均值之外传递同一来源的联合二阶矩，保留跨特征项。与逐通道方差属于同一统计量扩展。 |
| <a id="idea-prefix-qk-whitening"></a>prefix-qk-whitening | 不单列 | 根据截至当前位置的协方差动态白化查询和键。已有白化注意力近例，逐位置精确求逆开销高，暂缓。 [前作1](https://openreview.net/pdf/23fd75f9cbd63b3818e4d53e70b607ca9c35a0cf.pdf) | early-moments　白化 QK 与传递 V 的二阶矩可以并用。与已有 Whitened Self-Attention 则仍共用白化步骤，逐前缀更新的独立作用未分离。 用固定协方差替换逐位置协方差，保留相同缩放和正则化。分离动态统计与普通白化作用。 |
| <a id="idea-word-correlated-attention"></a>word-correlated-attention | 待辨 | 给同词的多次出现设共享误差，推导最小方差注意力。精确等于按该词总质量修正分数，不抑制所有位置的共同偏移，暂缓。 [前作1](https://arxiv.org/abs/2504.09663) [前作2](https://arxiv.org/abs/2610.08578) | channel-normalized-attention　可以先施加同词共享偏置，再按值通道归一化。分别去掉词身份和通道差异，只保留另一项。 保持总权重分布，打乱同词身份。用不看词身份的高权重惩罚匹配变化幅度。 |
| <a id="idea-early-jensen"></a>early-jensen | 早期研究与议题 | 给注意力均值补上先做 SiLU 再平均与先平均再做 SiLU 的差值。旧 H200 融合内核短测较同后端基线增加 17.41% 步时，路线已停止。 | early-moments　比较非线性在均值前后的差，提取来源分散程度。与方差同属传递均值外统计量，数值不等价。 |
| <a id="idea-early-jensen-abs"></a>early-jensen-abs | 早期研究与议题 | 用绝对值的加权均值减去均值的绝对值，单独投影正负抵消量。旧 10B 训练已完成并退役，零点附近的舍入会改变梯度符号。 | early-moments　将非线性换为绝对值以测抵消量，复用相同的先后求平均路径。 |
| <a id="idea-early-moments"></a>early-moments | 早期研究与议题 | 让各头在加权均值之外传递值向量的二阶矩或方差。旧 H200 融合方差版比同后端基线增加 12.76% 步时，路线已停止。 | source-covariance　同一词值的加权均值不变时还能传递离散程度。将方差、高阶矩和 Jensen 差归为同族。 |
| <a id="idea-early-variance-third"></a>early-variance-third | 早期研究与议题 | 给注意力均值和方差增加带符号的三阶中心矩，各自独立投影。旧训练提前停止，最后留档约 8.90B 词元，未跑满 10B。 | early-moments　在均值和方差外再投影三阶矩，信息阶数增加但沿用同一来源统计路径。 |
| <a id="idea-covariance-local-regression"></a>covariance-local-regression | 未训练 | 用上下文协方差做局部线性拟合，替代注意力加权平均。Parallax已在两种规模的语言模型中预训练，不再重复。 [前作1](https://arxiv.org/abs/2605.29157) [前作2](https://arxiv.org/abs/2511.00907) | Parallax　用上下文协方差拟合局部线性读数。原有二阶矩方案只把离散程度交给后层，局部回归本身已有 Parallax 两种规模的预训练对照。 |
| <a id="idea-projective-token-sign"></a>projective-token-sign | 未训练 | 同时提供键值及其相反数，让旧词翻转符号后传出的信息不变。注意力公式与已有双极注意力预训练完全一致，故排除。 [前作1](https://arxiv.org/abs/2312.02339) | Symmetric Bipolar Attention　每个键值同时提供正负两份，共用归一化后权重恰为双曲正弦除以双曲余弦之和。已有 125M 因果预训练对照，另加奇函数前馈层缺少独立依据。 |
| <a id="idea-residual-calibration"></a>residual-calibration | 未训练 | 让多个注意力头按写入后残差的共同约束调整各自来源权重。可化成局部岭回归，仍需验证真实写入变化能否超过各头独立约束。 [前作1](https://arxiv.org/html/2605.29157v1) [前作2](https://arxiv.org/html/2511.00907v1) | covariance-local-regression　将各头来源展开成元组后，联合修正恰是沿总写入一个方向的局部岭回归。另一头方差可改变本头概率，但候选全带相同偏移时修正为零。 |
| <a id="idea-common-antecedent-routing-screen"></a>common-antecedent-routing-screen | 筛查／诊断 | 根据上一层两个位置所读来源的重叠调整下一层注意力。比稠密基准高 0.031486 CE，与同距离打乱的差异也不显著。 [前作1](https://aclanthology.org/2020.acl-main.385/) [前作2](https://aclanthology.org/2021.findings-acl.81/) | two-hop-veto　比较两条检索路径是否共有前驱。抑制已转发的单条边是不同条件，需分别匹配来源和距离。 |
| <a id="idea-pair-innovations"></a>pair-innovations | 筛查／诊断 | 按两头所读来源的共同重现程度分解相关矩阵，传递旧读者的值。验证 CE 上升 0.000096，与三项对照的差异均不显著。 [前作1](https://arxiv.org/pdf/2302.10322) [前作2](https://arxiv.org/pdf/2611.23896) | head-demixing　根据两头共同重现的来源校正相关分量。与多头消除重复信息共用来源重合统计。 |
| <a id="idea-paired-head-source-exclusion-screen"></a>paired-head-source-exclusion-screen | 筛查／诊断 | 联合计算成对注意力头的来源概率，禁止两头同时读取同一位置。16 行验证 CE 从 3.354635 升至 3.394794，逐行变差。 [前作1](https://aclanthology.org/D18-1317/) [前作2](https://arxiv.org/abs/2009.09364) | head-demixing　对成对来源施加互斥后再取边缘分布，直接改变支持集。已有头间线性消混没有禁止同址。 |
| <a id="idea-value-direction-coherence-screen"></a>value-direction-coherence-screen | 筛查／诊断 | 维持各来源的转角，改变 V 扰动在各位置是否同向。同向多损失 0.01037–0.01578 CE，接收位置输出变化能量为 11.79–13.14 倍。 | ffn-value-content-screen　共同改变多个来源的 V 方向，测量同步扰动的代价。 |
| <a id="idea-value-receiver-matched-screen"></a>value-receiver-matched-screen | 筛查／诊断 | 对每个接收词匹配干预长度，再比较原词与随机方向。同向差的绝对值缩至原来的 2.2% 以内。原词特异性只在两个模型达到 0.002。 [前作1](https://arxiv.org/abs/2602.11169) | value-direction-coherence-screen　逐接收位置匹配写入幅度后再测原词方向的影响。 |

<a id="positions"></a>

## 距离与边界

**词序号能否充分表示两个位置的真实距离和可用范围？**　固定可见集合后替换坐标，再固定坐标改变可见集合。把行首、近邻与远处来源分别核对。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-lexical-affine-values"></a>lexical-affine-values b5077fd6 | 早停失败 | 按发送词和接收词的相对仿射变换调整注意力内容。25% 改善 0.00386，未达当次 0.03 门槛，早停。 [前作1](https://arxiv.org/abs/2606.11275) [前作2](https://aclanthology.org/2025.acl-long.1375/) 7750 步，CE 3.724077，对照 3.727936。 | lexical-residual-rotation　用发送和接收词构成相对变换，作用于注意力值。仅由当前词旋转本地残差无法区分各来源词。 |
| <a id="idea-mention-origin"></a>mention-origin bb1efe7a | 早停失败 | 让重复出现的词借用上一次提及的位置来计算相对距离。25% 落后 0.00112，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2405.18719) [前作2](https://arxiv.org/abs/2511.17388) 7750 步，CE 3.729058，对照 3.727936。 | 相对位置编码　重复词借用前次提及的位置改变旋转距离，可保持键和值不变只换距离。 |
| <a id="idea-early-context"></a>early-context | 早期研究与议题 | 固定每步 32768 个词元，比较全注意力模型在四种上下文长度下的吞吐。从 2K 到 16K，普通模型和 mHC 步时分别增加 38.4% 和 20.7%。 | 普通注意力　固定词元吞吐预算改变上下文长度，只计时与评测，不增模型机制。 |
| <a id="idea-learn-window-endpoints"></a>learn-window-endpoints | 未训练 | 让每个位置学出两个边界，决定注意力访问哪一段前文。可微窗口研究已有对应语言建模实验，暂不重复。 [前作1](https://aclanthology.org/2020.acl-main.589.pdf) | Differentiable Window　每个查询分别学习左右边界，用两端共同限定可读位置。原论文表 6 已比较语言建模效果，仅换训练配方无法分离新增作用。 |
| <a id="idea-relative-value-rotation"></a>relative-value-rotation | 未训练 | 按传递距离旋转注意力的值向量，让同一来源在远近位置提供不同方向。RoVE已有因果语言建模实验，仅换频率不另立项。 [前作1](https://arxiv.org/abs/2606.11275) | RoVE　保留查询和键的寻址，在传值时按接收词与来源的相对距离旋转值向量。RoVE 已检验这一操作，单换频率仍保留同一读法。 |
| <a id="idea-attention-source-position-screen"></a>attention-source-position-screen | 筛查／诊断 | 把上一层所读来源的旋转位置矩混入当前键的位置。验证 CE 上升 0.000266，真实来源未优于交换来源。 [前作1](https://aclanthology.org/2020.acl-main.385/) [前作2](https://arxiv.org/abs/2606.11275) | mention-origin　读此前注意力来源的位置矩，和用上次同词位置替代距离需要不同的前文信号。 |
| <a id="idea-bos-competition-distance-screen"></a>bos-competition-distance-screen | 筛查／诊断 | 改变行首权重的竞争来自哪里？近 32 个历史位置项占 vanilla 与零初速 Chord 干预损失差的 82.7%，含近邻内与近远间竞争。 [前作1](https://arxiv.org/abs/2605.08453) | bos-competition-screen　固定非行首内容，分解行首概率对近邻与远处的依赖，接续行首检验。 |
| <a id="idea-bos-competition-groups-screen"></a>bos-competition-groups-screen | 筛查／诊断 | 近邻项有多少来自近远两组的总权重差？近远组间占近邻干预损失差的 76.8%，固定预测比例复核为 77.4%。 [前作1](https://arxiv.org/abs/2410.10781) | bos-competition-distance-screen　在上次的近邻项内再分配组内与组间作用，不能重复计成另一种改进。 |
| <a id="idea-bos-competition-screen"></a>bos-competition-screen | 筛查／诊断 | 将行首的内容和权重分开，再检验其他词的竞争信息。内容贡献更大。用行首相对分数预测其他词竞争量，vanilla 损失比零初速 Chord 多 0.009996。 [前作1](https://arxiv.org/abs/2410.10781) [前作2](https://proceedings.nips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html) | 普通注意力　把行首占用权重与发送内容拆开，分项结果只解释冻结模型。 |
| <a id="idea-bos-outside-window-screen"></a>bos-outside-window-screen | 筛查／诊断 | 短窗外的行首和普通旧词分别改变多少预测？两项判据未过。native 相对 VE 的优势窗前为 0.065881，越窗后只扩大 0.006610，区间跨零。 | bos-competition-screen　调整可见窗口同时区分行首和普通词内容，筛查是否依赖行首出窗。 |
| <a id="idea-byte-span-rotary-screen"></a>byte-span-rotary-screen | 筛查／诊断 | 按 BPE 词元的字节跨度平均旋转位置编码。全量替换使验证 CE 从 3.292715 升至 3.449853，选点保留原模型。 [前作1](https://aclanthology.org/2024.findings-naacl.202/) [前作2](https://arxiv.org/abs/2104.09864) | mention-origin　按词片字节跨度积分旋转，改变的是词内位置。按提及重定位可在保留跨度时切换。 |

<a id="memory"></a>

## 可修改的前文

**一个词算完后，后文是否只能读取它当时留下的表示？**　分开看修改旧地址、修改旧内容、把上一位置的高层信息前送和重用指针。是否真的改变下一次可取的值？

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-address-value-swap"></a>address-value-swap 3abd2923 | 早停失败 | 局部注意力取走内容后，把接收词的值写回原地址，供后续全局检索。25% 落后 0.00382，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/abs/2406.06484) [前作2](https://arxiv.org/html/2502.10297v1) 7750 步，CE 3.731760，对照 3.727936。 | live-references　取走内容后回写原地址会改变下一次可取的值。只复用旧索引不会改变存储，可独立取消回写。 |
| <a id="idea-live-references"></a>live-references 38b8d4d8 | 早停失败 | 保留浅层的访问地址，让后层沿旧地址更新已取回的内容。25% 落后 0.00104，未达当次 0.05 门槛，早停。 [前作1](https://arxiv.org/pdf/2110.06821#page=5) [前作2](https://arxiv.org/abs/2102.12702) 7750 步，CE 3.728980，对照 3.727936。 | address-value-swap　旧检索保留地址并按该地址再取新内容，写回源地址则改变存储。两步可独立取消。 |
| <a id="idea-early-archive-lookback-cross-attention-20261102"></a>early-archive-lookback-cross-attention-20261102 | 早期研究与议题 | 用新片段的跨段注意力修订上一片段的末层状态，仅供后文读取。旧版在第 109,500 步留档后停止，新版未通过验证。 | early-archive-lookback-embedding-recompute-20261102　读完新片段后修订上一片段，让后文读取修订结果。反馈到下一词输入不要求改写前段记忆。 |
| <a id="idea-early-archive-lookback-embedding-recompute-20261102"></a>early-archive-lookback-embedding-recompute-20261102 | 早期研究与议题 | 读完后一片段，再从前一片段的原词向量重算逐层记忆。旧版通过验证，正式训练在首次回传权重前停止，后续改用末层输出。 | early-archive-lookback-cross-attention-20261102　从旧词向量重算而非只修订末层，替换的是同一个片段记忆刷新步骤。 |
| <a id="idea-early-archive-lookback-lastkv-blend-20261102"></a>early-archive-lookback-lastkv-blend-20261102 | 早期研究与议题 | 让各层复用远处片段的末层键值，按头混合近邻片段的本层与末层键值。旧训练在约 2.10B 词元后因恢复时记录冲突中断，随后退役。 | early-archive-lookback-cross-attention-20261102　用远处片段末层键值和近处来源的混合替代全量重算，仍在改写跨段可读的旧记忆。 |
| <a id="idea-early-archive-lookback-layerwise-kv-20261102"></a>early-archive-lookback-layerwise-kv-20261102 | 早期研究与议题 | 从上一片段的末层状态重算，给不同深度分别保留历史键值。旧版在第 7039 步留档，后续改用共享投影，未跑满 10B。 | early-archive-lookback-cross-attention-20261102　由末层向各层分别重建旧片段键值。与共享投影竞争同一历史缓存替换操作。 |
| <a id="idea-early-archive-lookback-shared-projection-20261102"></a>early-archive-lookback-shared-projection-20261102 | 早期研究与议题 | 用跨层共享的两个矩阵投影片段末层状态，重算后替换历史记忆。旧训练提前停止，未回传持久权重，后续改用已有键值。 | early-archive-lookback-cross-attention-20261102　跨层共享键值投影压低重算成本，读写时机和可见的历史片段不变。 |
| <a id="idea-early-latent-feedback"></a>early-latent-feedback | 早期研究与议题 | 把前一位置的顶层状态反馈给下一轮输入，截断跨轮梯度。旧 10B 模型用四轮前向评估，验证 CE 为 3.11767。 | lexical-mogrifier　将上一词顶层状态送到当前输入，需跨位置缓存。原词和累计写入互调可以没有这条边。 |
| <a id="idea-early-layer-feedback"></a>early-layer-feedback | 早期研究与议题 | 让当前词向量查询前一位置的各层输出，按内容选择反馈。旧 10B 四轮评估验证 CE 为 3.10766，比只反馈顶层低 0.01001。 | early-attnres　反馈位置不变，新增按内容选择前一词各层的来源。将跨词反馈与跨层选择分开记录。 |
| <a id="idea-question-long-memory"></a>question-long-memory | 早期研究与议题 | 比较逐位置检索与固定容量压缩，检查早期低权重信息能否在后文重新发挥作用。已有缓存淘汰与递归记忆研究，本地未做该项对照。 [前作1](https://arxiv.org/abs/2401.06104) [前作2](https://arxiv.org/abs/2412.06464) | early-archive-lookback-cross-attention-20261102　缓存淘汰、递归压缩等多种机制可能解决同一问题，旧片段更新另列。 |
| <a id="idea-arithmetic-feedback"></a>arithmetic-feedback | 未训练 | 将真实词在上一步预测中的概率区间嵌入下一步状态。历史影响随各步真实词概率的乘积迅速衰减，暂不采用。 [前作1](https://arxiv.org/abs/2003.13600) [前作2](https://arxiv.org/abs/2404.03626) | forecast-copula-screen　把旧状态嵌进上一步预测给真词分配的区间，反馈给后层。交换竞争词可改变状态，但旧信息按真词概率连乘衰减，普通词表次序也缺少语义依据。 |
| <a id="idea-hidden-state-optimization"></a>hidden-state-optimization | 未训练 | 观察到真实后继后，用预测误差的梯度修订旧缓存表示。HSO已在推理中检验该机制，暂缺有独立价值的从零训练对照。 [前作1](https://aclanthology.org/2021.findings-emnlp.346/) | HSO　后继揭晓后用已发生的损失梯度修订历史缓存状态，临时读出方案更新的是参数。HSO 已验证推理时改缓存的操作，当前未给出独立的预训练配对。 |
| <a id="idea-online-fast-readout"></a>online-fast-readout | 未训练 | 用文档内已揭晓后继的预测梯度更新临时词表头。快速权重语言模型已用线性注意力实现同类更新，只改矩阵位置不再立项。 [前作1](https://aclanthology.org/2022.emnlp-main.661/) | Meta-Learning Fast Weight Language Models　用已揭晓后继的梯度更新文档内临时读出矩阵。已有快权重语言模型可将这类更新写成线性注意力，换更新位置未形成新的预测。 |
| <a id="idea-retroactive-key"></a>retroactive-key | 未训练 | 读到新词后修订旧位置的注意力键，让后文按更新后的词义检索。CASTLE已在现代语言模型训练中检验该机制，不再重复。 [前作1](https://arxiv.org/abs/2509.07301) | CASTLE　新词到达后修订历史键，改变后文查找旧位置的概率。CASTLE 已检验该操作，另可固定键只改历史值，隔离检索地址与所传内容。 |
| <a id="idea-sequence-stack"></a>sequence-stack | 未训练 | 沿词序学习压栈、出栈和读栈，保存尚未完成的结构。StackTrans已做对应的因果语言建模实验，不再重复。 [前作1](https://proceedings.neurips.cc/paper_files/paper/2025/file/84c6c76526783f4afd82687829d3aa97-Paper-Conference.pdf) | depth-stack　沿词序压栈、出栈和读栈，保存前文尚未完成的结构。深度栈只挂起当前词的层内状态，两者可独立打开，StackTrans 已测词序栈。 |
| <a id="idea-document-readout-rotation-screen"></a>document-readout-rotation-screen | 筛查／诊断 | 用同一文档上一块的状态和预测梯度旋转输出坐标。选出的角度为零，固定旋转 0.3 弧度使 CE 升至 4.067667。 [前作1](https://proceedings.mlr.press/v80/krause18a.html) | online-fast-readout　根据前一段的误差调整临时词表头，限定更新为旋转。零角度回到固定头。 |
| <a id="idea-past-forecast-path-screen"></a>past-forecast-path-screen | 筛查／诊断 | 让连续 16 次预测沿同一条历史概率轨迹取值。选出的混合权重为零，按轨迹复制已出现的词反而改善 0.001661 CE。 [前作1](https://arxiv.org/abs/1612.04426) [前作2](https://arxiv.org/abs/1911.00172) | forecast-copula-screen　匹配长段历史预测轨迹来复用后继，单步的分箱转移不能区分相同尾端的不同路径。 |
| <a id="idea-retrospective-value-revision-screen"></a>retrospective-value-revision-screen | 筛查／诊断 | 用已观察文本的损失梯度修订末层历史值向量。强度 0.15 使已读段 CE 降低 0.61213，随后 32 词反升 0.01218。 [前作1](https://arxiv.org/abs/2603.13875) [前作2](https://proceedings.mlr.press/v80/krause18a.html) | hidden-state-optimization　由已读段损失梯度回改旧状态，限定为末层 V，重算对象更小但沿用历史状态优化。 |

<a id="recurrence"></a>

## 复现与后继

**相同或相似的词再次出现时，怎样的局部经历值得保留？**　固定可见键和出现次数。替换最近一次、全计数与二值联结，另查新旧词分流或角色偏置是否独立贡献。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-lexical-transition-operators"></a>lexical-transition-operators f2508c42 | 早停失败 | 从当前文档里同一词的既往用例估计左侧语境与后继变化的关系。25% 落后 0.00257，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2501.12352) [前作2](https://arxiv.org/abs/2605.29157) 7750 步，CE 3.730509，对照 3.727936。 | suffix-alignment　给同词前后语境拟合转移算子，不依赖后缀字符串匹配。可固定词型只交换左侧语境。 |
| <a id="idea-ngram-activation-response"></a>ngram-activation-response a8967945 | 早停失败 | 用局部短语调节 FFN 神经元面对上下文时的响应曲线。25% 改善 0.00549，未达当次 0.03 门槛，早停。 [前作1](https://arxiv.org/abs/2601.07372) [前作2](https://arxiv.org/abs/2502.01637) 7750 步，CE 3.722445，对照 3.727936。 | lexical-linearization　用局部词组改变 FFN 响应曲线，允许相同当前词拥有不同斜率，独立于冻结同词激活集合。 |
| <a id="idea-role-odds"></a>role-odds | 不单列 | 用文档内角色转移计数的对数交叉比校正后继词。可归约为本角色后继分布和共享偏置，暂缓。 [前作1](https://aclanthology.org/J92-4003/) [前作2](https://aclanthology.org/W97-0309/) | transition-contrasts　从词对换成软角色仍在计算转移交叉比。跨行项精确折回共享候选偏置，额外的角色相互作用尚无剩余项。 保持本行转移分布，删去共享候选偏置。若精确还原全部差异，跨角色解释应撤下。 |
| <a id="idea-recent-dictionary"></a>recent-dictionary | 待辨 | 先判断后继是否重现，再从每类词最后一次用例中取词。只留最近用例的缓存比保留全部计数的CE高0.24099，暂缓。 [前作1](https://arxiv.org/abs/2610.19247) | willshaw-prefix　仅保留新旧词分流作为问题。该分流可放在最近用例或二值联结之前，分别关闭分流与二值写入。 分别切换新旧词分流和仅保留最近用例。已有证据只比较了缓存保留策略。 |
| <a id="idea-sibling-evidence"></a>sibling-evidence | 待辨 | 用上下文树另一支中后继是否可预测，判断当前分支需匹配多少历史。标量反例可区分，重复四遍后差距小于 0.001，长前缀接近分组线性注意力，暂缓。 [前作1](https://arxiv.org/abs/2006.16236) [前作2](https://arxiv.org/abs/2106.03023) | role-odds　角色偏置可在树分裂选择后加入。固定偏置和本路均值，只扰乱兄弟分支仍可能改变路径选择。 固定当前分支的计数和均值，只扰乱兄弟分支的后继，检查多次重复后能否继续区分。 |
| <a id="idea-willshaw-prefix"></a>willshaw-prefix | 待辨 | 用二值连接记录前词与后继的特征是否共同出现，重复出现不再加权。多个真实后继会得到相同票数，无法利用频次区分，暂缓。 [前作1](https://arxiv.org/abs/2609.25802) | recent-dictionary　仅保留二值联结与计数的区别。在相同的复现分支内替换储存规则，无需改变新旧词判断。 以同一组键值对照二值置位和计数。固定键复现次数，分别比较唯一后继与多个后继。 |
| <a id="idea-question-in-context-learning"></a>question-in-context-learning | 早期研究与议题 | 改变示例与训练先验的一致程度，检验模型如何在上下文证据和旧规则之间取舍。已有先验遗忘与过拟合研究，本地未单独实测。 [前作1](https://arxiv.org/abs/2208.01066) [前作2](https://arxiv.org/abs/2506.17859) | question-algorithmic-generalization　研究演示证据和训练先验的冲突；未固定一种可和主干独立开关的更新。 |
| <a id="idea-return-block-exchangeability"></a>return-block-exchangeability | 未训练 | 保持转移计数和当前词的左邻词，重排各次回返片段来预测后继。训练片上相对等比例计数缓存的改善上限为0.04595，故排除。 [前作1](https://arxiv.org/abs/1612.04426) [前作2](https://arxiv.org/abs/2411.00066) | continuation-witness-diversity　重排相邻两次同词之间的完整片段，等权时恢复逐次计数。再锁当前左邻词，128 行训练片上相对等比例计数缓存的事后改善上界仅 0.04595。 |
| <a id="idea-branch-history"></a>branch-history | 筛查／诊断 | 让不同词对按后继重复模式共用二位计数器。相比各自计数，后继类别 CE 降低 0.001120，通过语料筛查。 [前作1](https://doi.org/10.1145/123465.123475) [前作2](https://arxiv.org/abs/1612.04426) | recent-dictionary　多个词对共享小计数器，和仅存各词最后一个后继的缓存使用不同历史统计。 |
| <a id="idea-branch-history-logits-screen"></a>branch-history-logits-screen | 筛查／诊断 | 用共享重复计数器给冻结模型的下一词分数加偏置。比私有计数只改善 0.000059 CE，区间跨零，排除固定偏置。 | branch-history　把共享计数器用于下一词分数，接续同一计数规则的语料诊断。 |
| <a id="idea-continuation-witness-diversity"></a>continuation-witness-diversity | 筛查／诊断 | 按左侧前驱的重复程度给历史后继选票打折。选出的折扣指数为零，竞争位置的条件 CE 仍为 1.698177，未见收益。 [前作1](https://aclanthology.org/P96-1041/) [前作2](https://arxiv.org/abs/2609.25802) | recent-dictionary　以不同左邻词的多样性折扣重复选票，保留全部候选时仍可单独关闭折扣。 |
| <a id="idea-latest-type-memory-screen"></a>latest-type-memory-screen | 筛查／诊断 | 比较按词只存最近后继和保存全部后继计数。16 行训练文本上计数全部胜出，缓存 CE 从 7.36311 降至 7.12212。 | recent-dictionary　只存每词最近用例与保留全计数的语料配对，为缓存设计提供反例。 |
| <a id="idea-recency-alphabet-screen"></a>recency-alphabet-screen | 筛查／诊断 | 按文档中的最近出现次序给词重新编号，再拟合计数模型。三元 CE 比固定词号高 1.208371，未通过语料筛查。 [前作1](https://aclanthology.org/P17-1137/) [前作2](https://aclanthology.org/2024.emnlp-main.1053/) | recent-dictionary　将词号改成最近使用名次来估计序列，重新编号可与保留多少历史用例独立控制。 |
| <a id="idea-role-duration"></a>role-duration | 筛查／诊断 | 比较角色的分龄退出率和同均值几何分布，用来预测罕见词之后的角色。高置信转移仅占 2.76%，冻结第三块注入使整词 CE 上升 0.000008，暂缓。 [前作1](https://aclanthology.org/P15-1171/) [前作2](https://aclanthology.org/2022.sigmorphon-1.5/) | role-odds　估计角色停留时长与退出概率。只看转移表会丢掉已在当前角色持续了多久。 |
| <a id="idea-successor-confusion"></a>successor-confusion | 筛查／诊断 | 让出现过相同后继的语境共享其他后继统计。冻结验证 CE 改善 0.003069，通过统计检验，但固定混合的改善上界仅 0.003476。 [前作1](https://doi.org/10.1109/ICASSP.1992.225947) [前作2](https://arxiv.org/abs/2408.15417) | continuation-witness-diversity　用共享后继联结不同前驱，允许一对未直接出现的词获得质量。只折扣重复历史投票无法产生新边。 |
| <a id="idea-transition-contrasts"></a>transition-contrasts | 筛查／诊断 | 在词对图中检查移除同词对重复边后仍可形成的闭环。262,144 个位置仅 1.57% 支持异词对对比，覆盖不足。 [前作1](https://doi.org/10.1111/j.2517-6161.1975.tb01532.x) [前作2](https://arxiv.org/abs/1608.01532) | role-odds　只查词对图中可以比较的独立转移，衡量交叉比的覆盖限制。 |
| <a id="idea-unused-word-forecast-screen"></a>unused-word-forecast-screen | 筛查／诊断 | 将两份旧二元预测中未解释当前词的一份留给下一词。比仅用最新预测改善 0.236254 CE，但等权混合再好 0.090997。 [前作1](https://arxiv.org/abs/2404.19737) [前作2](https://arxiv.org/abs/2508.19228) | past-forecast-path-screen　在两个旧预测中选出对当前词解释较少的一份，重新用于后续判断。历史轨迹匹配不做这种排除。 |

<a id="patterns"></a>

## 可复用的片段

**匹配过去的上下文，应当要求整段词面完全相同吗？**　把近似后缀、模式重命名与见证数量分开检验。在匹配集合相同时仅改变专家采信程度属于另一个操作。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-lexical-horn"></a>lexical-horn 4c408ffd | 已撤回 | 用原词限定双前件规则，多轮推导新特征。已按用户要求撤回。初次通过 13 项 GPU 测试和 40 步短测，正式 0 步。 [前作1](https://arxiv.org/abs/2609.06235) [前作2](https://proceedings.mlr.press/v119/mei20a.html) | lexical-mogrifier　两个前件同时成立时产生新通道，推论还能成为下一轮的前件。乘性调制不能从双零通道产生该项。未正式训练。 |
| <a id="idea-suffix-alignment"></a>suffix-alignment beb46aad | 早停失败 | 允许匹配历史后缀时出现插词和漏词，利用近似复现的续文。第 5,000 步改善 0.00030，提前终止。 [前作1](https://arxiv.org/html/2411.00066v2) [前作2](https://arxiv.org/html/2504.00927v1) 163840000 tokens，CE 3.783791，对照 3.784088，改善 +0.000297。 | suffix-expert-evidence　允许插入和缺失来找历史后缀，改变匹配到的用例集合。专家是否采信该集合可单独决定。 |
| <a id="idea-suffix-expert-evidence"></a>suffix-expert-evidence 534e9270 | 早停失败 | 按当前文档中两种预测的得失，动态决定是否利用历史后缀的续写。25% 改善 0.00519，未达当次 0.03 门槛，早停。 [前作1](https://arxiv.org/abs/2411.00066) [前作2](https://doi.org/10.1162/tacl_a_00371) 7750 步，CE 3.722741，对照 3.727936。 | suffix-alignment　按此前预测得失改变后缀专家的混合比例。固定候选集后仍能独立改变采信权重。 |
| <a id="idea-question-algorithmic-generalization"></a>question-algorithmic-generalization | 早期研究与议题 | 分别改变计算步数、状态容量和输入访问方式，检验短题学到的规则能否迁移到长题。目前只整理了区分这些限制的研究方案。 [前作1](https://arxiv.org/abs/2510.04871) [前作2](https://arxiv.org/abs/2609.39967) | question-curriculum　划分长度外推问题及访问、容量、步数三种干预。不能把研究问题按单一训练机制计数。 |
| <a id="idea-renamed-template-continuation-screen"></a>renamed-template-continuation-screen | 筛查／诊断 | 识别历史片段的变量重命名关系，用新绑定预测后继。仅 12 个目标命中建议，预知答案时全体验证 CE 改善上界也仅 0.000255。 [前作1](https://arxiv.org/abs/2504.03022) | suffix-alignment　需要变量身份的一致重命名，普通后缀的增删代价不保证同一变量重复绑定。 |
| <a id="idea-suffix-group-calibration"></a>suffix-group-calibration | 筛查／诊断 | 按相同短后缀把多个上下文合并监督，校准下一词分布。冻结读出胜过两种拟合对照，仍不及原模型，未训练。 [前作1](https://aclanthology.org/2024.findings-acl.717/) | context-assignment　聚合同后缀样本检验条件分布校准，原记录是冻结读出筛查。未取得独立训练结果。 |
| <a id="idea-suspended-continuation-screen"></a>suspended-continuation-screen | 筛查／诊断 | 在右括号后接回左括号外的二元预测。只覆盖 0.266% 的位置，整体 CE 改善 0.002661，低于读取括号内末词。 [前作1](https://aclanthology.org/2023.emnlp-main.195/) [前作2](https://aclanthology.org/2022.tacl-1.81/) | sequence-stack　按明确括号边界恢复外层的后继预测。可固定边界而不用学习完整的状态栈。 |

<a id="granularity"></a>

## 词元粒度

**固定分词是否适合每层表示与每次监督？**　固定原文字节串，分别改变分词支持、词内结构与梯度分配，保持预测目标可对照。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-merge-family-credit"></a>merge-family-credit 73d86d0e | 早停失败 | 按 BPE 合并时的共同成分，在相关词元之间传递训练误差信号。25% 改善 0.01691，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1607.04606) [前作2](https://arxiv.org/abs/1411.4166) 7750 步，CE 3.711029，对照 3.727936。 | 输入词表优化　按 BPE 共享组成传递误差，前向用原始查表。区分后向耦合与增加词表容量。 |
| <a id="idea-question-knowledge-computation"></a>question-knowledge-computation | 早期研究与议题 | 将常见事实的存储与上下文计算分开，考察访问成本和局部更新的干扰。条件记忆已有相关研究，本地未独立验证。 [前作1](https://arxiv.org/abs/2601.07372) [前作2](https://arxiv.org/abs/2610.10533) | early-archive-retired-20261101-dfwr　区分事实存储与上下文计算是目标，在线函数记忆只是可能的一种实现。 |
| <a id="idea-question-token-granularity"></a>question-token-granularity | 早期研究与议题 | 让主干合并可联合表示的相邻词片，在深层减少注意力和 FFN 处理的位置。分层动态分块已有先例，本地未独立核验节省幅度。 [前作1](https://arxiv.org/abs/2412.09871) [前作2](https://arxiv.org/abs/2507.07955) | dimer-ffn　涉及动态合并词片和改变序列长度。短语内 FFN 配对不直接减少深层位置数。 |
| <a id="idea-substring-inversion"></a>substring-inversion | 未训练 | 按短词片出现次数组合长词向量，让独立参数只表示剩余部分。可逆换基只改变优化方式，与已测构词更新过近，故排除。 [前作1](https://arxiv.org/abs/1607.04606) | merge-family-credit　把合并末步共享子词的梯度分配改为按全部子串计数换基。换基可逆，普通梯度下降只改变词表更新的预条件矩阵，自适应优化器另需保留新坐标的矩估计。 |
| <a id="idea-canonical-bpe-support-screen"></a>canonical-bpe-support-screen | 筛查／诊断 | 按原分词器合并规则屏蔽不合法的字母词片后继。2048 个抽样位置的 CE 仅降低 0.001293，收益过小。 [前作1](https://arxiv.org/html/2506.07956v1) | prefix-tree-loss　合并规则直接限制候选支持集，因式分解保留原分布，二者能分别关闭。 |

<a id="choice"></a>

## 输出词之间的竞争

**所有候选都应由同一层的同一线性头独立打分吗？**　固定预测端点、候选集合和温度，检查类别分工、逐词选层、词形竞争与重新校准能否独立启用。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-surface-form-depth"></a>surface-form-depth 819afee2 | 早停失败 | 让末层决定词形族的总概率，第四层区分大小写和前导空格等细节。25% 改善 0.02203，未达当次 0.06 门槛，早停。 [前作1](https://proceedings.mlr.press/r5/morin05a.html) [前作2](https://arxiv.org/abs/2510.18871) 7750 步，CE 3.705905，对照 3.727936。 | future-latent-final-target　把候选族总质量和族内词形拆在不同层预测。不同于在同一词表上加未来隐状态目标。 |
| <a id="idea-depth-envelope"></a>depth-envelope | 待辨 | 让每个候选词在中层和末层预测之间选择最有利的插值点。相比直接取两端较大概率，额外改善空间有限且归一化开销大，暂缓。 [前作1](https://arxiv.org/abs/1904.12286) [前作2](https://arxiv.org/abs/2405.14664) | surface-form-depth　可以在两个深度分别形成分组预测，再逐词选择端点。关掉分组仍可选层，固定一层也能保留分组。 固定两个预测端点，对照逐词取较大概率与允许连续插值。两端使用相同的归一化和校准。 |
| <a id="idea-lexical-elimination"></a>lexical-elimination | 待辨 | 用词的开头和结尾分组，分两轮筛选候选并复用交叉证据。三词算例确认交叉作用，尚待冻结检验能否优于独立分组。 [前作1](https://doi.org/10.1037/h0032955) [前作2](https://proceedings.mlr.press/r5/morin05a.html) | cross-nested-readout　固定分组和第一轮得分，第二轮可以另开跨组反馈。去掉该反馈后原分组竞争仍成立。 保持词形分组和轮数，只断开第二轮对第一轮证据的复用。再做等组大小重标，分离真实词形作用。 |
| <a id="idea-early-archive-retired-20261101-nonlinear-lmhead"></a>early-archive-retired-20261101-nonlinear-lmhead | 早期研究与议题 | 在普通词表投影前加入 SwiGLU，比较有无残差的两种读出。两版均已退役，保留原词表矩阵仍将输出限制在原列空间。 | 普通词表头　非线性层只处理最终状态，可保持跨层读写完全不变，含残差与否归为一次读出改动。 |
| <a id="idea-cross-nested-readout"></a>cross-nested-readout | 未训练 | 让候选词同时归入多个组，在相似候选之间分摊概率。按输入词向量分组的冻结检验使CE从3.293升至3.424，不进入训练。 [前作1](https://arxiv.org/abs/1711.03953) [前作2](https://arxiv.org/abs/1707.08588) | cross-nested-choice-screen　将各词概率分给重叠组，压缩组质量后按条件概率分回。冻结检验把初稿的通道分组换成词向量近邻，验证交叉熵从 3.293 升到 3.424，未胜过校温。 |
| <a id="idea-pseudoinverse-tie"></a>pseudoinverse-tie | 未训练 | 用伪逆联系输入词向量和词表读出，放宽两张表必须相同的要求。PIT已有多种规模的语言模型预训练结果，不再重复。 [前作1](https://arxiv.org/abs/2602.04556) | PIT　把输入词表和输出读出绑定为一对伪逆映射，放宽普通权重共享的相等约束。PIT 已做 256M 至 1.3B 预训练，调整正则仍沿用该绑定。 |
| <a id="idea-streaming-discriminant"></a>streaming-discriminant | 未训练 | 用历史批次的后继词类均值和共享协方差更新词表分类器。双前缀反例中排序全对但CE高出0.198，调温仍有偏差，故排除。 [前作1](https://arxiv.org/abs/1909.01520) [前作2](https://arxiv.org/pdf/2405.17767#page=7) | online-fast-readout　用历史批次的后继词类均值和共用协方差替代自由词表头，不靠文档内梯度临时改表。双前缀反例中排序全对，CE 仍高约 0.198，共享温度也无法消除偏差。 |
| <a id="idea-cross-nested-choice-screen"></a>cross-nested-choice-screen | 筛查／诊断 | 把输入词向量划入 64 个可重叠组，让相似候选分担概率。验证 CE 从 3.292677 升至 3.423745，五项比较均未通过。 | cross-nested-readout　这是重叠候选组读出的直接冻结验证，和设计页共享同一组结果。 |
| <a id="idea-ordered-transfer"></a>ordered-transfer | 筛查／诊断 | 保留 vanilla 的词表名次及至少四分之一原对数赔率差，拟合零初速 Chord。验证 CE 降低 0.032664，仅取回差距的 38.2%。 [前作1](https://doi.org/10.1214/aoms/1177728423) [前作2](https://doi.org/10.1080/01621459.1972.10481216) | chord-vocabulary-span-screen　保留旧排名只传递一部分新模型分数，检验排序与幅度的作用。 |
| <a id="idea-output-gap-modes-screen"></a>output-gap-modes-screen | 筛查／诊断 | 按两种顺序替换输出头前四个主方向和其余分量，分解模型间的预测差距。四项比较中前四维的平均贡献均不足 25%，优先研究其余方向。 | output-feedback-modes　替换输出主轴和补空间，分离预测差距的方向来源。 |
| <a id="idea-pairwise-word-choice-screen"></a>pairwise-word-choice-screen | 筛查／诊断 | 让两个候选按前缀决定的反对称偏好竞争，汇总所有配对的胜率。选出的拟合轮数为零，验证 CE 仍为 3.292677。 [前作1](https://arxiv.org/abs/1603.02740) [前作2](https://proceedings.mlr.press/v97/seshadri19a.html) | vocabulary-graph-score　推理时由竞争词对的反对称偏好修正分数，逐边训练赔率直接改变损失，两个操作可分开。 |
| <a id="idea-readout-metric-norm-screen"></a>readout-metric-norm-screen | 筛查／诊断 | 按残差改变词表分数的幅度调整各子层归一化。独立选点保留原模型，固定半强度使 CE 上升 0.216286。 [前作1](https://arxiv.org/abs/1910.07467) [前作2](https://arxiv.org/abs/2610.21025) | 普通RMSNorm　用写入在词表上的影响衡量归一化尺度，固定词表时也能逐层切换该度量。 |
| <a id="idea-two-view-word-evidence-screen"></a>two-view-word-evidence-screen | 筛查／诊断 | 把隐藏特征分成两组，惩罚候选词在两组中的得分分歧。选出的惩罚为零，单独调整温度改善 0.003939 CE。 [前作1](https://arxiv.org/abs/1711.03953) [前作2](https://aclanthology.org/2022.acl-long.554/) | pairwise-word-choice-screen　根据同一候选在两个视图中的冲突降低得分。候选对偏好与视图分歧是两种不同输入。 |
| <a id="idea-within-group-boundary-distance-screen"></a>within-group-boundary-distance-screen | 筛查／诊断 | 用翻转词对胜负所需的角度调整同组候选分差。选出的强度为零，半强度使 CE 从 3.292677 升至 3.294358。 | pairwise-word-choice-screen　按候选间分界面的最小角距离调整读出，对给定分数还要知道词向量方向，不能只按排名还原。 |

<a id="labels"></a>

## 标签的归属

**两条预测任务中的后继词，集合、顺序和归属是否同样值得学习？**　先分解完整标签似然，再分别开关集合与归属。区分把归属隐去、改变配对方式和额外计算另一条轨迹。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-context-assignment"></a>context-assignment 8c4dfd99 | 早停失败 | 主干按四个上下文与真实后继的一一匹配学习，词表头照常拟合下一词。25% 落后 0.99485，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/1206.6426) [前作2](https://aclanthology.org/D18-1405/) 7750 步，CE 4.722783，对照 3.727936。 | 匿名后继配对　给定四个后继，监督前缀与后继的一一对应。打乱归属后只保留无序集合监督，信息不同。 |
| <a id="idea-marginal-order"></a>marginal-order | 不单列 | 用同一个自回归头计算两个后继的两种次序，合并集合概率后重加权。三词诊断的顺序项每词仅0.047552纳特，还需额外前向，暂缓。 | anonymous-context-pair　两者都对交换后的两种标签分配求和。独立前缀换成同一轨迹的相邻词会改变可见信息，额外重算的独立价值尚未分离。 固定一条前缀和两词集合，比较重算交换轨迹与复用原条件分布，分离顺序信息和额外前向。 |
| <a id="idea-anonymous-context-pair"></a>anonymous-context-pair | 待辨 | 把独立前缀成对训练，只给出两个后继组成的无序集合。冻结基线随机配对时归属信息每词只有0.006925纳特，暂缓。 [前作1](https://arxiv.org/abs/2004.06316) | context-assignment　固定两行预测，完整对数似然能拆成无序集合和给定集合的归属两项。可独立控制两项权重，仍需比较删去归属的代价。 固定两个前缀和后继，分别监督无序集合、集合内归属及完整标签。先量化可分离的归属信息。 |
| <a id="idea-prefix-decoy-score"></a>prefix-decoy-score | 未训练 | 从前文抽一个旧词和真实后继配对，只给模型无序词对作为标签。算例显示会改变受限模型的最优解，尚无改善证据，暂缓。 [前作1](https://arxiv.org/abs/2007.08929) [前作2](https://arxiv.org/abs/2004.06316) | anonymous-context-pair　把另一行的预测换成已知前缀词频，对旧词取期望，仍按无序对似然计分。未见词保留原梯度，受限模型算例中普通交叉熵反增 0.004067。 |
| <a id="idea-shared-target-fusion"></a>shared-target-fusion | 未训练 | 把真实后继相同的两段前缀合并，只训练一次校正先验后的共同预测。简单样本可能掩盖困难样本的错误，二元反例中单前缀期望 CE 高 0.14972，排除。 [前作1](https://aclanthology.org/2022.emnlp-main.382.pdf#page=4) [前作2](https://aclanthology.org/2023.emnlp-main.179.pdf#page=5) | context-assignment　将同后继的两份全词表预测按先验校正后相乘，学习共同标签，与固定集合内分配归属的候选范围不同。二元算例中简单前缀掩盖难例，单前缀 CE 高 0.14972。 |
| <a id="idea-target-syndrome"></a>target-syndrome | 未训练 | 把两篇独立文档的真实后继编号按位异或，只用异或结果监督预测。反例中简单预测会抵消难题的梯度，还丢失共用词汇信息，故排除。 [前作1](https://doi.org/10.1109/TIT.2002.808103) [前作2](https://arxiv.org/abs/1104.2224) | context-assignment　按两标签异或值限定候选，每侧仍有全词表选择，固定后继集合则只保留归属。二元标签概率为 0.01 时，异或条件损失只保留共用参数 2.02% 的信息。 |
| <a id="idea-forecast-copula-screen"></a>forecast-copula-screen | 筛查／诊断 | 把预测概率轴分为 16 箱，用前次真词落箱校正下一词。双随机转移令 CE 升高 0.003344，放宽后的改善上界仅 0.016532。 [前作1](https://doi.org/10.1215/ijm/1255987328) [前作2](https://arxiv.org/pdf/2012.08324#page=4) | arithmetic-feedback　用上次真词在预测里的位置修正下一次概率分箱。编码整个历史区间会多保留递归信息。 |

<a id="targets"></a>

## 未来监督

**只预测紧邻的后继词，是否足以学到更长时间的结构？**　固定未来可见范围与推理输入，区分预测事件集合、次序、绝对等待时长和隐状态。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-future-latent-final-target"></a>future-latent-final-target db3a8811 | 改善未达线 | 让主干额外预测未来位置的末层表示。1B 改善 0.01202，未达到 0.03 保留线。 1000013824 tokens，CE 3.280629，对照 3.292653，改善 +0.012024。 | two-tower-lookahead　辅助目标是未来隐向量，显式未来词分类使用离散标签。固定主头可独立添加表征预测误差。 |
| <a id="idea-future-latent-prediction"></a>future-latent-prediction bb76d3c7 | 早停失败 | 给各层加入预测之后位置隐状态的辅助损失。40 步短测略优，第 250 步正式验证落后 0.02870，提前终止。 | future-latent-final-target　把预测未来表征的辅助损失移到多层，改变监督位置，仍回归未来潜状态。 |
| <a id="idea-two-tower-lookahead"></a>two-tower-lookahead feb70ebd e75874b4 | 早停失败 | 用两组相同的前瞻分支比较有无未来词显式监督。无监督和有监督两组末次验证分处第 30,000 和 6,000 步，均终止，缺少同预算终点。 | future-latent-final-target　将显式未来词监督与私有前瞻状态分开配对，辅助项可独立关闭。目标是离散词元。 |
| <a id="idea-lexical-survival"></a>lexical-survival | 待辨 | 让模型预测当前词再次出现的等待时间，文档结束时只计已观察区间。现有时距证据较弱，尚需排除词频和近期计数的解释。 [前作1](https://proceedings.mlr.press/v306/zuhri26a.html) | future-token-order　给定相同的首次出现次序，等待时长仍可不同。相对次序和带删失的绝对时长可各自监督。 在同词、相近频率和可见窗口内错配等待时长，保留删失信息。比较近期计数已解释后的部分。 |
| <a id="idea-question-jepa"></a>question-jepa | 早期研究与议题 | 让模型直接预测另一视图或后续内容的表征，区分辅助监督与潜空间生成。语言预训练和生成已有明确先例，本地只作选题梳理。 [前作1](https://arxiv.org/html/2509.14252v2) [前作2](https://arxiv.org/html/2412.08821v2) | future-latent-final-target　预测未来表征的部分已有局部对照，潜空间生成仍属独立研究问题。 |
| <a id="idea-future-bag-of-words"></a>future-bag-of-words | 未训练 | 让模型预测接下来会出现哪些词，忽略这些词的局部顺序。FSP已做同类训练，只改预测范围不足以另立实验。 [前作1](https://arxiv.org/abs/2510.14751) | FSP　给下一词预测加入无序未来词袋监督，忽略词间局部顺序。FSP 已直接训练该目标，调整未来窗口大小仍保留同一监督信号。 |
| <a id="idea-future-probability-tower"></a>future-probability-tower | 未训练 | 用主头多看一词后的完整预测分布监督当前位置的两步预测。MTP-D已用主头自蒸馏多词预测，暂不重复。 [前作1](https://arxiv.org/abs/2603.23911) [前作2](https://arxiv.org/abs/2602.06019) | MTP-D　用下一位置主头的完整分布监督提前两步的辅助头，冻结教师端梯度。不同于未来隐状态回归，概率自蒸馏已有先例，条件期望解释不改变训练信号。 |
| <a id="idea-future-token-order"></a>future-token-order | 未训练 | 保留下一词交叉熵，另让模型判断多个未来词首次出现的次序。已有三种规模的因果预训练实验，单改采样方式不再立项。 [前作1](https://proceedings.mlr.press/v306/zuhri26a.html) | Token Order Prediction　保留下一词交叉熵，另预测未来词对首次出现的先后。无序词袋不含这项监督，原论文已在三种规模因果预训练中评估，换词对采样仍是同一目标。 |
| <a id="idea-joint-low-rank-mtp"></a>joint-low-rank-mtp | 未训练 | 把未来多个词的联合概率分解成低秩因子，分别处理选词和顺序。已有张量分解和概率电路方法覆盖这一做法，故排除。 [前作1](https://arxiv.org/abs/2410.17765) [前作2](https://arxiv.org/abs/2511.11346) | CP 多词预测　共享隐变量把多个未来词的联合分布拆成低秩因子。CP 多词预测和概率电路均已覆盖这一步，未给出能单独检验的顺序机制。 |
| <a id="idea-forecast-change-event-screen"></a>forecast-change-event-screen | 筛查／诊断 | 按上一刻至当前概率是否上升划分候选，分解零初速 Chord 收益。组别判断只改善 0.000508 CE，组内选词改善 0.086429。 [前作1](https://aclanthology.org/2024.findings-emnlp.136/) [前作2](https://aclanthology.org/2026.emnlp-main.1592/) | chord-rival-odds-attribution　按近期预测变化方向拆分候选集合与组内损失，只做归因。 |
| <a id="idea-forecast-count-calibration-screen"></a>forecast-count-calibration-screen | 筛查／诊断 | 按文档累计词的实测和预测次数，用两者的平滑比值校正概率。全强度使 CE 上升 0.000053，零至全强度改善上界为 0.039942。 | prequential-credit　累积预测与实测次数，在推理期校正分数，前序误差梯度法改训练信号，作用位置不同。 |
| <a id="idea-lexical-hazard-screen"></a>lexical-hazard-screen | 筛查／诊断 | 把上次见词后每步未出现的预测概率累积为风险。命中清零改善 0.007162，保留历史改善 0.008773，六种校正的经验改善上限均低于 0.01424。 [前作1](https://arxiv.org/abs/2610.14212) | lexical-survival　测量上次出现后的累积未出现概率，作为等待时间的可预测性证据。 |
| <a id="idea-lexical-return-phase-screen"></a>lexical-return-phase-screen | 筛查／诊断 | 用同词上次出现的间隔预测再次出现的时刻。准时预测比错开两词多改善 0.001570 CE，仅在 16 行中赢了 8 行。 [前作1](https://arxiv.org/abs/1612.04426) | lexical-hazard-screen　增减复现间隔来测相位贡献，和等待时间训练目标分开。 |
| <a id="idea-predictive-retrodiction-screen"></a>predictive-retrodiction-screen | 筛查／诊断 | 在 66 对常见词之间，凭下一词预测反推刚读到的词。单次抽样的期望正确率为 80.38%，完整分布达 90.22%，词身份信号已强。 [前作1](https://aclanthology.org/P19-1142/) | lexical-rebound-screen　从预测分布反推输入身份，给原词信息可解码性提供对照。 |
| <a id="idea-single-word-tilt-screen"></a>single-word-tilt-screen | 筛查／诊断 | 每段只选一个持续偏估的词，为其分数加固定偏移。即使事后挑词，512 词段的 CE 改善上界也仅 0.019863。 [前作1](https://aclanthology.org/D13-1118/) | forecast-count-calibration-screen　同样由累计预测偏差调分，只许每段选一词。事后选词的上界只反映该限制。 |

<a id="scores"></a>

## 训练目标

**逐词交叉熵之外的评分方式真的改变了学习信号吗？**　先检查概率链式分解、梯度和最优解。若只重写同一似然则直接归回基线。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-cross-document-moments"></a>cross-document-moments | 未训练 | 对相似前缀在不同文档的下一词预测误差取内积作为训练目标。配对按频率平方放大常见事件，受限模型算例中CE升高0.12663，故排除。 [前作1](https://proceedings.mlr.press/v124/muandet20a.html) [前作2](https://arxiv.org/abs/2010.07684) | suffix-group-calibration　把逐词交叉熵换成跨文档匹配前缀的误差内积，原组校准仍保留逐词监督。独立匹配使频率权重平方，受限二分类例的交叉熵反升 0.12663。 |
| <a id="idea-quadratic-token-score"></a>quadratic-token-score | 未训练 | 用预测概率与真实标签的平方距离替代下一词交叉熵。生成训练已有先例，均匀初值下梯度仅为原来的1/16384，故排除。 [前作1](https://proceedings.mlr.press/v235/shao24c.html) | Brier 评分　用整张词表的概率平方误差替代交叉熵，翻译与摘要已有从零比较。均匀预测时梯度只有原来的 1/16384，目标效应与学习率缩放需分开。 |
| <a id="idea-rank-threshold-score"></a>rank-threshold-score | 未训练 | 按当前预测逐步扩大候选集合，训练模型判断真实词是否入选。均匀初值下梯度与交叉熵梯度的相关性最高仅0.01862，故排除。 [前作1](https://arxiv.org/abs/2110.06961) [前作2](https://proceedings.mlr.press/v235/shao24c.html) | prefix-tree-loss　按预测名次构造嵌套候选集，分别监督真词是否入选。逐级二分类无法像条件树那样连乘还原 CE，均匀初值下与 CE 梯度的相关上限仅 0.01862。 |
| <a id="idea-vocabulary-graph-score"></a>vocabulary-graph-score | 未训练 | 在连通词图上只训练真实词与相邻词之间的赔率。该损失可分解成逐边二分类交叉熵，与已有成对比较训练过近，故排除。 [前作1](https://arxiv.org/abs/1104.2224) [前作2](https://aclanthology.org/D18-1405/) | pairwise-word-choice-screen　只在训练时沿词图邻边拟合二元赔率，保留原推理分布，区别于生成时让两候选对决。等权完全图归约为均匀抽一个噪声词的排序损失期望乘固定尺度。 |
| <a id="idea-prefix-tree-loss"></a>prefix-tree-loss | 等价推导 | 把下一词元按字节前缀拆分成连续条件预测，包含词尾。等权时损失和梯度与普通 CE 完全相同，逐词取平均只改变词长权重，排除。 [前作1](https://arxiv.org/abs/2506.07956) | 普通逐词交叉熵　同一分布中按字节前缀逐步计分，包含终止标记时各项相消，损失和梯度均等于逐词交叉熵。改取平均只会按词长重新加权。 |
| <a id="idea-conditional-output-curvature-screen"></a>conditional-output-curvature-screen | 筛查／诊断 | 让上下文按输出词向量各组的平方和修正候选分数。仅改善 0.000128 CE，低于只用词向量总范数的对照。 [前作1](https://arxiv.org/abs/1412.6623) [前作2](https://aclanthology.org/2022.acl-long.554/) | readout-metric-norm-screen　用输出嵌入分组二次项改变候选相对分数。全位置共用的归一化无法改变组间相对曲率。 |

<a id="credit"></a>

## 误差归谁

**词表预测误差是否只该由当前样本沿原路径回传？**　锁定前向预测，分开切断相邻位置、同词、已揭晓的预测和未来证据。看接收误差的对象和真实信息来源是否变化。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-adjoint-readout"></a>adjoint-readout 639e49e5 | 早停失败 | 用末层状态平方长度对输入的导数辅助词表预测，区分终点相同但响应不同的路径。25% 落后 0.03104，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2607.13380) [前作2](https://arxiv.org/abs/2605.07588) 7750 步，CE 3.758972，对照 3.727936。 | readout-inverse-feedback　末态对输入的导数作为前向预测特征，另一项改的是反传误差。两种开关分别作用于前向与梯度。 |
| <a id="idea-readout-inverse-feedback"></a>readout-inverse-feedback b019638f | 早停失败 | 用输出矩阵的逆问题求解预测误差应如何传回主干。25% 落后 0.25866，未达当次 0.06 门槛，早停。 [前作1](https://arxiv.org/abs/2603.10145) [前作2](https://arxiv.org/abs/2006.14331) 7750 步，CE 3.986595，对照 3.727936。 | adjoint-readout　改变输出误差向主干的反传方向。可在前向预测特征完全不动时实施，区分于伴随读出。 |
| <a id="idea-forecast-eligibility"></a>forecast-eligibility | 待辨 | 将下一位置尚未解释的分类误差直接回送给上一位置。与已有多词梯度分解重合，一半强度也可能让二元反例的每词 CE 增加 0.05657，搁置。 [前作1](https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) [前作2](https://arxiv.org/abs/2610.38331) | lexical-score-difference　在没有重复词的片段上只剩相邻回送。保留同词差分也能单独关掉相邻边。 固定回送强度，比较真相邻误差与跨行错配。只看相邻词均不重复的样本，排除同词差分。 |
| <a id="idea-lexical-score-difference"></a>lexical-score-difference | 待辨 | 把同词两次出现之间的残差差分用于主干反传，保留原预测。零初始化时共享的前馈学习信号只剩首次出现的一份，暂缓。 [前作1](https://arxiv.org/abs/2404.00859) [前作2](https://arxiv.org/abs/2609.33405) | forecast-eligibility　同词写入与相邻分数可以分别接收回传。若同词出现在远处，两条边的接收位置不同。 保持前向，分别把负梯度送给最近同词、等距异词或不回送。分开统计首次与重复出现。 |
| <a id="idea-prequential-credit"></a>prequential-credit | 待辨 | 累积文档内已揭晓的预测误差，沿反复高估或低估的词表方向修正梯度。标量核验通过，仍需比较独立样本上的单步收益。 [前作1](https://proceedings.mlr.press/r5/vovk05a/vovk05a.pdf) [前作2](https://proceedings.mlr.press/v119/braverman20a.html) | forecast-eligibility　历史已揭晓误差可修正当前梯度，当前误差也可回送上一位置。关闭任一时间方向后，另一条边仍有输入。 保留当前 CE，分别用真实前序误差、同频错配误差与等范数噪声修正梯度，比较独立文本上的下一步。 |
| <a id="idea-rival-credit"></a>rival-credit | 待辨 | 把真实词收到的后文梯度传回上一步，让等概率落选词得到不同反馈。标量反例能区分机制，但需额外反传且缺少收益证据，暂缓。 [前作1](https://arxiv.org/abs/2010.04838) [前作2](https://proceedings.mlr.press/v202/shekhovtsov23a/shekhovtsov23a.pdf#page=4) | right-evidence-target-screen　真词与其余词分走多少信用可先固定，再只重排落选词之间的份额。两个操作可各自复原。 固定真实词梯度及落选词梯度总和，在等概率竞争词间交换未来梯度，核对归属是否带来信息。 |
| <a id="idea-skip-gradient-transport"></a>skip-gradient-transport | 待辨 | 反传时沿残差轨迹旋转直通梯度，使其与当前状态正交。冻结检验中全模型梯度变化小，连续转弯还可能翻转方向，暂缓。 [前作1](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2fefbb34af8008e81fb3f457fa5a2fc2-Abstract-Conference.html) [前作2](https://arxiv.org/pdf/2608.01284#page=22) | readout-inverse-feedback　输出头可先改变起始误差方向，主干再沿路径运输。只取消头部改动或只取消中间旋转皆可。 保持相同前向，分别走逐步旋转、仅按端点旋转和恒等反传，比较对独立数据的影响。 |
| <a id="idea-gradformer"></a>gradformer | 早期研究与议题 | 让每层预测最终损失的梯度，再用隐藏状态优化器更新表征。早期短测中梯度更一致没有稳定改善预测或总算力，路线已归档。 | question-conditional-energy　用预测的最终损失梯度更新隐状态。对局部标量势求导不需要监督未来损失梯度。 |
| <a id="idea-value-backward-scaling"></a>value-backward-scaling | 未训练 | 按来源位置缩放注意力值向量收到的梯度，以缓解长前缀中的不均衡。V-scale已检验这类干预，不再重复。 [前作1](https://arxiv.org/abs/2603.17771) | V-scale　保留注意力前向寻址和传值，只随源位置改变值向量接到的反向梯度强度。V-scale 已测同一干预，改缩放曲线不增加独立操作。 |
| <a id="idea-attention-cycle-credit"></a>attention-cycle-credit | 筛查／诊断 | 对 QK 反传去掉各查询共同偏好的来源，只保留区分具体匹配的信号。QK 更新与普通方向余弦降至 0.902，留出文本的一步 CE 高 0.000008，区间含零。 [前作1](https://arxiv.org/abs/0811.1067) [前作2](https://arxiv.org/abs/2004.01461) | counterfactual-key-normalization　只投影分数的反传误差，普通前向寻址保持不变。与按键受欢迎程度改前向可分别开关。 |
| <a id="idea-lexical-gradient-control-screen"></a>lexical-gradient-control-screen | 筛查／诊断 | 用相邻词对的代理梯度和等大参考批抵消词表梯度波动。初始方差降幅达 50%，到 1B 时输入和输出仅降 0.3% 和 0.8%。 [前作1](https://arxiv.org/abs/1811.04988) [前作2](https://arxiv.org/abs/2407.02819) | merge-family-credit　用相邻词对的代理梯度构造控制变量，保持期望梯度。词族耦合直接改变跨词更新。 |
| <a id="idea-residual-error-priority"></a>residual-error-priority | 筛查／诊断 | 反传时先扣除本层输出投影能修正的误差，把剩余误差交给浅层。1B 终点相邻更新响应余弦从 0.1932 降至 0.0867，独立文本的一阶下降未改善。 [前作1](https://arxiv.org/abs/1706.04638) [前作2](https://proceedings.mlr.press/v151/amid22a.html) | sequential-backward　先扣除本层能修正的误差再向前传，分离局部可拟合分量不要求立即改权重。 |
| <a id="idea-right-evidence-target-screen"></a>right-evidence-target-screen | 筛查／诊断 | 用再下一个词的证据在实际后继和替代词之间分配训练标签。匹配两词前缀的验证 CE 仅比硬标签低 0.000203，区间跨零。 [前作1](https://doi.org/10.1111/rssb.12482) [前作2](https://arxiv.org/abs/2609.37132) | future-probability-tower　用真实右侧词在当前候选间重新分配标签，和用未来分布训练额外预测头可分别关闭。 |
| <a id="idea-token-role-gradient-screen"></a>token-role-gradient-screen | 筛查／诊断 | 比较当前词预测和后续 16 个目标对同一状态的梯度。第四层消解冲突只需移除 0.699% 的直接梯度平方量，未达门槛。 [前作1](https://arxiv.org/abs/2609.33405) | lexical-gradient-control-screen　比较直接目标与后续目标的词表梯度，用来界定梯度冲突空间。 |

<a id="optimization"></a>

## 参数更新

**一次前向时的梯度和原动量能否代表整个参数更新过程？**　保持当前预测或本次参数位移，单独交换写回的动量、坐标和未来优化轨迹。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-sequential-backward"></a>sequential-backward bcc7c95f | 早停失败 | 逆序逐块更新权重，再以更新后的权重重算回传给输入的梯度。第 5,000 步同点落后 0.03441，矩阵计算量增加 45.84%，提前终止。 | optimizer-aware-data　反传时先更新当前块再计算输入梯度，参数更新时序是独立操作，可保持输入数据不变。 |
| <a id="idea-embedding-step-alignment"></a>embedding-step-alignment | 待辨 | 每步更新后把输入表正交对齐到上一步，检查输入坐标变化对浅层的影响。全模型换基保持当前预测，单独对齐可撤销真实改善，暂缓。 [前作1](https://arxiv.org/abs/1803.03234) [前作2](https://arxiv.org/abs/2405.16406) | secant-momentum　更新后可对权重与优化器状态同步换基，积分梯度仍可在原坐标计算。换基和改动量能各自取消。 同一步更新后分别对齐全模型、仅输入表或不对齐，直接测当前预测变化，另测下一步优化轨迹。 |
| <a id="idea-secant-momentum"></a>secant-momentum | 待辨 | 沿前馈层两张矩阵的实际更新路径求平均梯度，写回历史动量。初期可能有效，常规步长下尚无持续大幅改善的依据，暂缓。 [前作1](https://doi.org/10.1109/ACCESS.2026.3697896) [前作2](https://openreview.net/pdf/93afe64959b0c855f800e49b62d916af6d53525c.pdf) | sequential-backward　可先决定本步是否用更新后的下游权重回传，再决定下一步使用哪种动量。两者影响不同的更新时刻。 完全固定本步参数位移，只换写回动量的梯度。比较初始阶段和后期同一步长下的影响。 |
| <a id="idea-question-learning-dynamics"></a>question-learning-dynamics | 早期研究与议题 | 跟踪训练集满分后表征和计算路径的变化，检验迟来的泛化能否迁移到新组合。已有延迟泛化研究，本地未开展配对。 [前作1](https://arxiv.org/abs/2301.05217) [前作2](https://arxiv.org/abs/2601.09049) | question-curriculum　跟踪达成训练准确率后的迁移，归为学习动态问题，不能直接算成新模型。 |
| <a id="idea-ffn-scale-symmetry"></a>ffn-scale-symmetry | 未训练 | 让优化器在放大输入权重并相应缩小输出权重时保持等价更新。现代语言模型预训练已检验这种对称性，不再重复。 [前作1](https://arxiv.org/abs/2605.18106) | 前馈层缩放对称优化　按正齐次性放大前馈输入行并补偿输出列，要求保函数的重标定也保留等价更新。已有语言模型预训练检验这一对称性，改变重标定频率不足以另列。 |
| <a id="idea-transform-domain-muon"></a>transform-domain-muon | 未训练 | 沿深度变换对应参数的梯度，在变换后的各分量上执行Muon更新。T-MUON已有多种规模的语言模型预训练结果，不再重复。 [前作1](https://arxiv.org/abs/2610.24938) | T-MUON　先把对应层的梯度一起变换，对各分量做 Muon 再变回层坐标。T-MUON 已在多个预训练规模检验，换变换基不改变跨层共同更新这一步。 |

<a id="data"></a>

## 样本与批次

**同样的训练文本，样本顺序、同批关系和呈现方式会改变学到的规则吗？**　匹配词量、每条样本曝光和两两同批率，再比较分布与更高阶共同更新。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-lookahead-data-optimization"></a>lookahead-data-optimization 2a32100d | 停止，缺验证 | 根据下一批梯度选择本批输入扰动。10% 扰动在 40 步短测落后 0.05255，正式作业终止，缺少验证点。 本次作业已停止。 | optimizer-aware-data　用下一批的梯度找当前输入的扰动方向。与直接修改优化器更新步骤可分开。 |
| <a id="idea-historical-data-optimization"></a>historical-data-optimization eefa4a0c | 只做过预检 | 用上一步参数梯度选择当前训练输入的扰动。40 步短测各个非零强度都更差，10% 扰动落后约 0.127。 本次作业已停止。 | lookahead-data-optimization　用过去梯度替代下一批梯度选择输入扰动，属于训练样本优化的时序变体。 |
| <a id="idea-optimizer-aware-data"></a>optimizer-aware-data 6190959a | 早停失败 | 按优化器实际更新方向选择前瞻数据扰动。10% 扰动在第 500 步的最佳 CE 为 4.84435，539 步后终止。 | lookahead-data-optimization　用优化器实际更新代替原始梯度计算扰动收益。两者决定同一输入扰动，保留为代价较高的变体。 |
| <a id="idea-procedural-pretraining"></a>procedural-pretraining 10d5b3b2 d677a911 8bd1336c d596d4f4 0155b548 802f2fe7 443a5417 | 未见优势 | 先用规则生成的合成任务学习引用等操作，再转向普通文本。完整预算的联合引用方案落后 0.01780，未显示迁移优势。 [前作1](https://arxiv.org/html/2601.21725v2) [前作2](https://arxiv.org/html/2609.38764v1#A1.SS2) 本次作业已停止。 本次作业已停止。 本次作业已停止。 本次作业已停止。 1000013824 tokens，CE 3.310455，对照 3.292653，改善 -0.017802。 本次作业已停止。 | question-curriculum　程序生成任务改变预训练内容，固定材料时仍可另外改样本排序。保留联合训练与参照的实测。 |
| <a id="idea-triple-batch-interaction"></a>triple-batch-interaction | 待辨 | 保持两两同批机会相同，只改三种用例是否一起更新。Muon 标量算例中背景让方向差由 +0.02428 翻到 −0.02444，暂缓。 [前作1](https://arxiv.org/abs/2310.10638) [前作2](https://arxiv.org/abs/2601.21698) | definition-usage-order　可固定定义与用例出现顺序、曝光量及两两同批率，再改变三者同时出现的频率。需要核对实际批次可行性。 固定每条样本次数和两两同批频率，只改三者同时同批的机会。匹配背景梯度以排除方向翻转。 |
| <a id="idea-question-curriculum"></a>question-curriculum | 早期研究与议题 | 固定样本和计算预算，拆分任务覆盖、符号频率、重复与顺序对新组合的作用。该选题尚未在本地做独立配对。 [前作1](https://arxiv.org/abs/2506.17859) | procedural-pretraining　改训练材料的覆盖与次序是一个问题集合，已有合成任务结果单独保留。 |
| <a id="idea-question-streaming-data"></a>question-streaming-data | 早期研究与议题 | 用已训练的生成模型持续提供新样本，考察学生从零预训练的数据效率。合成预训练已有先例，本地尚未测量持续供样的收益。 [前作1](https://arxiv.org/abs/2608.11746) [前作2](https://arxiv.org/abs/2509.15248) | procedural-pretraining　用生成模型持续供数的选题尚未固化，程序合成任务对照不能替代生成模型对照。 |
| <a id="idea-definition-usage-order"></a>definition-usage-order | 筛查／诊断 | 比较先定义再用例和相反次序对新用例的短程迁移。25 项平均改善 0.00274，区间跨零，尚无稳定的顺序优势。 [前作1](https://arxiv.org/abs/2310.10638) [前作2](https://arxiv.org/abs/2406.11813) | procedural-pretraining　只比较短程先定义或先见用例的迁移效应，保留为训练材料次序的证据。 |
| <a id="idea-joint-context-selection"></a>joint-context-selection | 筛查／诊断 | 优先筛选需要两段上下文共同支持的续文。2,048 个窗口仅筛到两个候选，独立替换均未复现，未训练。 [前作1](https://arxiv.org/abs/2510.25804) | context-assignment　只筛查两段证据必须共同出现的窗口，和四个上下文的匹配训练分开记录。 |

<a id="evidence"></a>

## 收益的归因

**同点 CE 的改善来自局部词频校准，还是更好地利用了上下文？**　分开看冻结交换、短上下文重放和独立训练。相关性与依赖性只用来约束后续假设。

| idea | 判定 | 核心做法与结果 | 最近对照与差别 |
|---|---|---|---|
| <a id="idea-quarter-rank"></a>quarter-rank | 历史诊断 | 用 111 组历史配对曲线检验早期排名能否预测四分之一处的收益。第 500 步有 5 组落后后过线，20 组改善已达 0.05 后又失守，沿用第 7,750 步判定。 | 第 7750 步门槛　复核 111 组历史曲线，第 500 步落后的有 5 组后来过线，当时已领先至少 0.05 的有 20 组后来未过线。保留第 7750 步判据。 |
| <a id="idea-candidate-feedback-screen"></a>candidate-feedback-screen | 筛查／诊断 | 锁定中层领先候选的相对分数，分别限制上层读取和末端改判。限制读取使 vanilla 的 CE 从 3.292715 升至 3.920010。 [前作1](https://arxiv.org/html/2607.01218v1) [前作2](https://arxiv.org/html/2608.12447v1) | output-feedback-modes　干预前列候选分差，测哪些层还需改判。归为输出反馈诊断。 |
| <a id="idea-candidate-identity-screen"></a>candidate-identity-screen | 筛查／诊断 | 用固定高频词或均匀抽词替换实时领先名单，匹配干预角度。两者在 vanilla 和 AttnRes 均复现超过 50% 的损失，暂缓动态选词。 | candidate-feedback-screen　用固定或随机词替换领先候选，隔离身份和排序影响。 |
| <a id="idea-context-sensitivity"></a>context-sensitivity | 筛查／诊断 | 把同步缩放历史注意力消息的响应传过多层 FFN，用它预测末层状态。第六层探针比直接用本层注意力高 0.064722 CE。 [前作1](https://proceedings.iclr.cc/paper_files/paper/2024/file/7adf155d85da5d2ef23c307f999b1f98-Paper-Conference.pdf) [前作2](https://arxiv.org/abs/2603.07461) | adjoint-readout　利用对历史注意力同步缩放的前向方向导数，与终点对输入的伴随梯度方向不同。 |
| <a id="idea-feedback-energy-screen"></a>feedback-energy-screen | 筛查／诊断 | 保持四维预测反馈的大小和位置，只改送入分支的方向。三个模型中有两个通过方向检验，方向贡献均未达到 50% 的强判据。 | output-feedback-modes　匹配低维反馈的大小后替换方向，检验方向作用。 |
| <a id="idea-output-feedback-modes"></a>output-feedback-modes | 筛查／诊断 | 把限制前列词分差的反馈分解到输出头主轴与其余方向。vanilla 仅回放前四维就复现 84.1% 的损失，三个模型均达标。 [前作1](https://arxiv.org/abs/2610.21025) [前作2](https://arxiv.org/abs/2608.12447) | candidate-feedback-screen　将输出分差干预分解到主轴，测反馈的有效维数。 |
| <a id="idea-prediction-orbit"></a>prediction-orbit | 筛查／诊断 | 把预测方向限制在输出头前四个主轴，对其余 FFN 写入做球面平均。三个模型的 CE 均升高，增幅为 0.11206 至 0.25125。 [前作1](https://arxiv.org/abs/2110.03336) [前作2](https://arxiv.org/abs/1906.08237) | output-feedback-modes　只保留词表主轴来检验低维预测能否支持原模型，独立于反馈机制的训练。 |
| <a id="idea-short-averaging-screen"></a>short-averaging-screen | 筛查／诊断 | 比较混合完整前缀分数与只混合短前缀后补回 vanilla 长短差。四个强模型均支持完整混合，额外改善 0.033471 至 0.037870 CE。 | short-correction-transfer-screen　比较两种前缀长度的分数混合，分解完整混合多出的收益。 |
| <a id="idea-short-correction-transfer-screen"></a>short-correction-transfer-screen | 筛查／诊断 | 把强模型在短前缀上的分数修正迁到完整前缀。四组直接迁移均未收回一半收益，缩放后改善 0.075662 至 0.082750 CE，判定未决。 [前作1](https://arxiv.org/abs/2401.08565) [前作2](https://aclanthology.org/2024.naacl-short.69/) | short-averaging-screen　把短上下文的模型差迁移到长上下文，检验长前缀依赖。 |
| <a id="idea-short-transfer-averaging"></a>short-transfer-averaging | 筛查／诊断 | 分开混合两个模型的短前缀分数和长前缀带来的变化，交换操作次序。四组冻结对照中，完整混合比只混短分数多改善0.033至0.038。 | short-averaging-screen　复核冻结短前缀修正，把归一化收益与直接转移分开，前者占约 84% 至 91%。交换混合顺序会改变归因，后续四组实测均以完整分数混合更优。 |
