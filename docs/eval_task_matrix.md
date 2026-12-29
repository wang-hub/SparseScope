# 稀疏 Attention（SFA）评测任务与指标汇总

> 整理日期：2026-12-12。用途：为 E6 任务精度评测选任务、定指标。
> 口径：决策用任务层指标（accuracy/EM/F1/recall/PPL），机制层（Q_mass、E_out）只做诊断。
> 归属列基于公开论文的常见评测设置整理，正式引用前需核对原文版本与配置。

## 1. 任务总表

| 任务名称 | 任务做什么 | 维度 | 基准 | 测什么 | 指标 | 说明 | 被哪些现有 SFA 使用 |
|---|---|---|---|---|---|---|---|
| 大海捞针检索 | 在长文中埋入一条或多条关键句，要求模型找回 | 长上下文检索 | NIAH、passkey、RULER 的 NIAH 子任务 | 不同长度 × 不同深度下的远端信息召回 | recall / accuracy，按长度与深度分桶 | 判别力最强、成本最低；答案仅几个 token，适合 310P | NSA、MInference、FlexPrefill、Quest、SnapKV、ProxyAttn 等，几乎为稀疏注意力标配 |
| 长文状态跟踪 | 在长上下文中跟踪变量赋值、统计词频、多跳检索 | 长上下文检索与推理 | RULER（NIAH 多针、VT、CWE、FWE、QA） | 检索之外的链式状态跟踪与抗干扰能力 | recall / accuracy，按 4K–128K 长度分档 | 比单针 NIAH 更能区分方法优劣；近年的主战场 | MInference、FlexPrefill、BSFA、SSA、ProxyAttn、SparDA、UNIQUE、Coverage-Verified |
| 长文综合理解 | 单文档 QA、多文档 QA、摘要、few-shot、合成、代码混合评测 | 长文综合理解 | LongBench v1（21 个任务，中英双语） | 综合长文能力是否整体保持 | 各子任务原指标（F1/EM/ROUGE/accuracy）+ 平均分 | 最常用的主表；注意平均分会掩盖单项退化，需附最差子任务 | NSA、MInference、FlexPrefill、SpargeAttn、BSFA、SSA、Quest、SparDA、Kascade |
| 长文多选理解 | 8K–2M 长文上的四选一选择题，人工标注、抗污染 | 长文综合理解 | LongBench-v2（503 题） | 长文推理与理解的准确选择能力 | exact-match（EM）/ accuracy | 可对选项做似然打分，无需生成；适合 310P | Spin、TensorRT-LLM Skip-Softmax |
| 真实场景长文能力 | 真实长文上的检索、排序、长文 QA、摘要、带引用回答 | 真实场景泛化 | HELMET、InfiniteBench、LV-Eval | 非合成、非选择题场景下是否仍成立 | 各任务原指标（accuracy/F1/EM/ROUGE） | 用于回应“只在合成或选择题上有效”的质疑 | HELMET：SparDA 等；InfiniteBench：FlexPrefill 等 |
| 长文问答 | 基于长文档回答事实型或多跳问题 | 长文理解（细粒度） | NarrativeQA、Qasper、MultiFieldQA、HotpotQA、2WikiMQA、MuSiQue | 定位证据并给出正确答案 | F1 / EM | LongBench 子集也可单独用；NSA 在多跳 QA 上重点报告 | 包含在 LongBench 内的方法均隐含覆盖；NSA 单独强调多跳 QA |
| 长文摘要生成 | 对长文生成摘要 | 长文生成 | GovReport、QMSum、MultiNews | 长距离信息整合与生成质量 | ROUGE-L | 生成开销大、方差大；310P decode 约 9 token/s，不建议作主指标 | LongBench 全量方法隐含覆盖；多数工作只报 ROUGE 分数 |
| 代码理解与补全 | 长代码仓库中的补全、理解与函数生成 | 长上下文代码 | LongBench 的 LCC、RepoBench-P；HumanEval、MBPP | 远端代码依赖的精确复制与生成 | EM（补全）、pass@1（生成） | 对远端精确复制最敏感；生成式 pass@1 在 310P 上代价高，建议用 EM | NSA（LCC、MBPP、HumanEval）、LongBench 全量方法隐含覆盖 |
| 基础能力回归 | 短文本知识、常识、选择、推理 | 通用能力保持 | MMLU、MMLU-Pro、CMMLU、BBH、ARC 等 | 稀疏是否伤害基础能力 | accuracy | 只作“没有伤基础”的证据，不能证明长文无损 | NSA、MoBA、SeerAttention 等训练式方法必报；训练无关方法常作 sanity |
| 数学与推理回归 | 数学应用题与符号推理 | 通用能力保持 | GSM8K、MATH、DROP | 推理链能力是否受影响 | accuracy / EM | 对块稀疏不敏感，不作稀疏卖点 | NSA、MoBA 等训练式方法 |
| 语言建模 | 在留出语料上做 teacher-forced 前向 | 输出分布保持 | WikiText、PG19、自有留出语料（本项目用 16K 切块） | 输出分布整体是否偏移 | PPL、PPL 比值（sparse/dense） | 最便宜的整体退化探测；只能作为必要而非充分条件 | 训练式方法（NSA、MoBA）与 KV 淘汰类方法常报；本项目作为主门槛之一 |

## 2. 诊断与效率指标（非任务，但必须配套）

| 名称 | 维度 | 测什么 | 指标 | 说明 | 被哪些现有 SFA 使用 |
|---|---|---|---|---|---|
| 注意力质量覆盖 | 机制诊断 | 选中块承载的 softmax 概率和 | Q_mass / mass coverage / coverage ratio | 本项目 E4c/E5 主诊断；论文多放分析节，不作通过标准 | 覆盖控制类工作（如 Coverage-Verified）显式使用；本项目自定义口径 |
| 输出误差 | 机制诊断 | 稀疏与稠密注意力输出的相对差异 | E_out = 相对 L2，报均值与 p90 | 单层与整模型要分开；误差会跨层传播 | 论文较少作为主指标，多用于正确性验证；本项目建议必报 |
| 注意力召回 | 机制诊断 | 选中的 token/块与精确 top-k 的重合度 | attention recall@k | 与 Q_mass 不同：只看“选对没有”，不看质量大小 | Quest、SpargeAttn 等作为分析指标 |
| 逐 token 一致性 | 输出诊断 | 同输入下稀疏与稠密的预测差异 | top-1 一致率、KL 散度 | 快速报警，比 PPL 更敏感；不是任务指标 | 工程验证常用，论文主表少见 |
| 首 token 延迟 | 效率 | prefill 端到端耗时 | TTFT、TTFT 加速比 | prefill 稀疏的核心效率指标 | MInference、FlexPrefill、NSA、SpargeAttn、BSFA 等全部 |
| 解码效率 | 效率 | 每 token 解码耗时与吞吐 | TPOT、吞吐、端到端加速比 | decode 稀疏与 KV 压缩类必报 | Quest、SnapKV、SparDA、Kascade 等 |
| 资源占用 | 效率 | 显存、KV cache 大小 | 峰值显存、KV 压缩比 | KV 淘汰类方法的核心收益 | SnapKV、Quest、MoBA、NSA |
| 稀疏预算 | 效率与口径 | 声明稀疏率与实际稀疏率的差别 | target vs effective sparsity、保留块数 | 本项目结论：预算应按绝对保留块数定义，密度会在长序列上高估质量 | 多数工作报告 target sparsity，部分报 effective；本项目要求两者都报 |
| 访存量 | 效率与机制 | 实际 DRAM 读写字节 | 每 token DRAM 读、读写字节总量 | 本项目特色：把“逻辑稀疏”与“真实字节”分开 | 论文多为理论 FLOPs/字节估算，实测 DDR 较少，可作为差异点 |

## 3. 指标阈值速查（本项目建议）

| 指标 | 建议通过条件 | 备注 |
|---|---|---|
| RULER recall | @20% 预算 Δ ≥ −2 pt；@30% Δ ≥ −1 pt；任一（长度×深度）桶不得 < dense −5 pt | 按长度与深度分桶报告，不只报总平均 |
| LongBench-v2 EM | Δ ≥ −1 pt 且配对 CI 下界 ≥ −2 pt | 用似然打分，不生成 |
| LongBench v1 子任务 F1/EM | 平均 Δ ≥ −1 pt；最差子任务单独列出 | 防平均分掩盖退化 |
| PPL 比值 | ≤1.01 且 CI 下界 ≥0.99 | 至少 50 个 16K 块，同块同位置配对 |
| MMLU / GSM8K accuracy | Δ ≥ −1 pt | 仅作回归，不作长文无损证据 |
| NIAH recall | 各长度与深度接近 dense；明显掉点即否决 | 成本最低的否决项 |
| 统计要求 | 同题同输入配对 + bootstrap 95% CI；3 次运行 CV <10% | accuracy 类每格 ≥200 题才有约 ±3 pt 分辨率 |

## 4. 本项目建议的最小集

| 优先级 | 任务 | 基准 | 指标 | 定位 |
|---|---|---|---|---|
| A1 | 长上下文检索 | RULER @16K/32K（NIAH 多针、VT、CWE） | recall，按长度与深度分桶 | 主否决项 |
| A2 | 长文理解 | LongBench-v2（筛 ≤16K、≤32K 两档） | EM，相对 dense Δ | 主任务指标 |
| A3 | 输出分布 | 留出语料 16K 切块 | PPL 比值 + 分位置曲线 | 主门槛 |
| B1 | 基础能力回归 | MMLU 子集、GSM8K 子集 | accuracy | 防回归 |
| B2 | 长文 QA | Qasper、MultiFieldQA、NarrativeQA | F1 / EM（似然打分） | 主表补充 |
| C1 | 代码 | LCC、RepoBench-P（EM 口径） | EM | 可选加分 |
| C2 | 真实场景 | HELMET / InfiniteBench 子集 | 原指标 | 可选加分 |
| 配套 | 诊断与效率 | Q_mass、E_out、有效稀疏率、TTFT、kernel 时间、DRAM 字节 | 见第 2 节 | 必报 |

主操作点建议：20% 预算为主、30% 兜底；16K 为主场景、32K 为趋势。
依据：E5 实测 16K 的 Q_mass 为 0.809/0.869/0.906（10/20/30%），oracle 上限 0.833/0.890/0.923；32K 为 0.925/0.952（20/30%）。10% 在 16K 仅作曲线左端。

## 5. 注意事项

- 310P decode 约 104 ms/token（约 9 token/s），生成类任务（摘要、开放问答、pass@1）成本高，统一用对数似然给候选打分替代生成。
- 所有精度数字必须“同输入、同 prompt、dense 与 sparse 成对”并给 Δ 与 CI，禁止只报 sparse 绝对分。
- 论文主战场为 32K–128K，本项目 16K 是最不利点（20% 仅 26 个块，32K 为 51 块），必须显式说明长度与绝对块数效应。
- E5 的 Q_mass 与 oracle 数据保留在诊断表，不能因口径改为任务精度而删除。
- 合成 Q/K 近均匀数据不能用于精度结论（E5 已记录该偏差）。

## 6. 主要参考

- NSA（DeepSeek，ACL 2025）：通用基准 + LongBench + NIAH + 多跳 QA + 效率。
- MInference 1.0：LongBench + RULER，prefill 加速。
- FlexPrefill：LongBench + RULER + InfiniteBench。
- SpargeAttn：端到端精度保持 + 加速比，attention recall 作分析。
- Quest：LongBench + NIAH + 解码效率，attention recall 作分析。
- BSFA：RULER 32K/64K/128K 全扫描 + LongBench，阈值标定与预算—精度曲线。
- Spin：LongBench-v2 EM，20–50% 稀疏下相对差 ≤2.6%。
- TensorRT-LLM Skip-Softmax：LongBench v1/v2 overall accuracy。
- SparDA：HELMET + LongBench + RULER，多长度档。
- ProxyAttn（ICLR 2026）：RULER + LongBench + NIAH。
- UNIQUE：LongBench-Pro + RULER-32K。
- Coverage-Verified Sparse Attention：LongBench + RULER，质量闭环控制。
