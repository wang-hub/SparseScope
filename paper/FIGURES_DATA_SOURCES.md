# 论文图表原始数据来源汇总

> 发布说明：仓库不包含原始运行结果目录（`results/`、`experiments/` 等）与大型张量/二进制产物。本文件保留内部归档路径作为数据来源记录；复现时按 `docs/REPRODUCE.md` 重跑脚本生成新的结果。

本文件对应英文稿 `paper/main.pdf` 中的全部图，逐图列出图中每个面板所绘制的量、数值、原始数据文件与生成脚本。

- 路径约定：图中 `figures/...` 在本仓库对应 `paper/figures/...`；`results/`、`experiments/`、`paper_draft/` 为作者内部归档或草稿路径，不随仓库发布。

- 口径约定：性能为 16K、batch 1、Qwen2.5-7B、目标密度 0.20 下的实测值；密度一律为实测全局密度，不是名义阈值。精度以 36 个 NIAH 任务为准，扩展任务单独标注。

- 图中所有数值均可在下述文件中直接查到，未做平滑或补点；外推项在表内单独标注。

***

## 1. 总览

| 图号 | label            | 图文件                          | 面板与绘制量                                     | 关键数值                                                            | 原始数据                                                                                                                                                |
| -: | ---------------- | ---------------------------- | ------------------------------------------ | --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1 | `fig:cost`       | `figures/fig_cost.tex`       | (a) 16K 每层耗时堆叠柱；(b) 发射开销核算；(c) decode 单步节省 | 96/174/804/766/522 ms；(b) 174 vs 498 ms；(c) 1.87/11.66/39.42 ms | `results/p4/PFA_fair_comparison.md`、`results/p1/constants_20261109.json`、`experiments/EXP-20261122-03_decode_sparse_inmodel/`                       |
|  2 | `fig:motivation` | `figures/fig_motivation.tex` | 16K TTFT 分解            | 26.13 s vs 17.10 s                           | `experiments/EXP-20261122-02_ttft_sfa/`                                                            |
|  3 | `fig:keypath`    | `figures/fig_keypath.tex`    | 单块关键路径时间线                                  | cube 1.0 µs（3%），串行链 36.1 µs（97%），合计 37.1 µs                     | `results/p1/constants_20261109.json`、`results/p1/summary_compute_20261109.md`                                                                       |
| 3b | `fig:microbench` | `figures/fig_microbench.tex` | 每块耗时随每核块数收敛（5 长度，35 点）                     | b=33.4–34.9 µs/块（R²>0.9994）；a 从 30.6 升到 46.3 µs                | `experiments/EXP-20261127-07_p2_dens_sweep/bl_microbench.json`、`BL_MICROBENCH_P1-1.md`                                                              |
|  4 | `fig:leaveout`   | `figures/fig_leaveout.tex`   | 分阶段留出误差横向柱                                 | compute(block) 7.9/17.0；其余见正文                                   | `results/p1/model_fit_20261109.md`、`results/p1/constants_20261109.json`、`experiments/EXP-20261111-01_costmodel_p2/results/p2_model_fit_20261111.md` |
|  5 | `fig:boundary`   | `figures/fig_boundary.tex`   | 成本-密度曲线与可行域                                | kernel 交 dense ≈0.60，online 0.553                               | `results/p1/breakeven_20261109.md`、`results/p1/constants_20261109.json`                                                                             |
|  6 | `fig:overview`   | `figures/fig_overview.tex`   | 系统结构示意图                                    | 无数据（示意）                                                         | 无                                                                                                                                                   |
|  7 | `fig:results`    | `figures/fig_results.tex`    | (a) 8K/16K/32K 预填成本；(b) 六密度精度扫描            | 131/521/2086；54/205/750                                         | `results/p4/`、`experiments/EXP-20261127-07_p2_dens_sweep/`、`EXP-20261128-09_p2_dens_sweep_14b/`                                                     |
|  8 | `fig:attrib`     | `figures/fig_attrib.tex`     | (a) 按针深度候选/保留命中（8 任务合并）；(b) 按层段保留/丢失质量 | (a) 候选 0.739/0.897，保留 0.333/0.394，stage-2 漏 0.406/0.504；(b) 层段质量 17/12/17/55 | `experiments/EXP-20261119-04_g23_attribution_layer_density/data/g23probe_d020_*.json`                                                              |
|  9 | `fig:robust`     | `figures/fig_robust.tex`     | (a) 14B 跨任务 Δlp；(b) 长度与任务结构 Δtok           | PPL −0.127 / LB −0.069 / RULER +0.219；多针 −16.6 pp               | `experiments/EXP-20261128-08_p2_ext_eval/`、`EXP-20261129-01_p2_ext_eval_32k14b_64k/`、`paper_draft/02_paper_full_zh.md` §5.4                         |
| 10 | `fig:crossmodel` | `figures/fig_crossmodel.tex` | 三模型 dense/sparse TTFT 柱（按注意力占比升序） | 7B 26.13/17.10；8B 32.69/20.13；14B 58.93/35.81；加速 1.53/1.62/1.65× | `experiments/EXP-20261126-01_w5_cross_model/`、`EXP-20261127-07_p2_dens_sweep/ONLINE_TTFT_16384_d020.md` |
| 11 | `fig:decode`     | `figures/fig_decode.tex`     | (a) 单步时延；(b) 请求级净节省                        | 1450/232/69 步回本；压缩 2.71 s                                       | `experiments/EXP-20261122-03_decode_sparse_inmodel/`、`EXP-20261119-03_p3_decode_reuse/`                                                             |
| 12 | `fig:selectors`  | `figures/fig_selectors.tex`  | (a) 质量-成本散点；(b) 端到端 Δacc                   | 两段式 0.5738/30.8；Quest −30.95、InfLLM −25.12 pp                   | `results/p4/w2_20261124/merged/sel_matrix.jsonl`、`experiments/EXP-20261126-02_w3_baseline_e2e/`                                                     |
| 13 | `fig:joint`      | `figures/fig_joint.tex`      | 双纵轴：左轴部署成本、右轴 Δlp，11 档密度上的可部署窗口           | 成本 86.0–482.2 ms/层；窗口 0.20–0.278；144 题锚点 Δlp −0.066～−0.152 | `experiments/EXP-20261211-01_dens_full_sweep/{kernel_dens_grid,full_sweep_summary}.json`、`experiments/EXP-20261127-07_p2_dens_sweep/x144/c1_recompute_x144.json` |

***

## 2. 逐图明细

### 图 1 `fig:cost`（Measured consequences of the platform constraints）

**(a) 16K 每层耗时（堆叠横柱，单位 ms/层）**

| 条目          | compute | mask build | launch |  合计 |
| ----------- | ------: | ---------: | -----: | --: |
| skip s=0.10 |    96.3 |          0 |  0.076 |  96 |
| skip s=0.19 |   174.0 |          0 |  0.076 | 174 |
| ours dense  |   804.1 |          0 |  0.076 | 804 |
| vendor+mask |   522.3 |      243.7 |  0.076 | 766 |
| dense PFA   |   522.3 |          0 |  0.076 | 522 |

- 数据文件：`results/p4/PFA_fair_comparison.md`（四臂实测表）、`experiments/EXP-20261120-02_pfa_fair_compare/`。

- 口径：vendor+mask 的 243.7 ms 是 \[L,L] 掩码构建，单独计入；launch 为 75.5 µs 发射地板，取自 `results/p1/constants_20261109.json` 的 `launch_vector_us`。

- 图中标注的 1.47× 与 3.0× 均由上表相除得到（766/522、522/174）。

**(b) 发射开销核算**

- fused：174.1 ms（一次融合发射）；per-block：174.1 + 324.2 = 498 ms。

- 324.2 ms 由「每核约 4.3×10³ 次发射 × 75.5 µs」推得，属推导值而非单独实测；发射地板见 `results/p1/constants_20261109.json`。

- 数据文件：`results/p1/constants_20261109.json`、`results/p1/summary_compute_bs_20261109.md`。

**(c) decode 单步节省 ΔT\_step（ms）**

| batch | ΔT\_step | N\_be |
| ----: | -------: | ----: |
|     1 |     1.87 |  1450 |
|     4 |    11.66 |   232 |
|     8 |    39.42 |    69 |

- 数据文件：`experiments/EXP-20261122-03_decode_sparse_inmodel/`；`N_be = T_compress / ΔT_step`，T\_compress = 2.71 s。

- 与图 11 的 (b) 面板同源。

***

### 图 2 `fig:motivation`

**(a) 16K TTFT 分解（s）**

- dense：26.13 s，其中 attention 14.63 s（56.0%），other 11.50 s。

- 两段式：17.10 s，其中 attention 5.70 s，other 11.37 s。

- 数据文件：`experiments/EXP-20261122-02_ttft_sfa/ttft_c2.json`、`experiments/EXP-20261127-07_p2_dens_sweep/ONLINE_TTFT_16384_d020.md`。

- 注：17.10 s 含 stage 2 重排 30.8 ms/层；仅换 attention 核为 16.19 s（1.61×）。

**(b) 八选择器质量-成本散点（14B，16K，d020）——已从图 2 删除，仅作图 12(a) 的数据记录**

| 选择器        |     召回 | 选择成本 ms/层 |
| ---------- | -----: | --------: |
| static     | 0.3333 |       1.5 |
| random     | 0.2552 |      84.9 |
| MoBA       | 0.3639 |      90.8 |
| Quest      | 0.3369 |     136.4 |
| InfLLM     | 0.4340 |     189.5 |
| XAttention | 0.3520 |     380.5 |
| oracle     | 0.5817 |     115.1 |
| two-stage  | 0.5738 |      30.8 |

- 数据文件：`results/p4/w2_20261124/merged/sel_matrix.jsonl`，汇总见 `results/p4/w2_20261124/w2_report_matrix.md`、`paper_draft/TABLES_20261124_论文表格包.md` 表 1。

- 口径：除 two-stage 为部署 kernel 实测外，其余为 Python 参考实现，只可比次序、不可比绝对值。

***

### 图 3 `fig:keypath`（单块关键路径）

- 分段（µs）：cube S 0.5；softmax×6 16.0；cast+NZ 7.0；L1→L0A 5.5；cube PV 0.5；sync 7.6；合计 37.1。

- 算术占比 1.0 µs（3%），串行向量/DMA 链 36.1 µs（97%）。

- 数据文件：`results/p1/constants_20261109.json`（`p2_a_tile_us`、`p2_b_blk_us`）、`results/p1/summary_compute_20261109.md`、`results/p1/compute_bs_20261109_144738.csv`。

- 注：分段宽度按实测阶段计数绘制，总量为拟合的 `b_blk = 37.1 µs`。

***

### 图 4 `fig:leaveout`（分阶段留出误差）

| 阶段              | MAPE (%) | 最大误差 (%) |
| --------------- | -------: | -------: |
| compute (block) |      7.9 |     17.0 |
| compute (fused) |      0.8 |      1.6 |
| move            |      2.7 |      6.6 |
| select          |     10.3 |     13.7 |
| score           |      7.2 |     12.5 |

- 数据文件：`results/p1/model_fit_20261109.md`（第 2 节留出验证）、`results/p1/constants_20261109.json`（`validation` 段）、`experiments/EXP-20261111-01_costmodel_p2/results/p2_model_fit_20261111.md`（compute(block) 的 7.9/17.0）。

- 口径：留出配置完全不参与拟合；compute 同时给出逐块（block）与融合（fused）两种实现口径。

***

### 图 4b `fig:anchors`（16K 锚点预测对实测）

| 点 | 实测密度 s | 实测 (ms/层) | 预测 (ms/层) | 相对误差 |
| --- | ---: | ---: | ---: | ---: |
| d010 | 0.1015 | 96.3 | 99.4 | +3.2% |
| d020 | 0.1862 | 173.9 | 171.6 | −1.3% |
| d030 | 0.2746 | 250.4 | 246.8 | −1.4% |
| dense (L27) | 1.0000 | 841.9 | 870.6 | +3.4% |

- 数据文件：`paper_draft/02_paper_full_zh.md` 表 13（16K 三锚点）；`results/p2/e2e/EXP04/L16384/layer27/sfa_kdense.log`（dense 实测 841.948 ms）；`results/p4/H1_breakpoint.json`（dense 预测 870.574 ms）。

- 口径：三个密度锚点采用 7 层 × 3 档共 21 点留一法，每点由其余 6 层拟合的模型预测；dense 端点不参与任何拟合。图中虚线为 ±5%；名义密度 0.20 代入会把 d020 误差从 −1.3% 抬到 6.1%，属输入口径错位而非模型误差。

***

### 图 5 `fig:boundary`（可盈利边界，16K）

- 曲线：dense 522.3；kernel `12.76 + 857.81 s`；deployed `50.76 + 857.81 s`（ms/层）。

- 留一法预测点：kernel (0.1015, 99.4)、(0.1862, 171.6)、(0.2746, 246.8)；deployed 为 kernel 加 30.8 ms：(0.1015, 130.2)、(0.1862, 202.1)、(0.2746, 277.4)；在线工作点 (0.2039, 204.75) 为实测。

- 盈亏平衡：kernel ≈0.59，online 0.550（图中标 0.55）。

- 数据文件：`results/p1/breakeven_20261109.md`、`results/p1/breakeven_20261109.json`、`results/p1/constants_20261109.json`。

- 注：可行密度带 0.204–0.224 来自图 7(b) 的六密度扫描结果。

***

### 图 6 `fig:overview`

- 系统结构示意图，不含实测数据；组件与数据流对应第 5 节正文。

***

### 图 7 `fig:results`

**(a) 预填成本（ms/层，d020）**

|  长度 | dense PFA | kernel | selection |     合计 |   加速比 |
| --: | --------: | -----: | --------: | -----: | ----: |
|  8K |     131.0 |  46.48 |      7.93 |  54.41 | 2.41× |
| 16K |     522.3 | 174.08 |     30.76 | 204.84 | 2.55× |
| 32K |   2123.4 | 653.87 |      96.17 |  750.04 | 2.83× |

- 数据文件：`paper_draft/TABLES_20261124_论文表格包.md` 表 3；`results/p4/`；`experiments/EXP-20261119-02_block_rerank_select_stage2_pipeline/`；32K 稠密 PFA 为 7 层实测均值 2123.37 ms/层（`experiments/EXP-20261121-02_len_anchor_8k32k/anchor_report.json`）。

- 32K 的 stage 2 按 stage 1 比例外推。

**(b) 六密度精度扫描（16K，Δlp 与单侧 95% 上界）**

7B（`experiments/EXP-20261127-07_p2_dens_sweep/sweep_summary.csv`）：

| s\_actual |     Δlp |   UB95 |
| --------: | ------: | -----: |
|     0.165 | +0.0621 | 0.3024 |
|    0.1846 | −0.0126 | 0.2024 |
|    0.2039 | −0.0643 | 0.1479 |
|    0.2236 | −0.0352 | 0.1681 |
|    0.2431 | −0.1329 | 0.0639 |
|    0.2628 | −0.1276 | 0.0192 |

14B（`experiments/EXP-20261128-09_p2_dens_sweep_14b/sweep_summary.csv`）同网格六点。

- 可行带 0.204–0.224 即上表中 C1/C2/C3 全部通过的两档。

***

### 图 8 `fig:attrib`（精度差距归因，7B/16K/d020）

**(a) 按针深度的候选命中与保留命中（8 个探针任务等权平均）**

|  针深度 | candidate hit | kept hit | stage-1 miss | stage-2 miss |
| ---: | ------------: | -------: | -----------: | -----------: |
| 0.10 |         0.739 |    0.333 |        0.261 |        0.406 |
| 0.25 |         0.897 |    0.394 |        0.103 |        0.504 |

- 口径：number 与 uuid 各 2 个种子、深度 0.10/0.25，共 8 个探针任务等权平均；stage-1 miss = 1 − candidate hit，stage-2 miss = candidate hit − kept hit。深度 0.50 无探针数据，故不绘。

**(b) 按层段的保留/丢失注意力质量（%，8 任务等权平均）**

| 层段     |  kept |  lost | 合计 | kept-hit rate |
| ------ | ----: | ----: | -: | ------------: |
| L0–3   |  5.1 | 12.0 | 17.1 | 0.10 |
| L4–9   |  7.6 |  4.0 | 11.6 | 0.33 |
| L10–17 | 12.1 |  4.7 | 16.8 | 0.42 |
| L18–27 | 37.5 | 17.0 | 54.5 | 0.45 |

- 口径：逐层实际丢失质量取自探针 `rows[].loss`（head 求和）；kept = 28·Σneed_mass_mean − lost，再按任务总质量归一后对 8 个任务等权平均；kept-hit rate 为层内 `keep_hit` 的层平均。

- 数据文件：`experiments/EXP-20261119-04_g23_attribution_layer_density/data/g23probe_d020_*.json`（仅 8 个主探针，不含 `blk64`/`lad` 变体）。

- 分析脚本：`experiments/EXP-20261119-04_g23_attribution_layer_density/scripts/p3_g23_probe.py`、`p3_g23_probe_report.py`。

***

### 图 9 `fig:robust`

**(a) 14B 跨任务 Δlp（16K，d020，配对 95% CI）**

| 任务           |   n |     Δlp | 95% CI              |     Δacc |
| ------------ | --: | ------: | ------------------- | -------: |
| PPL          |  10 | −0.1267 | \[−0.1431, −0.1101] | −13.1 pp |
| LongBench v2 |  23 | −0.0692 | \[−0.2598, +0.1008] |  +4.4 pp |
| RULER        | 160 | +0.2192 | \[+0.0542, +0.3878] |  −1.8 pp |

- 汇总来源：`paper_draft/02_paper_full_zh.md` §5.4（跨任务扩展表）。

- 注：RULER/LongBench/PPL 的逐任务原始 JSON 未收入当前仓库快照，汇总表为唯一留存口径；32K/多针部分见下。

**(b) 长度与任务结构（Δtok，pp，95% CI）**

| 场景      |  Δtok | 95% CI          | 来源                                                  |
| ------- | ----: | --------------- | --------------------------------------------------- |
| 7B 32K  |  +2.8 | \[−4.1, +11.8]  | `EXP-20261128-08_p2_ext_eval/EXT_EVAL_P1-2.md` §1   |
| 14B 32K |  −5.1 | \[−10.3, −0.1]  | `EXP-20261128-08_p2_ext_eval/EXT_EVAL_P1-2.md` §3.1 |
| 7B 64K  |   0.0 | \[0, 0]         | 同上 §3.2                                             |
| 多针 k=2  | −16.6 | \[−21.6, −11.5] | 同上 §2                                               |

- 原始数据：`experiments/EXP-20261128-08_p2_ext_eval/{dense_32k,s020_32k,multi2_m_dense,multi2_m_s020}.json`、`experiments/EXP-20261129-01_p2_ext_eval_32k14b_64k/{32k14b,64k7b}/*.json`。

***

### 图 10 `fig:crossmodel`（跨模型迁移，16K，d020）

| 模型          | dense TTFT (s) | sparse TTFT (s) | 含选择加速比 | attention 占比 |    Δacc |
| ----------- | -------------: | --------------: | -----: | -----------: | ------: |
| Qwen2.5-7B  |          26.13 |           17.10 |  1.53× |        56.0% | −0.4 pp |
| Llama-8B    |          32.69 |           20.13 |  1.62× |        59.6% | −0.4 pp |
| Qwen2.5-14B |          58.93 |           35.81 |  1.65× |        60.7% | −3.1 pp |

- 数据文件：`experiments/EXP-20261126-01_w5_cross_model/ttft_Qwen2.5-14B-Instruct.json`、`ttft_Qwen2.5-7B-Instruct-hf.json`、`ttft_DeepSeek-R1-Distill-Llama-8B.json`，汇总见同目录 `p5_speed.md`；7B 的 26.13/17.10 取自 `EXP-20261127-07_p2_dens_sweep/ONLINE_TTFT_16384_d020.md`（完整在线流水线直测，与 §6.2 一致）。

- 注：14B/8B 的 dense 为单次实测，sparse 为 9 条样本 `ttft_plus_sel_ms` 的模型中位数（35.81/20.13 s），加速比由同一组数值得出（58.93/35.81=1.65×、32.69/20.13=1.62×）。7B 沿用 §6.2 的在线直测批次（26.13/17.10 s，1.53×），其 attention 占比 56.0% 亦来自该批次。`artifact/MANIFEST.md` 中 T10 引用的 `EXP-20261124-01` 为更早一版测量（14B 87.21→64.04 s），与本图口径不可混用。Δacc 取自 `EXP-20261124-01`（14B −3.1 pp、8B −0.4 pp），与 `TABLES_20261124_论文表格包.md` 表 12 一致。

***

### 图 11 `fig:decode`

**(a) 单步时延（ms，16K）**

| batch |  dense |     s4 |    s28 |  s4 加速 |
| ----: | -----: | -----: | -----: | -----: |
|     1 | 299.58 | 297.71 | 311.16 | 1.006× |
|     4 | 307.73 | 296.07 | 316.56 | 1.039× |
|     8 | 333.78 | 294.36 | 348.96 | 1.134× |

**(b) 请求级净节省**

- 净收益 `N·ΔT_step − T_compress`，T\_compress = 2.71 s；回本点 1450/232/69 步（batch 1/4/8）。

- 数据文件：`experiments/EXP-20261122-03_decode_sparse_inmodel/`、`experiments/EXP-20261119-03_p3_decode_reuse/data/decode_reuse_16k_*.json`。

- 口径：s28 为逐 query 头压缩，KV 读取量是 dense 的 1.42 倍，故各 batch 均亏损。

***

### 图 12 `fig:selectors`

**(a) 质量-成本散点**：同图 2(b)，数据来自 `results/p4/w2_20261124/merged/sel_matrix.jsonl`。

**(b) 端到端 Δtoken accuracy（pp）**

| 臂         |   Δacc | 95% CI            |
| --------- | -----: | ----------------- |
| two-stage |  −3.14 | \[−7.17, +0.54]   |
| Oracle    |  −4.60 | \[−9.57, −0.22]   |
| InfLLM    | −25.12 | \[−33.25, −17.45] |
| Quest     | −30.95 | \[−38.49, −23.61] |

- 数据文件：`experiments/EXP-20261126-02_w3_baseline_e2e/`（`W3_REPORT.md`），汇总见 `paper_draft/TABLES_20261124_论文表格包.md` 表 12。

- 口径：14B、16K、36 个 NIAH 任务、d020；四臂共用「逐 head 块掩码 + vendor PFA」路径，只换选择器。

***

### 图 13 `fig:joint`（精度-速度-密度联合图，16K，7B）

**左轴：部署成本（ms/层）** = kernel 实测 + 38.0 ms 在线选择常数。kernel 由 11 档密度微基准给出，dense 基线 522.3，2× 判据线 261.15。

| 实测密度 s | kernel (ms/层) | deployed (ms/层) |
| ---: | ---: | ---: |
| 0.0683 | 48.04 | 86.04 |
| 0.1093 | 86.83 | 124.83 |
| 0.1558 | 126.01 | 164.01 |
| 0.2039 | 165.61 | 203.61 |
| 0.2546 | 204.18 | 242.18 |
| 0.3029 | 243.73 | 281.73 |
| 0.3521 | 284.42 | 322.42 |
| 0.4014 | 324.44 | 362.44 |
| 0.4516 | 364.28 | 402.28 |
| 0.5046 | 405.98 | 443.98 |
| 0.5511 | 444.19 | 482.19 |

**右轴：Δlp**。144 题六档为权威锚点（三角形 + 单侧 95% 下界须，n=144、8 seed）；36 题 11 档为空心圆，仅表达曲线形状。

| s | Δlp (144 题) | 单侧 95% 下界 |
| ---: | ---: | ---: |
| 0.1650 | −0.0662 | −0.2053 |
| 0.1846 | −0.0795 | −0.2160 |
| 0.2039 | −0.1112 | −0.2453 |
| 0.2236 | −0.1004 | −0.2417 |
| 0.2431 | −0.1516 | −0.2865 |
| 0.2628 | −0.1153 | −0.2357 |

- 36 题 11 档 Δlp 依次为 −0.3593、−0.125、−0.0393、−0.0643、−0.095、−0.1637、−0.0831、−0.1176、−0.0577、−0.0301、−0.0368。

- 可部署窗口 [0.20, 0.2778]：左边界为实际工作点 0.20，右边界为实测部署成本曲线与 2× 线 261.15 的线性插值交点。

- 数据文件：`experiments/EXP-20261211-01_dens_full_sweep/kernel_dens_grid.json`、`full_sweep_summary.json`、`fig_joint_coords.json`；144 题锚点 `experiments/EXP-20261127-07_p2_dens_sweep/x144/c1_recompute_x144.json`。

- 生成脚本：`experiments/EXP-20261211-01_dens_full_sweep/make_fig_joint.py`（`--summary full_sweep_summary.json --out figures/fig_joint.tex`）。

- 口径：该图替代原六档精度图（`fig_accgap`），因其右轴已含同一批 144 题锚点与下界；14B 六档与 C3 坍缩计数改由正文陈述。

***

## 3. 保留表格

论文中唯一保留的表格为 `tab:ablation`（16K 消融），已对采纳项与关键增益加粗。数据来源：

- `results/p4/ablation_summary.md`

- `experiments/EXP-20261120-01_blk_granularity_ctrl/data/*.json`（块粒度）

- `results/budget_curves.json`、`experiments/EXP-20261111-02_scorevar_budget/results/budget_alloc_report.md`（per-head 预算 +2.1 pp）

- `experiments/EXP-20261110-04_guardfix/`、`EXP-20261110-05_sfa_v2_pipeline/results/timing_accuracy_v2.md`（护栏与流水 v1/v2）

## 4. 需注意的口径边界

1. 图 1(b) 的 324.2 ms 为推导/外推值，正文与图注均已标注；32K 稠密 PFA 已改为实测 2123.37 ms/层，32K stage 2 仍为按比例外推。
2. 图 2(b) 与图 12(a) 中除 two-stage 外的选择器成本是 Python 参考实现，仅可比排序；two-stage 为部署 kernel 实测。
3. 图 10 使用 W5 跨模型实测，不复用 `artifact/MANIFEST.md` T10 的旧版 24-01 数据。
4. 图 9(a) 的 RULER/LongBench/PPL 原始逐任务 JSON 不在当前仓库快照内，汇总表 `02_paper_full_zh.md` §5.4 为留存口径；若需重放，须按该节任务配置重跑。

