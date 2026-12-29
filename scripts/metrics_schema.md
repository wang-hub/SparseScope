# P1 指标与数据 Schema（冻结版 v1.4）

> 冻结日期：2026-11-08（P1.1）
> 依据：`01_研究思路_评估驱动设计.md` §5.2–5.5、`05_P0可行性验证报告_G0.md`
> 约束：本文件冻结后，P1 所有 bench 脚本与结果表必须遵守；如需变更，升 `schema_version` 并在文末记录。

---

## 1. 四段开销拆分（唯一口径）

任一稀疏 attention 方案的成本拆为四段，缺一不可：

```
T_sparse = T_score + T_select + T_gather + T_compute(s)
ρ        = (T_score + T_select + T_gather) / T_dense_attn
加速比    = T_dense_attn / T_sparse
```

| 段 | 含义 | 310P 执行单元 | 主要成本项 |
|---|---|---|---|
| `score` | 为每个候选块计算重要性代理（min/max、对角线、池化、近似 QK） | Cube（精确 QK）/ Vector（min-max、池化） | 读 K 的字节数、归约指令数 |
| `select` | 由分数选出 top-k 块或按阈值过滤 | Vector + AI CPU | 排序/阈值开销、是否引入同步 |
| `gather` | 把选中块重排为连续 KV（310P 无 paged，必须重排） | DMA | 对齐放大、gather 分散度 |
| `compute` | 对选中块做稠密 FA | Cube | 有效 TFLOPS |

`T_dense_attn` 的参考值来自 P0 基线拟合的二次项：`T_dense_attn(L) ≈ b·L²`，`b = 2.267e-8 s/token²`（含 softmax，16K 时 5.44 s）。**P1 阶段先用该值做 ρ 的分母；P2 起改用 kernel 级实测。**

---

## 2. 指标清单

### 2.1 原始指标（每个 bench 行必须记录）

| 指标 | 符号 | 单位 | 采集方式 |
|---|---|---|---|
| 墙钟耗时 | `t_us` | µs | `torch.npu.Event` 计时，warmup 后取重复中位数 |
| 逻辑字节 | `logical_bytes` | byte | 按 §3 的公式计算 |
| 物理字节 | `physical_bytes` | byte | 可测则填，不可测填 `-1` |
| 浮点运算量 | `flops` | FLOP | 仅 `compute` 段非零 |
| 执行单元 | `unit` | enum | `cube / vector / aicpu / dma / mixed` |
| 是否同步 | `sync` | 0/1 | 该段是否引入 host-device 或核间同步 |
| 重复次数 | `repeat` | int | 有效测量次数（不含 warmup） |

### 2.2 派生指标（只在汇总表中出现，不写回原始表）

| 指标 | 公式 | 用途 |
|---|---|---|
| 单位成本（打分） | `ns_per_block = t_ns / n_blocks` | 跨 shape 可比 |
| 单位成本（搬运） | `ns_per_KB = t_eff_ns / (logical_bytes/1024)` | 与带宽对照 |
| 单位成本（选择） | `ns_per_call = t_ns` | 判断是否值得融合 |
| 有效带宽 | `bw_eff_gbps = logical_bytes / t_eff_s / 1e9` | 与峰值带宽对照；**必须扣除空载基线** |
| 搬运放大率 | `amplification = physical_bytes / logical_bytes` | 无 profiler 时用 `t_eff / t_eff_contig` 近似 |
| 有效算力 | `tflops = flops / t_s / 1e12` | 与 88 TFLOPS FP16 对照；**compute-bound 行只报此值，`bw_eff_gbps` 填 `-1`** |
| 算术强度 | `ai = flops / physical_bytes` | roofline 定位 |
| 选择开销占比 | `ρ = (T_score+T_select+T_gather)/T_dense_attn` | 判断值不值得做 |
| 有效加速 | `speedup = T_dense_attn / T_sparse` | 唯一进论文的加速数 |
| break-even 稀疏度 | 计算主导 `s* ≈ 1-ρ`；带宽主导 `B_meta + B_sel·(1+amp) < B_dense` | 算法边界 |

---

## 3. 逻辑字节 / FLOPs 计算口径

设 `B`=块大小（token），`d`=head_dim，`H`=KV head 数，`n_blk = L/B`，`n_sel`=选中 token 数，`dtype_bytes`（fp16=2）。

| 段 | 逻辑字节 | 说明 |
|---|---|---|
| `score`（min-max / 池化） | `n_blk · B · d · dtype_bytes` | 只读 K；若同时读 V 则乘 2 |
| `score`（精确 QK） | `L · d · dtype_bytes`（Q）+ `n_blk · B · d · dtype_bytes`（K） | 读全部 Q |
| `select` | `n_blk · 4`（读分数）+ `k · 8`（写索引，int64） | 忽略中间栈 |
| `gather` | `n_sel · 2 · H · d · dtype_bytes` | K 和 V 各一份 |
| `compute` | `flops = 4 · L · n_sel · H · d` | QKᵀ 两次乘加 + PV 两次乘加 |

> `physical_bytes` 必须包含对齐填充：以 `align_bytes ∈ {512, 2048}` 向上取整，且按 DMA 最小传输粒度计。

---

## 4. 原始数据表 Schema（长表，UTF-8 CSV）

### 4.1 通用列（所有 component 必填）

| 列 | 类型 | 取值 / 说明 |
|---|---|---|
| `schema_version` | str | 固定 `p1.0` |
| `exp_id` | str | `EXP-YYYYMMDD-NN`，与实验目录一致 |
| `component` | enum | `score / select / gather / compute` |
| `variant` | str | 如 `minmax`、`diag_s4`、`topk`、`contig_dma`、`token_gather`、`sparse_gemm` |
| `device` | str | `Ascend310P1` |
| `dtype` | enum | `fp16 / fp32 / int8 / int64` |
| `repeat` | int | 有效测量次数 |
| `t_us` | float | 中位耗时（µs） |
| `t_p90_us` | float | P90 耗时（µs），用于识别抖动 |
| `logical_bytes` | int | §3 口径 |
| `physical_bytes` | int | 不可测填 `-1` |
| `flops` | int | 非 compute 段填 `0` |
| `unit` | enum | `cube / vector / aicpu / dma / mixed` |
| `sync` | 0/1 | 是否引入同步 |
| `note` | str | 自由文本（不得含逗号，或加引号） |

### 4.2 维度列（按 component 选填，未用填 `-1`）

| 列 | 类型 | 适用 component |
|---|---|---|
| `L` | int | 全部 |
| `batch` | int | 全部 |
| `n_heads` | int | score / gather / compute |
| `head_dim` | int | score / gather / compute |
| `block_size` | int | score / select / gather / compute |
| `n_blocks` | int | score / select |
| `k` | int | select |
| `density` | float | compute（0–1） |
| `align_bytes` | int | gather（512 / 2048） |
| `gather_pattern` | enum | gather：`contig / uniform / cluster8 / cluster16 / sorted` |
| `n_sel_tokens` | int | gather / compute |

### 4.3 示例行

```csv
schema_version,exp_id,component,variant,device,dtype,repeat,t_us,t_p90_us,t_null_us,logical_bytes,physical_bytes,flops,bw_eff_gbps,amp_vs_contig,unit,sync,L,batch,n_heads,head_dim,block_size,n_blocks,k,density,align_bytes,gather_pattern,n_sel_tokens,note
p1.1,EXP-20261108-04,gather,contig_dma,Ascend310P1,fp16,700,265.0,288.0,262.0,8388608,-1,0,280.0,1.0,dma,0,16384,1,4,128,128,128,-1,-1,2048,contig,8192,K_only;copy_
```

---

## 5. 测量协议（统一）

1. **计时**：`torch.npu.Event(enable_timing=True)` 包住被测段，`torch.npu.synchronize()` 前后各一次；每配置 warmup ≥10 次、测量 ≥50 次，取中位数与 P90。
2. **抖动判定**：`CV = std/mean > 5%` 时重跑；连续两次仍超标则记录并在 `note` 标注 `noisy`。
3. **隔离**：同一时刻只跑一个 bench 进程；长序列相关实验遵守 P0 的隔离协议（独立进程 + 间隔 ≥10 s）。**本 bench 只用小张量（≤64 MB），不受长请求复位问题影响。**
4. **孤立 vs 融合**：每个组件测"孤立版"与"融合版"两个数，差值即融合收益（写入 `variant` 后缀 `_fused`）。
5. **发射地板**：310P 单算子固定开销 ~60–80 µs。被测段 `t <= 1.5 × t_null` 时判为 `launch_bound`，`bw_eff_gbps` 与单位成本一律填 `-1`，不得据此下带宽结论；必须放大工作量或换更小的 `unit` 重测。
6. **多规模**：内存受限段至少测两档工作集（如 32 MB / 64 MB），以"远大于发射地板"的点为准。工作集小于 L2 容量时重复读取会命中缓存，测到的是缓存带宽；**64 MB 为当前 310P 的稳态口径**。
7. **variant 命名**：同一 `component` 下 variant 必须唯一可区分（如 `qk_exact` 的 prefill/decode 用 `block_size`/`flops` 区分，不得复用同名行）。
8. **字节口径**：`logical_bytes` 一律按 §3 公式；`physical_bytes` 仅在 msprof 可得时填写，否则 `-1` 并用时间放大率近似。
9. **因果口径（compute 专用）**：`flops` 必须注明因果（causal）还是全量（non-causal），写入 `note`。非因果按完整 `L×n_sel` 计，因果等价近似为其一半；跨来源比较前必须先折算，否则会把 2× 的掩码差异误读成 kernel 差距。
10. **边际成本优先（compute 专用）**：单点 `t_eff` 在低密度/小规模会被 tiny 基线高估（tiny 算子常走不同慢路径，基线远大于真实截距）。**必须用 `t = c + k·n_sel` 的最小二乘斜率报 `k`（µs/token）与边际 TFLOPS**，单点值只用于看趋势。
11. **显存预算**：MindIE 常驻占 78/89 GB，物化 `L×n_sel` score 矩阵的变体必须设 `MEM_BUDGET_MB`（当前 768），超预算记 `SKIP` 而非硬跑；此类大张量点若出现非单调耗时（分配抖动），只作定性对照，不作定量依据。

---

## 6. 文件命名与存放

| 类型 | 路径 |
|---|---|
| 原始数据 | `results/p1/<component>_<variant>_<YYYYMMDD>.csv` |
| 汇总表 | `results/p1/summary_<component>_<YYYYMMDD>.md` |
| 模型常数 | `results/p1/constants_<YYYYMMDD>.json`（P1.6 产出） |
| 板端副本 | `/home/HwHiAiUser/sparse_attn_p0/results/p1/` |

---

## 7. 与 P0 基线的衔接

| 量 | 来源 | 用途 |
|---|---|---|
| `b = 2.267e-8 s/token²` | P0 `p0_fit_prefill.py` | `T_dense_attn(L)` 的快速估计 |
| `T_dense_attn(16K) = 5.44 s` | 同上 | ρ 的分母 |
| decode 9.0 tok/s @ batch=1 | P0 `baseline_20261108.csv` | P3 的对照基线 |
| 峰值读带宽 **204.8 GB/s**（LPDDR4X-4266） | 规格；P1.2 实测 64K 单趟归约 204 GB/s 吻合 | 有效带宽的分子对照 |
| copy 的读侧有效带宽 93.4 GB/s | P1.4 | 仅计读侧字节；按总线流量（读+写）折算约 175 GB/s ≈ 85% 峰值 |

---

## 8. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| p1.0 | 2026-11-08 | 初版冻结：四段拆分、指标、字节口径、CSV schema、测量协议 |
| p1.1 | 2026-11-08 | P1.4 实测发现 ~250 µs 单算子固定开销会淹没搬运差异：新增 `t_null_us`、`bw_eff_gbps`、`amp_vs_contig` 三列；带宽统一按 `t_eff = t - t_null` 计算；计时改为批量发射 |
| p1.2 | 2026-11-08 | P1.2 打分 bench 修订：新增发射地板判定（`t <= 1.5·t_null` → `launch_bound`）、多规模稳态口径、variant 唯一性规则；compute-bound 行只报 TFLOPS；**带宽参照由 68/121 GB/s 修正为 204.8 GB/s（与 64K 实测 204 GB/s 吻合）**，P1.4 的 93.4 GB/s 明确为读侧口径 |
| p1.3 | 2026-11-09 | P1.3 选择 bench 修订：①`batch` 列在 `select` 段表示每层分数向量数 M（此前误固定为 1）；②选择段空载基线分两类——host roundtrip（含同步，~224 µs）与 npu launch（~84 µs），单 kernel 的 bool mask（~57 µs）可低于 elementwise 基线，此时按原始 `t_us` 报，不扣基线；③`topk` 必须显式记录 `sorted` 参数，310P 上 `sorted=False` 为慢路径（见 `note`）；④阈值与 top-k 对比必须同密度（阈值分位数 `1-k/n_blk`） |
