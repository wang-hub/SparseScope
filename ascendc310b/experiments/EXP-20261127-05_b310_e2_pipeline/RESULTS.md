# E2-1 流水/向量优化：消除标量行广播

> 日期：2026-11-27。改动：`op_kernel/sparse_flash_attention.cpp` 的 `BcastRows`。
> 对照基线：v7 全串行（`experiments/EXP-20261127-04_b310_e1_baseline`）。
> 工具：`msprof --ai-core=on`（板端），固定用例 L=4096 / Hq=Hkv=8 / dens=0.3（dens_real=0.343）。

## 1. 剖析驱动的定位

v7 固定用例 29.98 ms 的流水占比：

| 流水 | 时间(µs) | 占比 |
|---|---|---|
| Vector | 21677 | 74% |
| **Scalar** | **11054** | **37.7%** |
| MTE3 | 1943 | 6.6% |
| MTE1 | 1809 | 6.2% |
| MTE2 | 1588 | 5.4% |
| Fixpipe | 1361 | 4.6% |
| Cube(MAC) | 1329 | **4.5%** |

结论：Cube 几乎空闲；瓶颈是 **Vector + Scalar**。Scalar 大头是 `BcastRows` 每块两次、每次
128 次 `GetValue + Duplicate`（行广播 `rep[r][c]=rm[r]`），外加 `V_S/S_V` 同步。

## 2. 改动

`BcastRows` 由「标量循环」改为「纯 Vector 流水」：

1. `Brcb(t8, src, 16, {dstBlkStride=1, dstRepStride=8})` → `t8[128][8]`，每行 = `src[r]` 重复 8 次；
2. 16 次 UB→UB `DataCopy`（`blockCount=128, blockLen=1, srcStride=0, dstStride=15`）
   把 `t8` 横向拼成 `rep[128][128]`。

`Brcb` 与 UB→UB `DataCopy` 都在 PIPE_V（`NdToNz` 已证明后者可用），与前后向量运算同序，
**无需 `V_S/S_V` 标量同步**。新增 4KB `tmp8Buf_`。

## 3. 结果

### 3.1 剖析对比（同一固定用例）

| 流水 | v7 | E2-1 | 说明 |
|---|---|---|---|
| 总时间 | 29981 µs | **26653 µs** | −11.1% |
| Scalar | 11054 (37.7%) | **1375 (5.3%)** | 标量循环基本消除 |
| Vector | 21677 (74%) | 18814 (72%) | 降 2.9 ms |
| Cube | 1329 (4.5%) | 1329 (5.1%) | 不变 |
| MTE3/MTE1/MTE2/Fix | ~6% 各 | ~6% 各 | 不变 |

Scalar 名义 −9.7 ms，实际总时间仅 −3.3 ms：说明标量原本部分与 Vector 重叠。

### 3.2 端到端（E1 网格，Hq/Hkv=8/8）

| L | 稠密 v7 → E2 | 稠密加速 | dens0.1 v7 → E2 | 稀疏加速 |
|---|---|---|---|---|
| 2048 | 21.79 → 19.59 ms | 1.11× | 5.37 → 4.79 ms | 1.12× |
| 4096 | 82.58 → 74.30 ms | 1.11× | 14.55 → 12.96 ms | 1.12× |
| 8192 | 323.89 → 291.47 ms | 1.11× | 45.56 → 40.50 ms | 1.13× |
| 16384 | 1355.29 → 1214.45 ms | 1.12× | 157.86 → 140.80 ms | 1.12× |

有效算力：16K/dens0.1 由 ~397 → **~445 GFLOP/s**；16K 稠密由 ~409 → ~456 GFLOP/s。

### 3.3 正确性

标准用例 0–7、31 全部通过，maxrel < 5.3e-4，无 nan/inf（与 v7 同量级）。
回归：`scripts/run_cases.sh 0 1 2 3 4 5 6 7 31`。

## 4. 结论与下一步

- 标量瓶颈已消除，**Vector 成为唯一主瓶颈（72%）**，且约 28% 时间在等 Cube/Fixpipe 回弹。
- E2-2（流水重叠）方向：把 S/PV 两次 Cube 及其 Fixpipe 回弹藏到相邻块的 Vector（softmax/acc）
  之下，需 L0B、L0C 双缓冲；目标是压掉 Vector 的 28% 等待。
- 风险：310B 事件语义苛刻（无 FIX_V、`QUE_MAX_EVENT=8`、flag 必须闭合），需逐步改、逐步回归。
