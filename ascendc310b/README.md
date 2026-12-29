# 310B 稀疏注意力移植（Ascend C / dav_m300）

> 最后整理：2026-11-27。
> 发布说明：本仓库保留 310B 的核心构建/运行脚本与实验文本摘要；原始运行产物（results/、.bin/.npy、完整实验日志、结果 CSV）不随仓库发布，文中提到的原始文件路径用于溯源，按 README §4 重跑脚本即可重新生成。
> 一句话状态：**单 tile 数值正确性 + 竞态稳定性已收口**——9 个标准用例 + 7 个边界阶梯用例
> 全部通过，maxrel < 5.3e-4，无 nan/inf；case31 压测 40/40、case6 压测 25/25 稳定。
> 已完成 E2 流水重叠（K/V 双缓冲预取 + PV 回弹间隙填充）：固定用例 29.98 → 22.72 ms（1.32×），
> dens0.1 全 L 约 1.33–1.35×，全用例回归仍逐位正确；Vector 已成为唯一瓶颈（84.8%）。
> 板端已就位 Qwen2.5-1.5B-Instruct（`head_dim=128` 正好匹配 kernel），E5 真实模型验证已列入计划（§4）。

本目录收纳 310B 平台的**全部**算子源码、实验、脚本与结论，与 310P 主线（`../`）隔离。
310B 在论文中的定位是**跨平台可移植性实证**：该板无厂商 PFA/IFA、且只有 1 个 AI Core，
性能对等结论仍在 310P 给出，310B 只证明「同一套算法/数值路径可在不同代际硬件落地」。

## 目录结构

```
ascendc310b/
├── README.md                 # 本文件：状态、硬件语义清单、复现流程
├── PLAN_实验计划.md           # 实验总体思路与阶段计划
├── op_host/                  # 算子 host 侧（tiling + 注册）
│   ├── sparse_flash_attention.cpp
│   └── sparse_flash_attention_tiling.h
├── op_kernel/
│   └── sparse_flash_attention.cpp   # 310B 核心 kernel（v7 最终稳定版）
├── test/
│   └── sparse_flash_attention_main.cpp
├── experiments/              # 310B 实验归档
│   ├── EXP-20261126-02_b310_hw_probe/     # 板卡硬件/软件栈探测
│   ├── EXP-20261126-03_b310_pfa_baseline/ # 稠密注意力基线（图 om 路线）
│   └── EXP-20261127-04_b310_e1_baseline/  # E1 性能基线（L×密度扫描，含 RESULTS.md）
└── scripts/                  # 310B 核心脚本（传输/构建/运行 + e1/e2/e5 子目录）
```

## 1. 硬件与软件栈关键事实

| 项 | 值 |
| --- | --- |
| SoC | `Ascend310B1`（Hisilicon Hi1910B / Ascend610，设备树 `hi1910B-evb`） |
| 编译器宏 | `__CCE_AICORE__ == 300`（`dav-m300`） |
| AI Core | **1 个**，`ai_core_freq=1250 MHz`，Cube 1024 MHz，`cube_vector_mix` 模式 |
| 片上存储 | L0A 64KB / L0C 128KB / L1 1MB / UB 248KB（`TOTAL_VEC_LOCAL_SIZE = 184KB`） |
| 显存 | 11577 MB |
| 驱动 | `23.0.rc3.b050`（原 rc3 内核态与用户态不配套，已回退 b050，见 HW_PROBE §5） |
| 工具链 | **CANN 8.0.RC1**，装在 `/usr/local/Ascend80`（首个完整支持 dav-m300 的版本） |
| 板端默认栈 | 7.0.RC1（`/usr/local/Ascend`），**无**注意力算子、opp 运行时内核库缺失，不用于本算子 |

> 连接与探测原始记录：`experiments/EXP-20261126-02_b310_hw_probe/HW_PROBE.md`。

## 2. 310B（dav_m300）硬件语义清单（改 kernel 前必读）

以下每一条都在板端 CANN 8.0.RC1 头文件与实测中核实过，是 310P 代码移植到 310B 时最容易踩的坑。

1. **`PipeBarrier<PIPE_ALL>` / `PipeBarrier<PIPE_x>` 在 310B 上是空实现（直接 `return`）**，不能用来同步。
   所有跨流水依赖必须显式 `SetFlag<HardEvent::X>(id)` + `WaitFlag<HardEvent::X>(id)` 配对。
2. **`DataSyncBarrier<MemDsbT::ALL>()`（`dsb` 指令）在 310B 上触发设备异常 `507015`**，不可用。
3. **事件必须在 kernel 结束前闭合**：跨迭代「待决信用」flag 若不配对会挂死（表现为运行超时）。
   本实现所有事件均「立即 Set + 立即 Wait」。
4. **没有 `FIX_V` / `V_FIX` 事件**：`PIPE_FIX` 只能同步到 `M` / `MTE2` / `MTE3` / `S`。
   `Fixpipe(L0C→UB)` 写出的数据不能被 `PIPE_V` 直接安全读取，需经片上 L1 回弹：
   `Fixpipe L0C→UB --FIX_MTE3--> UB→L1 --MTE3_MTE1--> L1→UB --MTE1_V--> Vector`。
5. **`DataCopy(L0C→UB)` 在 m300 上直接 `ASCENDC_ASSERT(false)`**，必须改用 `Fixpipe`。
6. **`Nd2Nz` 走 MTE2 而非 MTE3**（事件用 `MTE2_MTE1`，不是 `MTE3_MTE1`）。
7. **`WholeReduceMax` / `WholeReduceSum` 的 `dstRepStride=0` 分支有缺陷**（把所有 repeat 归约到同一位置，
   导致行 max 仅出现在 64 对齐偏移且全为 inf）。改用 `dstRepStride=1` 得到连续的 `[BLK_]` 行结果。
8. **`Brcb` 仅支持 `dstRepStride=1`**，源索引是 `src[8i+j]`（标量广播），无法把 `[BLK_]` 行向量铺成行。
   行广播改用 `V_S` 同步后的标量读 + `Duplicate`。
9. **Mmad 与 MTE1 之间无数据依赖**：Mmad 读 L0B 的同时下一拍 LoadBV 可能已覆写 L0B → 偶发脏读（NaN，位置随机）。
   必须用 `M_MTE1` 事件串行「Mmad 读完 L0A/L0B」与「MTE1 覆写」。
10. **跨 tile WAR（`sNzBuf`）**：它既是上一 tile 输出 `DataCopy`（MTE3 读）的来源，又是本 tile 对角块 mask 拷贝
    （MTE2 写）的目标。`MTE3_V` 不会让 MTE2 等 MTE3，必须在 mask 拷贝前显式 `MTE3_MTE2` 同步，
    否则输出缓冲被 mask 覆盖（fp32 的 -3e38 按 fp16 读出 = 「隔列 0/NaN」）。
11. **跨迭代 WAR（`sNd`）**：Fixpipe 写 `sNd` 与上一拍 `Add(acc,acc,sNd)` 读冲突。310B 无 `FIX_V`，
    需用 `V_MTE1`（预取版）或 `V_MTE2`（串行版）把 `LoadBK→Mmad→Fixpipe` 链挂到上一拍 V 之后。
    ★ 预取版顶部没有 MTE2，`V_MTE2` 链会断，必须改用 `V_MTE1`。
12. **keep 块表行长度 `nBlk` 可能 < 16（不足 32B）**，不能用 `DataCopy`，改用标量读。
13. **事件资源**：`QUE_MAX_EVENT = 8`，按 (src,dst) 流水对独立分配，不同流水对可复用同一 id。
14. **流水映射**：Mmad 输出 L0C 走 `PIPE_M → PIPE_FIX`；Fixpipe 输出 UB 走 `PIPE_FIX → PIPE_V`；
    UB 内拷贝/向量运算在 `PIPE_V`；GM↔L1 走 `PIPE_MTE2`；L1↔L0{A/B} 走 `PIPE_MTE1`。

### Fixpipe 参数（310B NZ 布局，与 `matmul.h` 权威实现一致）

| 路径 | cburstNum | burstLen | srcStride | dstStride | 备注 |
| --- | --- | --- | --- | --- | --- |
| L0C→L1 / L0C→GM（NZ） | `N/16` | `M*16*sizeof(SrcT)/32` | 0 | 0 | 需再 `Nd2Nz` 校正 |
| L0C→UB（NZ2ND 直出 ND，fp32） | `N/16` | `M*16*sizeof(float)/32` | 0 | `N` | `nz2ndParams={true,1,0,0,N}`；310B 上唯一稳定的 fp32 L0C→UB 路径 |

## 3. 算子语义与实现要点

- 形状：`BLK_ = 128`（KV 块 / query 块），`HD = 128`（head dim）；当前仅支持 head_dim=128。
- 执行：每个 AI Core 领取若干 `(h, i)` tile-row，按 `keep[h,i,:]` 逐块索引 K/V，跳过未选块，
  在线 softmax，对角块施加块内因果掩码。
- 数值路径与 310P 版一致（fp16 输入、fp32 累加、online softmax），差异只在执行结构。
- 事件 id 按「源流水」分组分配（`EV_MTE2/MTE1/M/FIX/MTE3/V/VS/SV`），避免同一流水内部抢占。

## 4. 复现流程（板端）

前提：板端 `/root/sfa/` 下已有工程 `proj_ai_core-ascend310b1`、用例生成器 `src/p2_sfa_case.py`、测试可执行 `sfa_test`。
所有脚本通过 `b310_ssh.py` 上传并执行（本地 `.sh` 会先传到 `/tmp/_b310_*.sh` 再 `bash`）。

```bash
cd <repo>/ascendc310b/scripts

# 1) 上传算子源码（op_host/ + op_kernel/）到板端工程
python push_ascendc310b.py

# 2) 编译 kernel 二进制（强制刷新源副本后触发 opc 编译）
python b310_ssh.py build80_bin.sh

# 3) 安装算子包到 vendors
python b310_ssh.py install80.sh

# 4) 跑标准用例（生成输入 → 执行 → 对拍）
python b310_ssh.py run_cases.sh 0 1 2 3 4 5 6 7 31

# 5) 稳定性压测（单用例重复 N 次，只看 maxrel/nan/pass）
python b310_ssh.py rep_multi.sh
```

关键脚本：

| 脚本 | 用途 |
| --- | --- |
| `b310_ssh.py` | 板端 SSH 执行工具（读 `~/.b310_board.json`，可被 `B310_HOST/PORT/USER/PASSWORD` 覆盖） |
| `b310_put.py` / `b310_up.py` | 目录/文件上传 |
| `push_ascendc310b.py` | 上传算子源码到 `/root/sfa/proj_ai_core-ascend310b1` |
| `build80_bin.sh` | 强制刷新 kernel 源副本 + `cmake --build --target binary` |
| `install80.sh` | `cmake --install` 到 `/root/sfa/install_sfa` |
| `run_cases.sh` | 批量生成+执行+对拍标准用例 |
| `rep_case.sh` / `rep_multi.sh` | 单/多用例重复压测 |
| `ana_nan.sh` / `ana_f32.sh` / `ana_bits.sh` | NaN/位模式定位（排查脏读） |
| `dbg_cfg.sh` / `dbg_one.sh` | 强制指定 cfg 跑单用例（定位中间量） |

## 5. 当前验证状态

| 项 | 结果 |
| --- | --- |
| 标准用例 case 0/1/2/3/4/5/6/7/31 | 9/9 通过，maxrel < 5.3e-4，无 nan/inf |
| 边界阶梯用例 | 7/7 通过 |
| case31 压测 | 40/40 稳定 |
| case6 压测 | 25/25 稳定 |
| E1 性能基线（L×s 扫描） | 48/48 点完成；L≥8K 稀疏效率 90–102%，16384/dens0.1 = 8.6×，有效算力 ≈400–430 GFLOP/s |
| E2 流水重叠 | 固定用例 29.98 → 22.72 ms（1.32×），dens0.1 全 L 1.33–1.35×，全用例逐位正确 |
| E5 真实模型资产 | Qwen2.5-1.5B-Instruct 已在板端（`/root/.cache/modelscope/...`，3.09 GB，28 层，`head_dim=128` 匹配 kernel）；板端系统 Python 无 `torch_npu/transformers/mindie`（`/root` 下仅留有解包尝试，算子下发 `100012` 不匹配）→ 走离线导出路线，计划 §4 |
| 已知限制 | 仅支持 `HD=128`、`BLK=128`；Vector 占 84.8%，S 站点回弹仍未重叠（需跨块软件流水） |

## 6. 待办（详见 `PLAN_实验计划.md`）

- [x] E1 性能基线：自研 SFA vs 稠密基线（310B，D=128，多长度/密度）→ `experiments/EXP-20261127-04_b310_e1_baseline/`
- [x] E2 流水重叠优化：K/V 双缓冲预取 + PV 回弹间隙填充（1.32×，全用例回归）→ `experiments/EXP-20261127-06_b310_e2b_prefetch/`
- [x] E5 真实模型验证：Qwen2.5-1.5B 真实权重导出 + 真实块稀疏可压缩性曲线 + 板端真实用例（计划 §4）→ `experiments/EXP-20261127-05_b310_e5_qwen25/`
- [x] E3 跨平台一致性：310P/310B 同逻辑 maxrel/速度对照（含 E5 真实用例，24/24 + 6/6）→ 同上 `E3_CROSS_PLATFORM.md`
- [x] E4 论文证据归档：整理为论文「跨平台」小节表格（表 3 已填）→ `experiments/EXP-20261128-08_b310_e4_archive/`
- [ ] E2b（可选，暂缓）：跨块 S/PV 软件流水（L0C/L0B 双缓冲），或降低 Vector 工作量（fold scale 进 Q）
- [ ] E1b（可选）：厂商稠密 om（D=128）绝对对照（非趋势结论必需）
- [x] E3 附图：`e3_trend.csv` → speedup–L 双平台折线图（`e3_speedup_vs_L.png/.svg`，`make_e3_figure.py`），作论文 E4 附图

> 状态：**主线 E0–E5/E3/E4 已全部收口**；剩余均为可选增项，不阻塞论文归档。
