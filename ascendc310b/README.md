# 310B 稀疏注意力移植（Ascend C / dav_m300）

本目录包含 310B 平台的算子源码、板端脚本、独立成本模型重拟合与实验辅助脚本，与 310P 主线（`../ascendc/`、`../scripts/`）隔离。310B 只有 1 个 AI Core，且没有厂商稀疏注意力算子，在论文中用于内核可移植性与成本模型独立重拟合（第 5.6 节）；性能对等结论在 310P 给出。

## 目录结构

```text
ascendc310b/
├── README.md                        # 本文件：硬件语义、算子语义、复现流程
├── op_host/                         # 算子 host 侧（tiling + 注册）
│   ├── sparse_flash_attention.cpp
│   └── sparse_flash_attention_tiling.h
├── op_kernel/
│   └── sparse_flash_attention.cpp   # 310B kernel（块稀疏 + 双缓冲预取版）
├── test/
│   ├── sparse_flash_attention_main.cpp  # aclnn 调用与落盘
│   └── bench_sfa.cpp                # 计时程序（编译为 sfa_bench）
└── scripts/
    ├── b310_ssh.py                  # SSH 执行（读 ~/.b310_board.json 或 B310_* 环境变量）
    ├── b310_put.py / b310_pull.py / b310_up.py / b310_scp.py  # 上传/下载
    ├── push_ascendc310b.py          # 上传算子源码到板端工程
    ├── build80_*.sh, cfg_build80.sh, install80.sh  # CANN 8.0.RC1 构建与安装
    ├── test310b_sfa.sh, run_cases.sh, rep_case.sh, rep_multi.sh  # 编译/用例/压测
    ├── dbg_cfg.sh, dbg_one.sh, ana_nan.py, ana_out.py, map_out.py  # 诊断
    ├── e1/                          # E1：L x 密度扫描（8.59x 锚点、refit 输入）
    │   ├── e1_gen.py, bench_sfa.cpp, e1_run.sh, e1_build_bench.sh
    │   ├── e1_analyze.py            # 加速比 / 有效算力表
    │   └── e1_bigtest.sh, e1_walltest.sh
    ├── e2/                          # E2：K/V 双缓冲预取流水计时与 profiling
    ├── e5/                          # E5：真实 Qwen2.5-1.5B Q/K/V 与块稀疏可压缩性
    │   ├── e5a_run.sh               # 板端离线导出 Q/K/V（numpy + tokenizers）
    │   ├── e5b_compress.py          # 真实 Q/K/V 的块稀疏压缩曲线（本地）
    │   ├── e5c_gen.py               # 生成板端用例与本地 fp32 参考（本地）
    │   ├── e5c_run.sh, e5c_all.sh, e5c_check.py, e5c_collect.py
    │   ├── e5c_scale.sh, e5c_bench_*.sh, e5c_l0_*.sh
    │   └── diag_dense_vs_out.py
    ├── pfa/gen_attn_onnx.py         # 310B 稠密注意力基线 ONNX 图
    └── refit/refit_b310.py          # 310B 成本模型独立重拟合（本地）
```

论文结果对应：`e1/e1_run.sh` 产生 310B 的 L x 密度扫描，第 5.6 节引用其 16K 名义密度 0.1 的 8.59x 加速比与 400–430 GFLOP/s，并作为 `refit_b310.py` 的输入；`e5/` 产生真实 Qwen2.5-1.5B Q/K/V 上的 6 组数值对照（最大相对误差 4.2e-4）；`refit_b310.py` 产生 2K/4K 拟合预测 8K/16K 留出锚点的 3.0% MAPE（最差 5.8%）及 19.0–20.3 µs/块的稳定斜率。

## 1. 硬件与软件栈

| 项 | 值 |
| --- | --- |
| SoC | `Ascend310B1`（Hisilicon Hi1910B / Ascend610，设备树 `hi1910B-evb`） |
| 编译器宏 | `__CCE_AICORE__ == 300`（`dav-m300`） |
| AI Core | 1 个，`ai_core_freq=1250 MHz`，Cube 1024 MHz，`cube_vector_mix` 模式 |
| 片上存储 | L0A 64KB / L0C 128KB / L1 1MB / UB 248KB（`TOTAL_VEC_LOCAL_SIZE = 184KB`） |
| 显存 | 11577 MB |
| 驱动 | `23.0.rc3.b050` |
| 工具链 | CANN 8.0.RC1，装在 `/usr/local/Ascend80`（完整支持 dav-m300） |
| 板端默认栈 | 7.0.RC1（`/usr/local/Ascend`），无注意力算子且 opp 运行时内核库缺失，不用于本算子 |
| 板端 Python | 3.9.9，numpy 1.22.4；无 `torch_npu`、`transformers`、MindIE、Docker |
| 模型资产 | Qwen2.5-1.5B-Instruct，`head_dim=128`，位于 `/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-1___5B-Instruct` |

板端工程路径为 `/root/sfa/proj_ai_core-ascend310b1`，安装前缀为 `/root/sfa/install_sfa`，辅助源码目录为 `/root/sfa/src`。工程需由 CANN `msopgen` 预先创建。

## 2. 310B（dav_m300）硬件语义清单（改 kernel 前必读）

以下每条均在板端 CANN 8.0.RC1 头文件与实测中核实过，是 310P 代码移植到 310B 时最容易踩的坑。

1. `PipeBarrier<PIPE_ALL>` / `PipeBarrier<PIPE_x>` 在 310B 上是空实现（直接 `return`），不能用来同步。所有跨流水依赖必须显式 `SetFlag<HardEvent::X>(id)` + `WaitFlag<HardEvent::X>(id)` 配对。
2. `DataSyncBarrier<MemDsbT::ALL>()`（`dsb` 指令）在 310B 上触发设备异常 `507015`，不可用。
3. 事件必须在 kernel 结束前闭合。跨迭代待决 flag 若不配对会挂死（表现为运行超时）。本实现所有事件均立即 Set + 立即 Wait。
4. 没有 `FIX_V` / `V_FIX` 事件。`PIPE_FIX` 只能同步到 `M` / `MTE2` / `MTE3` / `S`。`Fixpipe(L0C→UB)` 写出的数据不能被 `PIPE_V` 直接安全读取，需经片上 L1 回弹：`Fixpipe L0C→UB --FIX_MTE3--> UB→L1 --MTE3_MTE1--> L1→UB --MTE1_V--> Vector`。
5. `DataCopy(L0C→UB)` 在 m300 上直接 `ASCENDC_ASSERT(false)`，必须改用 `Fixpipe`。
6. `Nd2Nz` 走 MTE2 而非 MTE3（事件用 `MTE2_MTE1`，不是 `MTE3_MTE1`）。
7. `WholeReduceMax` / `WholeReduceSum` 的 `dstRepStride=0` 分支有缺陷（把所有 repeat 归约到同一位置，导致行 max 仅出现在 64 对齐偏移且全为 inf）。改用 `dstRepStride=1` 得到连续的 `[BLK_]` 行结果。
8. `Brcb` 仅支持 `dstRepStride=1`，源索引是 `src[8i+j]`（标量广播），无法把 `[BLK_]` 行向量铺成行。行广播改用 `V_S` 同步后的标量读 + `Duplicate`。
9. Mmad 与 MTE1 之间无数据依赖。Mmad 读 L0B 的同时下一拍 LoadBV 可能已覆写 L0B，导致偶发脏读（NaN，位置随机）。必须用 `M_MTE1` 事件串行「Mmad 读完 L0A/L0B」与「MTE1 覆写」。
10. 跨 tile WAR（`sNzBuf`）：它既是上一 tile 输出 `DataCopy`（MTE3 读）的来源，又是本 tile 对角块 mask 拷贝（MTE2 写）的目标。`MTE3_V` 不会让 MTE2 等 MTE3，必须在 mask 拷贝前显式 `MTE3_MTE2` 同步，否则输出缓冲被 mask 覆盖（fp32 的 -3e38 按 fp16 读出为隔列 0/NaN）。
11. 跨迭代 WAR（`sNd`）：Fixpipe 写 `sNd` 与上一拍 `Add(acc,acc,sNd)` 读冲突。310B 无 `FIX_V`，需用 `V_MTE1`（预取版）或 `V_MTE2`（串行版）把 `LoadBK→Mmad→Fixpipe` 链挂到上一拍 V 之后。预取版顶部没有 MTE2，`V_MTE2` 链会断，必须改用 `V_MTE1`。
12. keep 块表行长度 `nBlk` 可能 < 16（不足 32B），不能用 `DataCopy`，改用标量读。
13. 事件资源：`QUE_MAX_EVENT = 8`，按 (src,dst) 流水对独立分配，不同流水对可复用同一 id。
14. 流水映射：Mmad 输出 L0C 走 `PIPE_M → PIPE_FIX`；Fixpipe 输出 UB 走 `PIPE_FIX → PIPE_V`；UB 内拷贝/向量运算在 `PIPE_V`；GM↔L1 走 `PIPE_MTE2`；L1↔L0{A/B} 走 `PIPE_MTE1`。

### Fixpipe 参数（310B NZ 布局）

| 路径 | cburstNum | burstLen | srcStride | dstStride | 备注 |
| --- | --- | --- | --- | --- | --- |
| L0C→L1 / L0C→GM（NZ） | `N/16` | `M*16*sizeof(SrcT)/32` | 0 | 0 | 需再 `Nd2Nz` 校正 |
| L0C→UB（NZ2ND 直出 ND，fp32） | `N/16` | `M*16*sizeof(float)/32` | 0 | `N` | `nz2ndParams={true,1,0,0,N}`；310B 上唯一稳定的 fp32 L0C→UB 路径 |

## 3. 算子语义

- 形状：`BLK_ = 128`（KV 块 / query 块），`HD = 128`；当前仅支持 head_dim=128。
- 执行：每个 AI Core 领取若干 `(h, i)` tile-row，按 `keep[h,i,:]` 逐块索引 K/V，跳过未选块，在线 softmax，对角块施加块内因果掩码。
- 数值路径与 310P 版一致（fp16 输入、fp32 累加、online softmax），差异只在执行结构。
- 事件 id 按源流水分组分配（`EV_MTE2/MTE1/M/FIX/MTE3/V/VS/SV`），避免同一流水内部抢占。

## 4. 复现流程

所有板端命令通过 `b310_ssh.py` 执行。连接配置只从 `~/.b310_board.json` 或 `B310_HOST` / `B310_PORT` / `B310_USER` / `B310_PASSWORD` 环境变量读取，本仓库不包含任何板卡地址或密码。本地 `.sh` 传给 `b310_ssh.py` 时会先上传到 `/tmp/_b310_*.sh` 再执行。

```bash
cd <repo>/ascendc310b/scripts
```

### 4.1 板端一次性准备

板端需要已有 `/root/sfa/proj_ai_core-ascend310b1` 工程。若 `/root/sfa/src` 为空，上传用例生成器与测试入口，并编译 `sfa_test`：

```bash
python b310_ssh.py "mkdir -p /root/sfa/src /root/sfa/e1 /root/sfa/e5 /root/sfa/install_sfa"
python b310_up.py ../../scripts/operators/p2_sfa_case.py /root/sfa/src/p2_sfa_case.py \
  ../test/sparse_flash_attention_main.cpp /root/sfa/src/sparse_flash_attention_main.cpp
```

### 4.2 构建、安装与标准用例

```bash
# 1) 上传算子源码（op_host/ + op_kernel/）
python push_ascendc310b.py

# 2) 编译 kernel 二进制（刷新源副本后 opc 编译）
python b310_ssh.py build80_bin.sh

# 3) 安装算子包到 /root/sfa/install_sfa
python b310_ssh.py install80.sh

# 4) 编译测试入口 sfa_test
python b310_ssh.py test310b_sfa.sh

# 5) 标准用例（生成输入 -> 执行 -> 对拍）
python b310_ssh.py run_cases.sh 0 1 2 3 4 5 6 7 31

# 6) 稳定性压测（多用例重复，只看 maxrel/nan/pass）
python b310_ssh.py rep_multi.sh
```

关键脚本：

| 脚本 | 用途 |
| --- | --- |
| `b310_ssh.py` | 板端 SSH 执行；`B310_CMD_TIMEOUT` 可覆盖单命令超时（默认 300 秒） |
| `b310_put.py` / `b310_up.py` / `b310_pull.py` / `b310_scp.py` | 目录/文件上传与下载 |
| `push_ascendc310b.py` | 上传算子源码到 `/root/sfa/proj_ai_core-ascend310b1` |
| `build80_bin.sh` | 强制刷新 kernel 源副本 + `cmake --build --target binary` |
| `install80.sh` | `cmake --install` 到 `/root/sfa/install_sfa` |
| `test310b_sfa.sh` | 编译 `/root/sfa/sfa_test` 并跑默认用例 |
| `run_cases.sh` / `rep_case.sh` / `rep_multi.sh` | 生成、执行、对拍与重复压测 |
| `dbg_cfg.sh` / `dbg_one.sh` / `ana_nan.py` / `ana_out.py` / `map_out.py` | 调试与误差定位 |

### 4.3 E1：内核级 L x 密度扫描与 310B 重拟合

E1 由 `e1_gen.py` 生成参数化密度用例，`e1_run.sh` 扫描 `Hq/Hkv` 为 8/8 与 8/1、`L` 为 2048/4096/8192/16384、稀疏密度 1.0/0.5/0.3/0.2/0.1 及稠密基线 `cfg=1`，写 `/root/sfa/e1/e1_results.csv`（列 `L,Hq,Hkv,cfg,dens_target,dens_real,avg_ms`）。

```bash
# 上传 E1 生成器与 bench 源码
python b310_up.py e1/e1_gen.py /root/sfa/e1/e1_gen.py \
  e1/bench_sfa.cpp /root/sfa/e1/bench_sfa.cpp

# 编译 /root/sfa/sfa_bench
python b310_ssh.py e1/e1_build_bench.sh

# 跑完整扫描（约 48 个点；点数多时加大命令超时）
B310_CMD_TIMEOUT=3600 python b310_ssh.py e1/e1_run.sh

# 拉回结果
python b310_pull.py /root/sfa/e1 ./e1_out
```

离线分析：

```bash
# 加速比与有效算力（FLOPs 口径：每个保留的 128x128 块 4*BLK^2*D）
python e1/e1_analyze.py ./e1_out/e1_results.csv

# 成本模型独立重拟合：只用 L in {2048,4096} 拟合，预测留出的 L in {8192,16384}
python refit/refit_b310.py --csv ./e1_out/e1_results.csv --json --out b310_refit.json
```

`refit_b310.py` 采用与 310P 主模型相同的形式 `T = c_mask + a*n_tile + b*n_blk`，其中 `n_tile = Hq*ceil(L/128)`、`n_blk = Hq*ceil(L/128)*(ceil(L/128)+1)/2*dens_real`。输出包含训练常数、8K/16K 留出误差、逐长度留一误差与逐长度两项拟合。`e1/e1_build_bench.sh` 末尾会顺带跑 `e1_bigtest.sh` 生成的四组大用例；若尚未生成这些目录，只打印 `MISSING`，不影响编译结果。

### 4.4 E2：双缓冲预取流水

`e2/` 脚本用于固定用例 `L=4096, Hq=Hkv=8, dens=0.3` 的计时（`e2_bench.sh`）、多长度计时（`e2_bench_multi.sh`）、表头检查（`e2_hdr.sh`）及 `msprof` profiling（`e2_prof.sh` / `e2_profcat.sh`）。这些脚本假定板端已有 `/root/sfa/e2` 与 `/root/sfa/sfa_bench`，并按需把 `e1_gen.py` 复制到 `/root/sfa/e1`。

### 4.5 E5：真实 Qwen2.5-1.5B Q/K/V

E5-a 在板端离线导出 Qwen2.5-1.5B 的真实 Q/K/V（层 0/13/27，L 为 2048/4096），不跑完整模型前向，也不依赖 `torch_npu`。脚本通过 `PYTHONPATH=/root/e5_lib` 使用 `numpy` 与 `tokenizers`，需先把这两个包放到 `/root/e5_lib`（或修改脚本中的 `LIB`）。

```bash
# 板端后台导出，产物 /root/e5a_out，日志 /root/e5a_run.log
B310_CMD_TIMEOUT=3600 python b310_ssh.py e5/e5a_run.sh
python b310_ssh.py "tail -5 /root/e5a_run.log; ls /root/e5a_out | head"
python b310_pull.py /root/e5a_out ./e5a_out

# 本地计算块稀疏可压缩性曲线
python e5/e5b_compress.py ./e5a_out ./e5a_out/e5b_curve.csv

# 本地生成真实用例与随机对照用例（参考输出只留在本地 ref 目录）
python e5/e5c_gen.py --e5a ./e5a_out --layer 13 --L 4096 --rho 0.20 --mode real \
  --case-dir ./e5c_case_l13_L4096_real --ref-dir ./e5c_ref_l13_L4096_real
python e5/e5c_gen.py --e5a ./e5a_out --layer 13 --L 4096 --rho 0.20 --mode rand \
  --match-count-from ./e5c_case_l13_L4096_real/keep_table.npy \
  --case-dir ./e5c_case_l13_L4096_rand --ref-dir ./e5c_ref_l13_L4096_rand
```

上传真实用例并在板端执行、回传 `out.bin` 与本地参考对拍：

```bash
python b310_put.py ./e5c_case_l13_L4096_real /root/e5c/case_l13_L4096_real \
  "ls /root/e5c/case_l13_L4096_real"
python b310_up.py e5/e5c_run.sh /root/e5c/e5c_run.sh
B310_CMD_TIMEOUT=1200 python b310_ssh.py \
  "cd /root/e5c/case_l13_L4096_real && bash /root/e5c/e5c_run.sh" | tee e5c_l13_L4096_real.log
python b310_scp.py get /root/e5c/case_l13_L4096_real/out.bin ./e5c_out.l13.L4096.real.bin
python e5/e5c_check.py --case-dir ./e5c_case_l13_L4096_real \
  --ref ./e5c_ref_l13_L4096_real/ref.bin --out ./e5c_out.l13.L4096.real.bin

# 本地对拍结果与板端计时日志（sfa_test 输出含 avg_ms）汇总为 e3_table.py 所需 CSV
python e5/e5c_collect.py --out e5c_results.csv \
  --spec "13,4096,real,./e5c_case_l13_L4096_real,./e5c_ref_l13_L4096_real/ref.bin,./e5c_out.l13.L4096.real.bin,./e5c_l13_L4096_real.log"
```

板端 `e5c_scale.sh` 生成 `L=4096/8192/16384, Hq=12/Hkv=2` 的随机尺度用例，`e5c_bench_dense.sh`、`e5c_bench2.sh`、`e5c_bench_scale.sh`、`e5c_l0_pair.sh`、`e5c_l0_rand_run.sh` 提供额外计时与稠密/sparse 对照诊断。

### 4.6 稠密基线 ONNX

`pfa/gen_attn_onnx.py` 在本地 Python 3（需 `onnx`）生成 `O = Softmax(scale * (Q @ K^T)) @ V` 的全 fp16 ONNX 图，默认 `BH=8, S=256, D=64`：

```bash
python pfa/gen_attn_onnx.py 8 256 64 ./attn_dense.onnx
```
