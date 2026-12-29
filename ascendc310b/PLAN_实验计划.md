# 310B 实验总体思路与阶段计划

> 版本：2026-11-27（v1）。配套状态见 `README.md`。
> 发布说明：文中 `results/`、`experiments/` 为内部运行归档路径，原始结果不随仓库发布；核心脚本见 `ascendc310b/scripts/` 与 `ascendc310b/README.md`。
> 目标：把 310B 从「kernel 能跑对」推进到「可写进论文的跨平台证据」。

## 0. 定位与判据原则

310B 在论文中**不承担性能对等结论**：该板只有 1 个 AI Core（1250 MHz），且产品定义上没有厂商 PFA/IFA。
因此 310B 只证明三件事，且都用「相对量」而非绝对吞吐：

- **可移植性**：同一套算法 / 数值路径（块稀疏选块 + online softmax + 块内因果掩码）能在 310B 落地且数值正确。
- **趋势一致性**：稀疏化带来的收益随「长度 L↑、密度 s↓」的变化趋势，与 310P 一致。
- **真实分布有效性**（E5）：在 Qwen2.5-1.5B 的真实权重与真实块重要性分布上，「保留比例—误差」关系成立，
  排除「随机 keep 恰好有利」的质疑。

判据优先级：**数值正确（maxrel）> 趋势一致（单调/可比）> 绝对加速比**。单核串行实现慢于厂商算子库是预期内的，不作为失败判据。

## 1. 实验主线（E1 → E2 → E5 → E3 → E4）

```
E0 单tile正确性+稳定性（已完成）
      │
      ▼
E1 性能基线：自研SFA vs 稠密基线（310B, D=128, 多 L × 多 s）（✅）
      │  产出：串行实现的诚实基线 + 差距量化
      ▼
E2 流水重叠优化：把串行额外开销压下去（✅ 收口，1.32×）
      │  产出：优化前/后加速比，16 用例回归仍全过
      ▼
E5 真实模型验证：Qwen2.5-1.5B 真实权重 + 真实块稀疏模式
      │  产出：真实稀疏可压缩性曲线 + 板端真实用例（数值/性能）
      ▼
E3 跨平台一致性：310P vs 310B 同逻辑 maxrel / 相对加速比对照（含 E5 真实用例）
      │
      ▼
E4 论文归档：整理成「跨平台」小节表格 + 一段结论
```

### E0（已完成，归档）

9 个标准用例 + 7 个边界阶梯用例全部通过，maxrel < 5.3e-4，无 nan/inf；case31 40/40、case6 25/25 稳定。
证据：`README.md §5`、`scripts/run_cases.sh`、`scripts/rep_multi.sh`。

## 2. E1 性能基线（✅ 已完成，2026-11-27）

> 结果归档：`experiments/EXP-20261127-04_b310_e1_baseline/`（`RESULTS.md` + `e1_results.csv` + `analyze.py`）。
> 执行口径调整为**同 kernel 控制变量**：稠密基线用 `cfg=1`（忽略 keep、跑满下三角），稀疏用 `cfg=0`，
> 排除厂商算子与工具链两个混淆变量。**核心结论**：L≥8192 时稀疏效率 90–102%（16384/dens0.1 达 8.6×），
> 选块开销 <1%，全网格有效算力恒定 ≈400–430 GFLOP/s（计算受限，约为张量峰值 4%）。E1b（厂商稠密 om 绝对对照）列为可选。

**目的**：在**同一块板、同一形状**下建立「自研 SFA（串行）」与「稠密注意力」的可比基线，量化差距随 L、s 的变化。

**形状约定**（与 kernel 的 `HD=128 / BLK=128` 对齐）：

| 参数 | 取值 |
| --- | --- |
| head dim D | 128（kernel 仅支持此值；dense 基线需按 D=128 重新生成 om） |
| BH（batch×heads） | 8 与 12 两档（BH=12 对应 Qwen2.5 类模型 GQA 展开） |
| 序列长度 L | 2048 / 4096 / 8192 / 16384 |
| 稀疏密度 s | 0.1 / 0.2 / 0.3 / 0.5（keep 块占比，含对角块与 sink） |

**两条被测路径**：

1. **稠密基线**：图 om 路线（`Transpose → MatMul → Mul → Softmax → MatMul`，全 fp16），
   复用 `experiments/EXP-20261126-03_b310_pfa_baseline/gen_attn_onnx.py`，按 D=128、各 L 重新生成并 ATC 编译
   （**必须 `--soc_version=AS31XM1X`**，否则加载报 545002）。已有 S=256…8192（D=64）数据，需补 D=128。
2. **自研 SFA**：`op_kernel/sparse_flash_attention.cpp` 当前全串行版，走 `sfa_test` 单算子路径计时。

**指标**：

| 指标 | 定义 |
| --- | --- |
| t_dense(L) | 稠密 attention 单次 execute 时间（ms） |
| t_sfa(L,s) | 稀疏 attention 单次 execute 时间（ms） |
| speedup(L,s) | `t_dense / t_sfa` |
| eff_gflops | 有效算力（GFLOP/s），用于判断是否进入带宽瓶颈 |
| maxrel | SFA 输出 vs 稠密/CPU 参考的相对误差 |

**门槛 / 预期**：
- 正确性：每个 (L,s) 的 maxrel < 5e-3，无 nan/inf。
- 趋势：`t_sfa` 随 s 单调下降；`t_sfa` 随 L 增长慢于 `t_dense`。
- 诚实预期：串行 SFA 在 s 较高或 L 较短时**可能慢于** dense om（厂商算子库单核效率高），这是 E2 的输入，不是失败。
- 记录 16K 稠密是否 OOM（`BH·L²·D` 中间张量过大）——本身即稀疏价值窗口的证据。

**产出**：`results/b310/E1_baseline_{BH}.json` + 一张 L×s 的时间/加速比表。

## 3. E2 流水重叠优化（✅ 已完成 2/4，2026-11-27）

> 结果归档：`experiments/EXP-20261127-06_b310_e2b_prefetch/`。
> 已完成：① K/V 双缓冲预取（−4.2%）、③ PV Fixpipe 回弹间隙填充（再 −11%，合计相对 v7 串行 1.32×，
> dens0.1 全 L 1.33–1.35×）。全用例回归逐位正确。剖析显示 Vector 已占 84.8%，成为唯一瓶颈；
> 剩余空等主要是 S 站点回弹（softmax 必须等 `sNd`，站内无可填充的独立 Vector 活）。
> 未做：② S/PV 跨块错峰、④ 事件复用——需 L0C/L0B 双缓冲的跨块软件流水，列为可选 E2b。

**目的**：当前 kernel 为「正确性优先」的全串行（所有依赖立即 `SetFlag+WaitFlag`），把额外开销压下去。

**优化点（按收益排序）**：
1. **K/V 双缓冲预取**：MTE2 加载下一块 K/V 与当前块 Cube/Vector 计算重叠。
2. **S 与 P@V 流水重叠**：下一块的 `Q@K^T`（Cube）与当前块的 `P@V`（Cube/Vector）错峰。
3. **Fixpipe 与 Vector 重叠**：利用 L1 回弹的间隙让下一块计算先跑。
4. **事件复用**：把立即 Wait 改为依赖驱动的 flag 复用，减少空等。

**约束（来自 `README.md §2`）**：310B 无 `FIX_V`、`PipeBarrier` 空实现、事件必须闭合、`QUE_MAX_EVENT=8`。
每一步改完都必须跑全 16 用例回归。

**门槛**：优化后 16/16 通过且 maxrel 不退化；给出「串行 vs 流水」的 t_sfa 对比与加速。

**产出**：`results/b310/E2_pipeline.json` + 每步优化记录。

## 4. E5 真实模型验证（Qwen2.5-1.5B-Instruct）

**目的**：把证据从「合成张量 + 随机 keep」升级到「真实权重 + 真实稀疏模式」。
E1/E2 的输入是随机张量、keep 表按密度随机生成，审稿人会质疑「真实模型的块重要性分布是长尾的，
随机 keep 不代表真实可压缩性」。E5 用真实模型回答这个问题。

**板端资产（已核实，2026-11-27）**：

| 项 | 值 |
| --- | --- |
| 模型路径 | `/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-1___5B-Instruct`（`Qwen2.5-1.5B-Instruct` 为软链） |
| 权重 | `model.safetensors` 3.09 GB，bf16，28 层，完整 |
| 结构 | `hidden=1536`、`heads=12`、`kv_heads=2`（GQA `group=6`）、`head_dim=128`、`vocab=151936`、`max_pos=32768` |
| 关键匹配 | **`head_dim=128` 正好等于 kernel 的 `HD=128`**，无需改 kernel 形状 |
| 推理栈 | ❌ 系统 Python 无 `torch_npu` / `transformers` / `mindie` / `vllm`（`/root` 下仅留有解包尝试，算子下发 `100012` 不匹配）；仅 CPU 版 `torch 1.13.0` + `modelscope 1.37.1` |
| 板端内存 | 11577 MB（bf16 权重 3.1 GB 可常驻） |

**路线判定**：端到端生成**不作为主线**——缺推理栈，且 310B 单核 decode 预计 <1 token/s，
跑出来也不构成任何性能结论。改为「离线真实张量 → 板端自研算子」三段式，证据强度不降、成本低得多。

### E5-a 真实张量导出（本地 numpy，不依赖板端栈）

- 读 safetensors 中 `embed_tokens`、第 `l` 层 `input_layernorm`、`q/k/v_proj` 权重；
- tokenizer 编码一段真实文本 → embedding → RMSNorm → QKV 投影 → reshape 成
  `Q[hq=12, L, 128]`、`K/V[hkv=2, L, 128]`（fp16 落盘 + `meta.json`）；
- 选层 `l ∈ {0, 13, 27}`（浅/中/深），观察稀疏模式随深度变化；
- L 取 2048 / 4096（1.5B 的真实使用长度区间，也避开用例生成器上限）。

**判据**：导出张量在 310P 上跑同一 kernel，与 CPU fp32 参考 `maxrel < 5e-3`。

### E5-b 真实块稀疏可压缩性曲线（论文核心图）

- 用真实 `Q/K` 计算块级 score（块 128），按 top-k 生成 keep 表；
- 画 **keep_ratio vs maxrel** 曲线，给出「保留 x% 块即可达 maxrel < 1e-3 / 5e-3」；
- 分解 attention 质量来源：sink 块（前 1–2 块）、对角局部块、全局高权重块各占多少比例；
- 与随机 keep 同密度对照，量化合成数据的乐观/悲观偏差。

**判据**：真实 keep 在 `maxrel < 1e-3` 时 `keep_ratio ≤ 0.3` 即为强证据；
若不成立则如实报告（改用 5e-3 门槛），不粉饰。

### E5-c 板端自研 kernel 跑真实用例

- 用 E5-b 的真实 keep + E5-a 的真实 Q/K/V 作为新用例，跑正确性回归 + 计时；
- 与同密度随机 keep 用例对比（验证 E1/E2 结论在真实分布下是否保持）；
- 310P 同用例跑一遍，直接进 E3 对照表。

**判据**：真实用例 `maxrel < 5e-3` 且无 nan/inf；真实 keep 的有效算力不低于随机 keep 的 90%。

### E5-d（可选，不计划）

端到端最小生成演示需装 `torch_npu 2.x + transformers`（CANN 8.0.RC1 组合未经 310B 验证），
且单核 decode 无性能意义。仅当审稿明确要求「完整模型前向」时才做，只作「能跑通」演示。

**产出**：`experiments/EXP-2026xxxx_b310_e5_qwen25/`（导出脚本 + keep 表 + 曲线 + 板端结果）。

## 5. E3 跨平台一致性

**目的**：证明「同一算法逻辑」在两代硬件上数值与趋势一致。

| 对照项 | 310P | 310B | 判据 |
| --- | --- | --- | --- |
| maxrel（同 keep/输入） | 已有 | 已有 | 同量级（< 5e-3） |
| speedup(L,s) 趋势 | 2.54×（端到端） | E1/E2 结果 | 同 L、同 s 下比值趋势一致 |
| 有效算力量级 | — | E1 结果 | 记录差异并解释（核数/频率/带宽） |
| 真实模型用例（Qwen2.5-1.5B） | E5-c 补 | E5-c | 同 keep 表下 maxrel 同量级、真实/随机 keep 收益比同向 |

**产出**：跨平台对照表（进入论文 §跨平台）。

## 6. E4 论文归档

把 E1–E5 数据整理为论文「跨平台适用性」小节：
- 一张表：L×s 的 `t_sfa / t_dense / speedup / maxrel`，310B 单列；
- 一张图：E5-b 的真实模型 `keep_ratio vs maxrel` 曲线（真实 vs 随机 keep）；
- 一段结论：同一 kernel 逻辑在无厂商算子的 310B 上落地，趋势与 310P 一致，佐证方法跨硬件可移植。

## 7. 风险与前置

| 风险 | 应对 |
| --- | --- |
| 板端环境漂移（驱动/工具链/进程占用） | 执行前先跑 `b310_ssh.py "npu-smi info"` + 一次 16 用例回归确认基线 |
| D=128 稠密 om 未生成 | 先本地 `gen_attn_onnx.py` 生成，再板端 ATC（`AS31XM1X`），加载对拍通过后再计时 |
| 16K 稠密 OOM | 记录为稀疏价值证据，E1 该点只用 SFA |
| 串行 SFA 慢于 dense | 预期内，作为 E2 优化输入，不作失败判据 |
| 单核无法做多核 scaling | 本板仅 1 AI Core，不设多核实验（与早期待办冲突处以本计划为准） |
| E5：板端无 `torch_npu/transformers/mindie` | 已确认；E5 走离线导出，不在板端跑模型前向 |
| E5：GQA `group=6`（hq=12/hkv=2） | 已查 tiling：仅要求 `hq % hkv == 0`，kernel 用 `h/group_` 映射 KV head，group=6 可用；仍跑一次 `hq=12/hkv=2/L=2048` 用例确认 |
| E5：bf16 权重转 fp16 溢出/精度 | 导出时统一转 fp16 并记录 clip 比例；maxrel 判据仍用 5e-3 |
