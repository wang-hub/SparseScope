# EXP-20261126-03：310B 注意力基线

## 结论（一句话）

`aclnn PromptFlashAttention` 在 310B 上**不可实现**（算子未注册 + 运行时内核库缺失）；改用
**图 om 路线**后，稠密注意力基线已在本板 NPU 上跑通并对拍 PASS，S=256…8192 全部可用。

## 1. aclnn PFA 路线：否证

| 检查 | 结果 |
| --- | --- |
| `aclnnPromptFlashAttentionGetWorkspaceSize`（BSH/fp16/B1S256H8N8D64） | `361001`（参数校验即拒绝） |
| `config/ascend310b/aic-ascend310b-ops-info.json` | 693 个算子，注意力类 **0** 个 |
| 板端 `opp/built-in/op_impl/ai_core/tbe/kernel/` | **不存在** → 任何 aclnn 单算子都无法执行（`aclnnAdd` 也报 `561000`） |

完整证据见 `../EXP-20261126-02_b310_hw_probe/HW_PROBE.md` 第 8 节。

## 2. 图 om 路线：可用（关键前提）

**本板 ATC 必须用 `--soc_version=AS31XM1X`**，用 `Ascend310B1` 编出的 om 加载报 `545002`
（om 的 arch=2，运行时要求 arch=10）。根因与证据见 `HW_PROBE.md` 第 9 节。

图定义（`gen_attn_onnx.py`）：`O = Softmax(scale · QKᵀ) · V`，全 fp16，形状 `[BH, S, D]`，
`scale = 1/sqrt(D)`；落成 `Transpose → MatMul → Mul → Softmax → MatMul` 五个受支持算子。

## 3. 实测结果（BH=8, D=64，fp16，单 AI Core @1250 MHz）

| S | 时间 / iter | 有效算力 | 总 FLOP | 对拍 |
| --- | --- | --- | --- | --- |
| 256 | **0.300 ms** | 447 GFLOP/s | 0.134 G | PASS（1e-4） |
| 1024 | **4.54 ms** | 473 GFLOP/s | 2.15 G | PASS（5e-5） |
| 2048 | **20.11 ms** | 427 GFLOP/s | 8.59 G | PASS（2e-5） |
| 4096 | **65.99 ms** | 521 GFLOP/s | 34.4 G | PASS（2e-5） |
| 8192 | **875.3 ms** | 157 GFLOP/s | 137 G | PASS（5e-6） |

读数：
- S ≤ 4096 时算力稳定在 430–520 GFLOP/s（约 1/3 单核 fp16 峰值），说明图 om 路线没有明显额外开销。
- S=8192 吞吐掉到 157 GFLOP/s：注意力矩阵 `BH·S²·D` 达 1.07 GB，需要多轮 HBM 往返，
  **已进入带宽瓶颈**。这正是稀疏化方法在 310B 上的价值窗口（同时也是 16K 稠密不可行的直接证据：
  `BH=12, S=16384` 时仅一个中间张量就 6.4 GB）。
- 对拍误差随 S 增大反而下降（softmax 归一化后数值更集中），全部远低于 2e-2 阈值。

## 4. 复现

```bash
# 1) 本地生成 ONNX（需 onnx 包）
python gen_attn_onnx.py 8 4096 64 attn_dense_8_4096_64.onnx

# 2) 上传并跑规模扫描（脚本内已固定 --soc_version=AS31XM1X）
python ../../scripts/b310_put.py . /root/b310_pfa "bash bench_attn_sweep.sh"
```

## 5. 产物

| 文件 | 用途 |
| --- | --- |
| `gen_attn_onnx.py` | 参数化生成稠密注意力 ONNX（BH/S/D 可传参） |
| `attn_om_run.cpp` | 加载 om、NPU 执行、计时、抽样 CPU 对拍（`<om> [BH] [S] [D]`） |
| `bench_attn_sweep.sh` | S=256/1024/2048/4096 扫描 |
| `bench_attn_s8192.sh` | S=8192 单点 |
| `pfa_min.cpp` / `add_min.cpp` | aclnn 路线的否证证据（保留） |
| `om_load_probe.cpp` | om 加载最小探针（用于定位 545002） |
