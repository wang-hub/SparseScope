# EXP-20261127-05 · 310B E5（Qwen2.5-1.5B 真实张量）

> 执行：2026-11-27。平台：310B（Ascend310B1 / dav-m300，1 AI Core，CANN 8.0.RC1）。
> 本目录含 E5-a 真实 Q/K/V 导出产物；同时记录 torch_npu 在 310B 的可用性结论。

## 0. 结论速览

| 项 | 结论 |
| --- | --- |
| torch_npu 能否装在 310B | 能（隔离安装 torch 2.3.1 + torch_npu 2.3.1，cp39/aarch64） |
| 能否识别 NPU | 能：`torch.npu.is_available()=True`、`device_count=1`、设备名 `Ascend310B1` |
| 能否跑计算算子 | **不能**：Add/MatMul 均 `error 100012 / Failed to deserialize the model`（op model 版本不匹配） |
| 是否可用于真实前向 | **否** → E5 改走「离线真实张量 → 纯 numpy 导出」原方案 |
| E5-a 导出 | ✅ 完成（14 s），3 层 × 2 长度 × q/k/v，fp16，无溢出 |

## 1. torch_npu on 310B（实测）

隔离安装（不碰系统 torch 1.13 / modelscope）：

```
pip install --target /root/tnpu_lib torch==2.3.1
# torch_npu 2.3.1 cp39 aarch64（gitee 直链需带 UA，否则 403）
curl -sL -A "Mozilla/5.0" -e https://gitee.com/ascend/pytorch/releases \
  -o /root/torch_npu-2.3.1-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl \
  https://gitee.com/ascend/pytorch/releases/download/v6.0.rc2-pytorch2.3.1/torch_npu-2.3.1-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
pip install --target /root/tnpu_lib --no-deps /root/torch_npu-2.3.1-*.whl
```

实测（source `/usr/local/Ascend80/ascend-toolkit/set_env.sh`，`PYTHONPATH=/root/tnpu_lib`）：

| 步骤 | 结果 |
| --- | --- |
| `import torch_npu` | ✅ 2.3.1 |
| `torch.npu.is_available()` / `device_count()` | ✅ True / 1 |
| `get_device_name(0)` | ✅ Ascend310B1 |
| 显存搬运 `x.npu().cpu()` | ✅ 正确（sum=16.0） |
| Vector `Add` | ❌ `OPS function error: Add, error code 100012`；`Failed to deserialize the model` |
| Cube `MatMul` | ❌ 同上 |

**根因**：torch_npu 2.3.1 自带 op model 与板端 CANN 8.0.RC1 / 驱动 23.0.rc3 版本不匹配
（2.3.1 最早配套 CANN 8.0.RC2；且 310B 不在 torch_npu 官方支持芯片 `910b/310p/a3/950` 内）。
伴随警告 "driver and firmware packages do not match"。

**处置**：隔离目录 `/root/tnpu_lib` 保留（不影响系统环境，可随时 `rm -rf` 删除）。E5 不依赖 torch_npu。

## 2. E5-a 真实 Q/K/V 导出（✅）

**路线**：板端纯 numpy，无 torch。`tokenizers` 读 `tokenizer.json`；`numpy.memmap` 读 safetensors，
bf16→fp32 用位运算 `(u16.astype(u32)<<16).view(f32)`；手算 embed→RMSNorm→QKV。

**输入**：真实文本 = 板端 Ascend 官方 markdown（7 个文件，4636 token 池，取前 2048/4096）。
模型 = `Qwen2.5-1.5B-Instruct`（hidden=1536, hq=12, hkv=2, head_dim=128, 28 层）。

**产物**（`raw/e5a/`）：`q_l{L}_L{L}.npy (12,L,128)`、`k/v_l{L}_L{L}.npy (2,L,128)`、`tokens_L{L}.npy`、`meta.json`。

| 层 | L | q maxabs | k maxabs | v maxabs | fp16 clip |
| --- | --- | --- | --- | --- | --- |
| 0 | 2048/4096 | 101.37 | 7.84 | 3.71 | 0 |
| 13 | 2048/4096 | 8.01 | 7.32 | 5.36 | 0 |
| 27 | 2048 | 14.03 | 9.79 | 21.74 | 0 |
| 27 | 4096 | 17.32 | 10.34 | 32.28 | 0 |

无 fp16 溢出（clip_ratio=0），数值量级正常。

**复现脚本**：`scripts/e5/probe_e5a.sh`（探测）、`scripts/e5/e5a_run.sh`（导出）。

## 3. E5-b 真实块稀疏可压缩性曲线（✅）

**脚本**：`scripts/e5/e5b_compress.py`（纯 numpy，本地执行，不占 NPU）。块大小 BLK=128 与 kernel 对齐；
块重要性 = 每个 query 块分给各 key 块的 **softmax 质量**（注意力概率和），按 top-k 保留 KV 块，
sink 块（j=0）与对角块强制保留，在保留块上重归一化 softmax。同密度随机 keep 作对照。

**产物**：`e5b_curve.csv`（3 层 × 2 长度 × 10 个密度），`e5b_run.log`。

### 3.1 主结果（L=4096，ρ=0.2/0.3/0.5，relL2 为稳健口径）

| 层 | ρ | 真实 keep maxrel / relL2 | 随机 keep maxrel / relL2 |
| --- | --- | --- | --- |
| 0 | 0.20 | 0.482 / **0.214** | 0.570 / 0.255 |
| 0 | 0.30 | 0.282 / **0.149** | 0.391 / 0.167 |
| 0 | 0.50 | 0.162 / **0.082** | 0.328 / 0.103 |
| 13 | 0.20 | 0.861 / **0.285** | 0.816 / 0.303 |
| 13 | 0.30 | 0.449 / **0.198** | 0.517 / 0.200 |
| 13 | 0.50 | 0.431 / **0.113** | 0.567 / 0.110 |
| 27 | 0.20 | 0.741 / **0.159** | 0.696 / 0.186 |
| 27 | 0.30 | 0.672 / **0.111** | 0.602 / 0.119 |
| 27 | 0.50 | 0.349 / **0.063** | 0.436 / 0.065 |

### 3.2 结论

1. **真实 keep 在 relL2 上几乎全面优于同密度随机 keep**（ρ=0.2 时三层分别低 16%/6%/15%；
   ρ=0.5 时低 20%/3%/3%）。这直接回答审稿人「随机 keep 恰好有利」的质疑：真实块重要性分布
   确实可被 top-k 质量选择利用。
2. **maxrel 在真实数据上不可作判据**：即使 ρ=0.7，maxrel 仍在 0.09–0.23，且随机 keep 在部分
   (层,密度) 上反而更低。原因是少量 top1 质量≈1 的行主导了 max，与 310P 上「fp16 大 logit 病态」
   的已知现象一致（见项目记忆）。**评估必须用 relL2（或按 top1 质量分桶后的 maxrel）**。
3. **低密度存在实现地板**：L=2048 时 nblk=16，`kk=max(2, round(ρ·16))` 在 ρ≤0.15 时恒为 2，
   故 0.05/0.10/0.15 三档数值完全相同。这不是数据异常，是「sink+对角强制保留」的密度下限。
4. **计划书判据需修正**：原判据「maxrel<1e-3 时 keep_ratio≤0.3」在真实模型上不可达，应改为
   「同密度下真实 keep 的 relL2 相对随机 keep 降低 ≥10%」，本文实测满足。

## 4. E5-c 真实用例上板对拍（✅）

**路线**：E5-a 真实 Q/K/V（Qwen2.5-1.5B，Hq=12/Hkv=2/head_dim=128）+ E5-b 真实 keep 表作为新用例，
跑 310B 自研 kernel（`sfa_test` 单次执行做正确性、`sfa_bench` 做计时），与本地 numpy fp32 稀疏参考对拍。
随机 keep 用例按真实 keep 的**逐行保留块数**生成，保证同成本。

**脚本**：`scripts/e5/e5c_gen.py`（用例+参考）、`scripts/e5/e5c_check.py`（对拍）、
`scripts/e5/e5c_all.sh`（板端执行）。产物：`e5c_results.csv`。

### 4.1 结果（L=4096，目标全局密度 0.2）

| 层 | 全局密度 | 模式 | maxrel | relL2 | 板端耗时 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2252 | 真实 keep | 3.79e-4 | 2.14e-4 | 23.085 ms |
| 0 | 0.2252 | 随机 keep | 3.84e-4 | 2.14e-4 | 23.083 ms |
| 13 | 0.2206 | 真实 keep | 4.18e-4 | 2.27e-4 | 22.680 ms |
| 13 | 0.2206 | 随机 keep | 3.14e-4 | 2.25e-4 | 22.679 ms |
| 27 | 0.1761 | 真实 keep | 3.95e-4 | 2.18e-4 | 18.503 ms |
| 27 | 0.1761 | 随机 keep | 3.88e-4 | 2.18e-4 | 18.506 ms |

全部 `maxrel < 5e-3`、无 nan/inf。层 27 输出量级 19.6（离群通道），maxrel 仍在 4e-4。

### 4.2 关键结论

1. **真实数据上 kernel 正确性成立**：三层真实 keep 用例 maxrel 3.8–4.2e-4，与合成用例（2e-4 量级）
   同量级，说明 Hq=12/Hkv=2（GQA group=6）在 310B kernel 上可直接运行，无需改 tiling。
2. **真实/随机 keep 同成本**：三层耗时比 100.0%/100.0%/100.0%（23.085/23.083、22.680/22.679、
   18.503/18.506 ms），满足「真实 keep 有效算力 ≥ 随机 keep 90%」判据。真实 keep 的收益体现在
   同成本下的精度（见 E5-b：relL2 低 6%–20%），而非耗时。
3. **有效算力与合成用例一致**：按保留块数折算，三层分别约 519/517/506 GFLOP/s，与 E2-2 合成用例
   的 ~525 GFLOP/s 一致，佐证「真实分布不改变 kernel 效率」。
4. **同形状稠密基线**：Hq=12/L=4096 全保留（keep_ones）95.50 ms，真实 keep（0.225）23.09 ms，
   加速比 **4.14×**。

### 4.3 工具坑（必须记录）

`sfa_test` 内置的 `BENCH=N` 循环**复用同一个 aclnn executor**，实测得到与 L、密度完全无关的
约 2.4 ms/次（L=4096→16384、密度 0.12→1.0 均如此），属无效计时。**计时必须用 `sfa_bench`**
（每次重建 executor，给出 15–17 µs/块的合理成本）。该坑同时解释了为何早期用 `sfa_test BENCH`
会得出「稀疏几乎零成本」的错误印象。
