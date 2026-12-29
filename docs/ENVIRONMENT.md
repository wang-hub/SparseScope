# Environment

This document records the hardware and software environment used for the reported measurements. The board hosts are referred to as A and B; they are two independent single-card machines with no interconnect, so absolute timings are never compared across hosts.

## 1. Ascend 310P (primary platform)

| Item | Value |
| --- | --- |
| Device | Orange Pi AI Station, Ascend 310P1 |
| NPU | 10 Cube cores + 8 Vector cores, dav-m310 / dav-m200 mixed ISA |
| Memory | 96 GB LPDDR4X, peak read bandwidth 204.8 GB/s |
| Measured bandwidth | 204 GB/s single-pass reduction read (64 KB working set); 175 GB/s contiguous `copy_` (85% peak); 87.8 GB/s block gather and 93.4 GB/s contiguous copy (16/32 MB two-point fit) |
| Host launch floor | about 60 us per operator (below roughly 8 MB, single operators do not expose bandwidth) |
| Hosts | Two independent single-card stations, A and B, no card-to-card link |
| OS | openEuler 22.03 |
| Driver | 7.6.T7.0.B053 (package / npu-smi 24.1.t52.b060) |
| Container image | `mindie:2.3.0-opiaistation-py310-ubuntu22.04-aarch64` |
| CANN | 8.5.0 inside the container (`/usr/local/Ascend/cann-8.5.0`) |
| Python | 3.10.12 inside the container, 3.9.9 on the host |
| PyTorch / torch_npu | torch 2.1.0, torch_npu 2.1.0.post18 |
| MindIE | 2.3.0.B160 |
| Transformers / NumPy | transformers 4.51.0, numpy 1.26.3 inside the container |

The host installation contains only the driver, firmware, nnrt, and toolbox. All NPU scripts run inside the `mindie` container and are launched through `docker exec mindie` by the host-side wrappers in `scripts/`.

A and B were re-checked on 2026-12-28 and have identical CANN, driver, torch_npu, MindIE, and container image versions.

### 1.1 Board paths and models

The repository is expected at `/home/HwHiAiUser/sparse_attn_p0` on the board host. Scripts copy sources into fixed container paths:

- `/root/p2_src`: 310P operator sources, tests, and P2 helper scripts.
- `/root/p3_src`: model evaluation scripts.
- `/root/p2_ascendc/`: msopgen projects, compiled packages, and custom OPP install roots.
- `/root/p2_e2e/`: dumped real-model Q/K/V tensors.
- `/root/tau_calib/`, `/root/tau_kseg8_qwen/`, `/root/tau_sweep/`: calibrated threshold tables.
- `/root/p4_data/`: RULER, LongBench-v2, and PG-19 inputs.

Models used:
- `/models/Qwen2.5-7B-Instruct` (primary; 28 layers, 28 query heads, 4 KV heads, head dimension 128)
- `/models/Qwen2.5-14B-Instruct` (48 layers, 40 query heads, 8 KV heads)
- `/models/DeepSeek-R1-Distill-Llama-8B` (32 layers, 32 query heads, 8 KV heads, Llama-3 RoPE)

Some scripts deployed on host B refer to `/models/Qwen2.5-7B-Instruct-hf`. This is only a directory naming difference; symlink the path or override the `MODEL` variable to match the local mount.

## 2. Ascend 310B (portability platform)

| Item | Value |
| --- | --- |
| Device | Ascend 310B1 (dav-m300), 1 AI core at 1250 MHz |
| Memory | 11577 MB |
| Driver | npu-smi 23.0.rc3, user-space driver 23.0.rc3.b050 |
| Default CANN | 7.0.RC1 (not used for this operator) |
| Experimental CANN | 8.0.RC1 under `/usr/local/Ascend80` |
| Python | 3.9.9, torch 1.13.0, modelscope 1.37.1, numpy 1.22.4 |
| Inference stack | No torch_npu, transformers, or MindIE in system Python; no Docker |

The 310B board holds Qwen2.5-1.5B-Instruct (3.09 GB, 28 layers, head dimension 128, 12 query heads, 2 KV heads) under `/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-1___5B-Instruct`. Only offline exported tensors are used; no full model forward is run on 310B.

See `ascendc310b/README.md` for the 310B build path, hardware-semantics checklist, and verified target architectures.

## 3. Environment variables inside the 310P container

Each board-side shell needs:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
V=/root/p2_ascendc/install/vendors/customize
export ASCEND_CUSTOM_OPP_PATH=$V
export LD_LIBRARY_PATH=$V/op_api/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:$LD_LIBRARY_PATH
```

The host wrappers in `scripts/` set these internally; directly invoked container commands must set them explicitly.

## 4. Platform-specific pitfalls already handled in the code

Ordered by impact:

1. On dav-m200, `Nd2Nz` GM-to-L1 is carried by MTE3. Using an `MTE2_MTE1` event can let MTE1 read data that is not yet in L1, giving random accuracy errors. See the header comment in `ascendc/op_kernel/sparse_flash_attn.cpp`.
2. UB-to-UB `DataCopy` pipe ownership is ambiguous. Use `V_MTE3` / `MTE3_V` event pairs to avoid intermittent races.
3. When L0B is in use by `Mmad`, a separate `M_MTE1` event must block the following `LoadBV`; otherwise the device reports `AIC input error 507015`.
4. dav-m310 has no `Compare`, `CompareScalar`, or `Select`. Threshold checks, `k_min` fallback, and negative-row normalization are written with arithmetic equivalents (`Adds/Relu/Muls/Mins/Abs/Max`).
5. `QUE_MAX_EVENT = 8`. Event IDs in the kernel are assigned per pipe pair and must be closed before kernel exit.
6. Installing two custom operators into the same custom OPP root overwrites the first. Build and test one operator per installation phase.
7. The AICPU random operator is unreliable (`StatelessRandomNormalV2` raises an aicpu exception). All test tensors are generated on CPU and copied to the device.
8. On layer 27 of Qwen2.5-7B, the vendor dense PFA output contains NaN from fp16 softmax overflow. The dense baseline for that layer uses our kernel with `cfg=1`; this is recorded in the output reports.
9. Do not build the `[L,L]` causal mask with `repeat_interleave`; it takes about 37 s at 16K. Use `expand + reshape` (about 20.9 ms), as in `scripts/speed/p3_mask_cost.py`.
10. Custom OPP binaries are tied to the CANN minor version. Rebuild from `ascendc/` sources when the CANN version changes.

## 5. Memory and process preconditions

- A single `[L,L]` bool mask at 16K is 268 MB. The PFA comparison holds causal, keep, and block masks simultaneously, peaking around 1 GB.
- Stop MindIE before tau calibration, end-to-end evaluation, and PFA comparisons. With 96 GB device memory, MindIE reserves about 79 GB by default, leaving roughly 11 GB free:

```bash
bash scripts/common/mindie_stop.sh
# after the experiment
bash scripts/common/mindie_start.sh
```

- Run each long-context task in a separate process. Reusing one process across multiple long-context configurations on 310P can trigger driver resets. The P4/P5 drivers already follow this pattern, with a cooldown between arms.
- The 310P host persistent directory is `/home/HwHiAiUser/sparse_attn_p0`. Scripts use `docker cp` to move only the needed sources into `/root/p2_src`, `/root/p3_src`, or `/root/p2_e2e`; generated outputs are copied back to the host repository under `results/` or the current working directory.

## 6. First things to check when reproducing

1. Timings shift overall while ratios stay normal: check board frequency and temperature; compare speedups, not absolute milliseconds.
2. Accuracy collapses: verify `ASCEND_CUSTOM_OPP_PATH` points to the operator just installed (the overwrite issue), then check sink retention and negative-row normalization.
3. Kernel output contains NaN: check for an all-zero keep row (missing sink retention) and for fp16 logit overflow.
