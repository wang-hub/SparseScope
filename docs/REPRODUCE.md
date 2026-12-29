# Reproduction guide

This guide maps the measurements in the paper to the scripts in this repository. Commands are written for the 310P host, from the repository root at `/home/HwHiAiUser/sparse_attn_p0`, and dispatch work into the `mindie` container with `docker exec`. See `docs/ENVIRONMENT.md` for the hardware, container, model, and data paths.

The repository does not ship raw run outputs, model weights, datasets, or compiled operator packages. Every run below writes new outputs under `results/`, `/root/...` in the container, or the repository root; these paths are intentionally ignored by `.gitignore`. Values quoted in the paper come from such runs.

Before starting, confirm that MindIE is stopped and the model and data paths exist:

```bash
bash scripts/p0_env_check5.sh
bash scripts/mindie_stop.sh
```

Run one long-context process at a time. On 310P, reusing one process across multiple long-context configurations can trigger driver resets, and concurrent model processes corrupt timing. After finishing the board experiments, restore MindIE with `bash scripts/mindie_start.sh`.

## R0. Operator build prerequisite

`scripts/p2_op_inner.sh` reuses a CANN `msopgen` project skeleton at `/root/ascendc_test/AddCustom` inside the container. Create one once with `msopgen` for your CANN 8.5.0 installation, or set `TPL` in the environment when invoking the inner build script to point to an existing skeleton. All four 310P operators use this skeleton.

## R1. Cost-model microbenchmarks

These runs produce the per-primitive measurements used by the cost model. They cover block scoring, selection, gather, and compute, including the fused and per-block variants.

```bash
bash scripts/p1_score.sh
bash scripts/p1_select.sh
bash scripts/p1_gather.sh
bash scripts/p1_compute.sh
python3 scripts/p1_analyze_score.py
python3 scripts/p1_analyze_select.py
python3 scripts/p1_analyze_gather.py
python3 scripts/p1_analyze_compute.py
python3 scripts/p1_analyze_compute_bs.py
```

`scripts/bench_*.py` are container-side benchmark bodies called by the `p1_*.sh` wrappers. `scripts/p1_verify_select.py` cross-checks the selection arithmetic against a CPU reference.

## R2. Cost model fit, break-even, and budget allocation

```bash
python3 scripts/model_cost.py --fit
python3 scripts/model_fit_p2.py
python3 scripts/scan_breakeven.py
bash scripts/p2_budget_alloc.sh
python3 scripts/p2_budget_alloc_report.py
```

These scripts read the R1 outputs under `results/` and print the fitted constants, leave-out errors, and break-even density. `scripts/p2_anchor_fit.py` and `scripts/p2_anchor_report.py` perform the optional anchor-length check. `scripts/p4_cost_sensitivity.py` and `scripts/p4_cost_joint.py` are offline analyses that combine the fitted model with measured selector costs; they expect the anchor JSON produced by those optional anchor runs.

## R3. Reference implementation equivalence

The pure-PyTorch reference implements block scoring, top-k selection, sparse gather, and online softmax without the custom operators.

```bash
SELF_TEST=1 bash scripts/p2_ref.sh
bash scripts/p2_ref.sh
```

The first command runs the container-side numerical self-test. The second runs the 16K dense, masked, and gather comparison and writes a JSON record under `results/p2/`.

## R4. Threshold calibration and block tables

The thermal/sink threshold is calibrated on the Ascend documentation corpus. This step needs the NPU and uses `torch_npu`, so MindIE must be stopped.

```bash
bash scripts/p2_tau_calib.sh
```

The result is copied into `/root/tau_calib` and a timestamped directory under `results/`. It provides the pool-statistics threshold tables used by the original selector configuration.

The paper's deployed selector uses a `kseg8` query pooling rule with per-model threshold tables:

```bash
# 14B table, used by p4_w2_host.sh single-stage arm
bash scripts/p4_tau_host.sh

# 7B table, used by p0_3_online.sh
MODEL=/models/Qwen2.5-7B-Instruct OUT_DIR=/root/tau_sweep bash scripts/p4_tau_host.sh

# 8B transfer table
MODEL=/models/DeepSeek-R1-Distill-Llama-8B OUT_DIR=/root/tau_kseg8_llama_sweep bash scripts/p4_tau_host.sh
```

The E3 transfer scripts read `/root/tau_kseg8_qwen_sweep` and `/root/tau_kseg8_llama_sweep`. If the 14B table was written to `/root/tau_kseg8_qwen`, link it before running those scripts:

```bash
docker exec mindie ln -sfn /root/tau_kseg8_qwen /root/tau_kseg8_qwen_sweep
```

MindIE must remain stopped for all NPU experiments below, including the model evaluations in R9. It reserves most of the 96 GB device memory while running. Only start it again after the board experiments are complete, or when you want to serve the model for an independent check.

## R5. Build, install, and test the 310P operators

Each operator must be built and tested one at a time. Installing one package overwrites the previous one in `/root/p2_ascendc/install`, which is intentional and also tests that the operator does not depend on stale headers or libraries.

```bash
bash scripts/p2_ascendc.sh all
bash scripts/p2_op.sh BlockRerankSelect block_rerank_select all
bash scripts/p2_op.sh CubeMm cube_mm all
bash scripts/p2_op.sh SparseFlashAttn sparse_flash_attn all
```

The packages are left in `/root/p2_ascendc/<Name>/build_out/custom_opp_*.run`. The test programs are copied from `ascendc/test/` and compiled against the installed custom API. To build a package without installing or testing it, use `build`; to reinstall an existing package, use `install`.

The online TTFT experiment in R7 loads three operators at once. Because of the overwrite behavior, install each of them into a separate root and export the roots in order:

```bash
docker exec mindie bash -lc '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  for spec in "BlockScoreSelect install_bss" "BlockRerankSelect install" "SparseFlashAttn install_sfa"; do
    set -- $spec
    RUN=$(ls /root/p2_ascendc/$1/build_out/custom_opp_*.run | head -1)
    bash "$RUN" --quiet --install-path=/root/p2_ascendc/$2
  done'
```

`scripts/p0_3_online.sh` then exports `/root/p2_ascendc/install_bss`, `install`, and `install_sfa` in that order.

## R6. Kernel numerical checks

For the deployed sparse flash-attention kernel, the self-test generates reference inputs, runs the kernel, and checks the maximum relative error. The default cases are the representative shape and sparsity cases; the full regression uses cases `0` through `7`.

```bash
CFGS=0,1,2,3,4,5,6,7 bash scripts/p2_op.sh SparseFlashAttn sparse_flash_attn test
CASE=7 ITERS=5 bash scripts/p2_sfa_bench.sh
```

The bench wrapper times a single case with the installed package. `scripts/p2_sfa_case.py gen` and `check` expose the generator and checker if you want to inspect individual tensors; `scripts/p2_sfa_det.sh` and `scripts/p2_sfa_v2val.sh` are determinism and variant checks.

## R7. Real-model Q/K/V, two-stage selection, and layer timing

The end-to-end layer evaluation uses real Qwen2.5-7B-Instruct Q/K/V at 16K, selected layers, and real block tables. Run the stages in order. Each host wrapper copies its own container-side files and switches the installed operator before running.

```bash
bash scripts/p2_e2e_host.sh dump
bash scripts/p2_e2e_host.sh select
BENCH=10 KDENSE=1 bash scripts/p2_e2e_host.sh fa
```

`dump` writes `q.bin`, `k.bin`, and `v.bin` for the default layers `0,4,9,13,18,22,27` under `/root/p2_e2e/L16384`. `select` installs `BlockScoreSelect` and writes the per-density keep tables and selection timing. `fa` installs `SparseFlashAttn`, runs the dense reference and sparse kernel, and reports kernel time and numerical metrics. `KDENSE=1` additionally runs the kernel in its dense mode for the first layer, which provides the linearity anchor. Override `LAYERS`, `DENS`, `WORK`, or `SEQ_LEN` to change the grid.

The synthetic smoke path does not need dumped tensors or calibrated thresholds:

```bash
bash scripts/p2_e2e_host.sh smoke
```

## R8. Online selector and TTFT

### Deployed selector end-to-end TTFT

`p0_3_online.sh` measures the dense and online-selector arms in one session so that both share the same device thermal state. It requires the 7B `kseg8` table at `/root/tau_sweep/tau_d020.npy` and the three separate operator roots from R5, and it requires MindIE to be stopped.

```bash
bash scripts/p0_3_online.sh
ARMS=both bash scripts/p0_3_online.sh
```

The output JSON records per-arm TTFT and layer statistics under `/root/p3/`. Copy it back with `docker cp mindie:/root/p3/online_ttft_both_16384_020.json .` if you need a host copy.

### Sparse TTFT with precomputed block tables

`run_ttft_sfa.sh` runs the sparse-side TTFT measurement. It first installs `BlockRerankSelect` and computes block tables with a dense prefill, then installs `SparseFlashAttn` and times dense and sparse TTFT in one process. It restores the `BlockRerankSelect` installation and restarts MindIE when finished.

```bash
L=16384 DENS=020 ITERS=3 bash scripts/run_ttft_sfa.sh
```

### Cross-model speed (P5)

`p5_pfa_fair_host.sh` compares the vendor dense PFA path with our kernel on the same dumped Q/K/V tensors and decomposes the speedup into compute, mask, and launch components. It needs the R7 dump and the SparseFlashAttn package.

```bash
bash scripts/p5_pfa_fair_host.sh
```

`p5_host.sh` sweeps cross-model, cross-task real prompts for TTFT. It requires the `BlockRerankSelect` and `SparseFlashAttn` packages and the calibrated tables in `/root/tau_calib` or the kseg8 directories described in its header. It switches installations between phases and restores `BlockRerankSelect` at the end.

```bash
bash scripts/p5_host.sh smoke
bash scripts/p5_host.sh all
```

`p5_full_b.sh` runs the full three-model sweep with one model per process. `p5_14b_ttft.sh` reruns only the 14B single-model TTFT point.

## R9. Quality evaluation

### Data preparation

RULER 16K, LongBench-v2, and PG-19 inputs are downloaded into `/root/p4_data` inside the container:

```bash
bash scripts/b_prep_data.sh
```

Use `scripts/p4_verify_data.py` inside the container to check sequence limits and required fields.

### NIAH and task harness

`scripts/p4_harness.py` is the unified evaluation harness. `scripts/p4_w2_host.sh` orchestrates the selector matrix, the NIAH sweep, the extended tasks, and the end-to-end baseline selectors. It runs one `docker exec` process per arm and resumable JSONL output. Use `bash scripts/p4_w2_host.sh` for the full sequence, or select a phase:

```bash
PHASE=matrix bash scripts/p4_w2_host.sh
PHASE=niah   bash scripts/p4_w2_host.sh
PHASE=exp    bash scripts/p4_w2_host.sh
PHASE=e2e    bash scripts/p4_w2_host.sh
```

The single-arm entry point is `scripts/p4_arm_host.sh`:

```bash
SELECTOR=twostage TASK=niah L=16384 DENS=020 \
  KINDS=number,word,uuid DEPTHS=0.1,0.25,0.5,0.65,0.8,0.9 \
  SEEDS=20261111,20261112 TAG=niah_twostage \
  bash scripts/p4_arm_host.sh
```

`scripts/p4_w3_launch.sh` runs the end-to-end baseline selectors in separate processes (`ARMS="dense quest infllm"`). `scripts/p4_trivial_host.sh` runs the static-window and sinks-only controls. `scripts/p4_stats.py` computes paired bootstrap quality intervals and equivalence tests; `scripts/p4_w2_report.py` and `scripts/p4_w3_report.py` summarize the resulting JSONL files.

### Selector microbenchmarks and calibration checks

```bash
bash scripts/p4_bench_host.sh 2048,16384
bash scripts/p4_bench2_host.sh 8192,16384
bash scripts/p4_sel_fidelity.sh
bash scripts/p4_reg_host.sh
```

These scripts report selector overhead, compare the batched NPU selector implementations against the per-head reference, and verify that the harness reproduces the earlier NIAH path. The density sweep and model-transfer analysis are driven by `scripts/sweep14b.sh`, `scripts/analyze_sweep14b_detail.py`, `scripts/p4_bl_microbench.py`, and the E3 scripts below.

## R10. Decode experiments

### Static block reuse study

This measures the fraction of decode attention mass covered by a block table selected during prefill, including the sliding-window and oracle variants. It runs on the temporary model copy in the container and does not require custom operators.

```bash
bash scripts/p3_decode_host.sh
python3 scripts/p3_decode_report.py .
```

The individual configurations are in `scripts/p3_decode_reuse_run.sh` and `scripts/p3_decode_win_run.sh`.

### In-model decode timing

`run_decode_sparse.sh` times dense decode and static-reuse decode (`s4` and `s28` arms) at a chosen length and batch list. It stops MindIE for the measurement and restarts it afterwards.

```bash
L=16384 STEPS=8 WARMUP=2 ARMS=dense,s4,s28 bash scripts/run_decode_sparse.sh
```

The JSON result is copied to the repository root as `decode_sparse_L16384_d020.json`. `scripts/p3_decode_bench.py` and `scripts/p3_ttft_compose.py` are the lower-level timing and TTFT composition helpers.

## R11. Cross-platform check (E3)

E3 generates the same synthetic grid on both platforms, runs the 310B port and the 310P kernel on those cases, and builds the numerical and trend tables. The 310B side is in `ascendc310b/scripts/e1` and `ascendc310b/scripts/e5`; see `ascendc310b/README.md`.

The 310P side uses container-side helpers. Grid generation and table construction are offline, so copy those scripts into the container once:

```bash
docker cp scripts/e3_gen_grid.py scripts/e3_table.py scripts/e3_trend_table.py \
  mindie:/root/p3_src/
docker exec mindie bash -lc 'cd /root/p3_src && python3 e3_gen_grid.py --out /root/e3_trend'
```

`e3_p310_run.py` runs one generated case directory with the SparseFlashAttn package installed and compares the output against the reference. `e3_trend_table.py` builds the speedup-versus-length table from the `/root/e3_trend` grid and the 310B `e1_results.csv`; `e3_table.py` merges the 310B `e5c_results.csv` with the 310P JSON outputs. The transfer NIAH sweeps for 8B and 14B are the container-side scripts `e3_endpoint_bb.sh`, `e3_stage1_bb.sh`, and `e3_stage2_bb.sh`; `scripts/analyze_e3_endpoint.py` summarizes their JSON outputs. Run each long-context sweep in a separate process and wait between arms.

## R12. 310B port and independent refit

The 310B tree is independent of the 310P host setup. Configure `~/.b310_board.json` or the `B310_HOST`, `B310_PORT`, `B310_USER`, and `B310_PASSWORD` environment variables, then follow `ascendc310b/README.md`. The entry points are:

```bash
cd ascendc310b/scripts
python push_ascendc310b.py
python b310_ssh.py build80_bin.sh
python b310_ssh.py install80.sh
python b310_ssh.py run_cases.sh 0 1 2 3 4 5 6 7 31
python b310_ssh.py rep_multi.sh
```

The E1 baseline, E2 pipeline, and E5 real-model experiments are under `ascendc310b/scripts/e1`, `e2`, and `e5`, with summaries under `ascendc310b/experiments`. The 310B refit tables in `results` are produced by the `e5` scripts and copied into `ascendc310b/experiments/EXP-20261129-02_b310_costmodel_refit/b310_refit.json`.

## Output conventions

- 310P host wrappers write logs and JSON summaries under `results/` or the repository root. Timestamps are appended by most wrappers.
- Container-side scripts read inputs from `/root/p2_src`, `/root/p3_src`, or `/root/p2_e2e`, and write results under `/root/p3` or the working directory given by `--out`.
- Raw tensors, `.bin` files, compiled packages, and downloaded datasets are not tracked. Re-running the commands above regenerates them.
- If a wrapper uses a fixed path that differs from your mount, override the documented environment variables or create a symlink inside the container. `docs/ENVIRONMENT.md` lists the expected paths.
