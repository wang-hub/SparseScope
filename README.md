# SparseScope

Code for cost-model-driven sparse attention on NPUs that lack native sparse-attention support. The repository is code-only, the manuscript and LaTeX sources are not included. Section, figure, and table numbers in the comments below refer to the manuscript and serve as a reproduction map.

The artifact contains Ascend C operator sources for Ascend 310P (primary platform) and Ascend 310B (portability port), the host-side experiment drivers and analysis scripts, and the environment and reproduction documentation.

## Key facts

- Primary platform: Ascend 310P1 on an Orange Pi AI Station, 10 AI cores, 96 GB LPDDR4X, CANN 8.5.0.
- Secondary platform: Ascend 310B1 (dav-m300), one AI core, CANN 8.0.RC1, used for kernel portability and an independent cost-model refit.
- Models: Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, DeepSeek-R1-Distill-Llama-8B.
- 310P custom operators: `BlockScoreSelect`, `BlockRerankSelect`, `CubeMm`, `SparseFlashAttn`.
- 310B operator: `SparseFlashAttention` (head dimension 128, block size 128).

## Repository layout and result map

```text
SparseScope/
├── ascendc/                              # Ascend 310P custom operators and aclnn tests
│   ├── op_host/                          # Tiling and registration
│   ├── op_kernel/                        # Ascend C kernels
│   └── test/                             # aclnn test programs
│       # BlockScoreSelect + BlockRerankSelect -> two-stage selection, Sec. 4.1 (Fig. 7)
│       # SparseFlashAttn                      -> block-sparse kernel, Sec. 4.2
│       # CubeMm                               -> Cube microbenchmark for Sec. 3 / Table 1
│
├── ascendc310b/                          # Ascend 310B kernel port and portability experiments
│   ├── op_host/ op_kernel/ test/         # SparseFlashAttention port (BLK=128, HD=128)
│   └── scripts/
│       ├── build/run helpers             # b310_ssh.py, push_ascendc310b.py, build80_*.sh, install80.sh, run_cases.sh
│       ├── e1/                           # E1 kernel grid (L x density) -> Sec. 5.6 portability, 8.59x anchor, refit input
│       ├── e2/                           # Prefetch-pipelined kernel timing (Sec. 4.2 port)
│       ├── e5/                           # Real Qwen2.5-1.5B Q/K/V, block-sparsity curve, numerical cases -> Sec. 5.6
│       ├── pfa/                          # Dense-attention ONNX baseline helper
│       └── refit/refit_b310.py           # Independent 310B cost-model refit, 2K/4K fit -> 8K/16K holdout (Sec. 5.6)
│
├── scripts/
│   ├── common/                           # Environment checks, MindIE control, model runner (Sec. 5.1)
│   │   ├── p0_env_check5.sh, p0_inventory.sh
│   │   └── mindie_stop.sh, mindie_start.sh, p3_model_run.py
│   ├── cost_model/                       # Cost-model microbenchmarks and fits (Sec. 3, Sec. 5.2, Sec. 5.8, Sec. 5.10)
│   │   ├── p1_score.sh, p1_analyze_score.py        # Block scoring proxies -> Fig. 4, Table 1
│   │   ├── p1_select.sh, p1_analyze_select.py      # CPU vs NPU selection, top-k vs threshold -> Fig. 4, Table 1
│   │   ├── p1_gather.sh, p1_analyze_gather.py      # Block gather bandwidth -> Table 1, Sec. 3.1
│   │   ├── p1_compute.sh, p1_analyze_compute*.py   # Fused/unfused compute, density and block-size sweeps
│   │   │                                           # -> Fig. 2, Fig. 4, Fig. 5, Fig. 8, Table 1, Table 5 controls
│   │   ├── p4_bl_microbench.py, analyze_bl_microbench.py  # Independent n_tile / n_blk split -> Fig. 4, Fig. 5, Table 1
│   │   ├── model_cost.py --fit                     # 16K calibration and leave-out -> Fig. 5, Table 1, Sec. 3.2
│   │   ├── model_fit_p2.py                         # Real-model per-layer cost decomposition -> Fig. 5(b,c), Fig. 6
│   │   ├── scan_breakeven.py                       # Break-even density scan -> Fig. 6, Sec. 3.3
│   │   ├── p0_fit_prefill.py                       # Dense prefill scaling -> Fig. 3, Sec. 2.3
│   │   ├── p2_anchor_report.py, p2_anchor_fit.py   # 8K/16K/32K anchors and held-out validation -> Table 6
│   │   ├── p2_budget_alloc*.py/sh                  # Per-head budget allocation -> Table 5 budget control
│   │   ├── p2_sweep_cube.py/sh                     # Cube operator sweep -> Table 1 / Sec. 4.2
│   │   ├── p4_cost_sensitivity.py, p4_cost_joint.py # Sensitivity and joint feasibility -> Fig. 6, Fig. 11
│   │   └── p3_model_guided.py                      # Model-guided density decisions -> Sec. 5.8
│   ├── reference/                        # Pure PyTorch reference (Sec. 4, R3 equivalence check)
│   │   └── p2_ref.sh, p2_ref_sparse_attn.py
│   ├── calibration/                      # Threshold calibration for two-stage selection (Sec. 4.1, Sec. 5.1)
│   │   └── p2_tau_calib.sh, p3_tau_kmean.py, p2_tau_layerstat.py, p4_tau_host.sh
│   ├── operators/                        # 310P operator build/test wrappers and ctypes bindings (Sec. 4, R5-R6)
│   │   └── p2_ascendc.sh, p2_op.sh, p2_test_*.sh, p2_sfa_case.py, p2_sfa_bench.sh, p2_brs_bench.sh
│   ├── e2e/                              # Real-model Q/K/V dump, two-stage selection, layer timing
│   │   └── p2_e2e_host.sh, p2_e2e_dump.py, p2_e2e_eval.py, p2_e2e_run.sh, p2_e2e_merge.py
│   │                                           # -> Fig. 5(b,c), Fig. 8, Fig. 11 inputs, Table 5 guards, Table 6
│   ├── speed/                            # Prefill TTFT, fair PFA comparison, cross-model speed, decode
│   │   ├── p0_3_online.sh, p0_3_ttft_online.py, run_ttft_sfa.sh  # Online selector TTFT -> Fig. 3, Fig. 8, Sec. 5.2
│   │   ├── p3_ttft_compose.py, p3_mask_cost.sh/.py               # TTFT decomposition and mask cost -> Fig. 3, three-factor decomposition
│   │   ├── p5_pfa_fair_host.sh, p5_pfa_fair_compare.py, analyze_pfa_fair.py  # Four-arm PFA comparison -> Fig. 2, Sec. 2-3
│   │   ├── p5_host.sh, p5_full_b.sh, p5_14b_ttft.sh, p5_report.py # Cross-model TTFT -> Fig. 13, Sec. 5.6
│   │   └── p3_decode_host.sh, run_decode_sparse.sh, p3_decode_report.py, p3_decode_sparse.py
│   │                                           # Decode static reuse and latency -> Fig. 14, Sec. 5.7, Fig. 2(c)
│   ├── quality/                          # Accuracy evaluation, selectors, attribution, sweeps
│   │   ├── b_prep_data.sh, p4_data_prep.py, p4_verify_data.py   # RULER/LongBench-v2/PG-19 data (Sec. 5.1)
│   │   ├── p4_harness.py, p4_selectors.py, p4_w2_host.sh, p4_arm_host.sh, p4_w3_launch.sh
│   │   │                                           # NIAH and extended tasks -> Fig. 9, Fig. 12, Table 2-a, Table 3, Table 4
│   │   ├── p4_stats.py, p4_w2_report.py, p4_w3_report.py, analyze_ext_eval.py
│   │   │                                           # Paired bootstrap, equivalence, task reports -> Sec. 5.3-5.6
│   │   ├── p4_bench_host.sh, p4_bench2_host.sh, p4_sel_bench*.py, p4_sel_fidelity.sh
│   │   │                                           # Selector cost and porting fidelity -> Fig. 15, Sec. 5.8
│   │   ├── p3_g23_probe.py, p3_g23_blk_ctrl.sh, p3_needle_recall.py, p3_selvar_recall.py, p3_twostage_scan.py
│   │   │                                           # Loss attribution, block controls, recall -> Fig. 10, Table 5
│   │   ├── p3_niah_tf.py, p2_score_var16k.py, sweep14b.sh, analyze_sweep.py, analyze_sweep14b_detail.py
│   │   │                                           # Six-density and 14B sweeps -> Fig. 9, Table 4, Fig. 11
│   │   └── p4_trivial_host.sh, p4_reg_host.sh       # Static/sinks controls and harness regression
│   └── cross_platform/                   # E3 grid, 310P/310B tables, endpoint transfer sweeps
│       ├── e3_gen_grid.py, e3_p310_run.py          # 310P side of the 310B E1 grid -> Sec. 5.6
│       ├── e3_table.py, e3_trend_table.py          # 24/24 trend agreement and 6/6 numerical cases -> Sec. 5.6
│       ├── e3_endpoint_bb.sh, analyze_e3_endpoint.py # 14B/8B transfer endpoints -> Fig. 12, Fig. 13
│       └── e3_abort_bb.sh, e3_stage*_bb.sh, e3_p310_inner.sh, run_analyze_e3_bb.sh
│
├── docs/
│   ├── ENVIRONMENT.md                    # Verified hardware, software, models, paths, pitfalls
│   └── REPRODUCE.md                      # Step-by-step R0-R12 reproduction recipes
└── .gitignore
```

See `scripts/README.md` for execution conventions and per-folder script details.

## Quick start

Commands run on the 310P board host from the repository root (`/home/HwHiAiUser/sparse_attn_p0`). Full sequences, environment overrides, and output names are in `docs/REPRODUCE.md`.

```bash
# Stop MindIE before NPU benchmarks; start it again when finished.
bash scripts/common/p0_env_check5.sh
bash scripts/common/mindie_stop.sh

# Reference implementation self-test and 16K equivalence.
SELF_TEST=1 bash scripts/reference/p2_ref.sh
bash scripts/reference/p2_ref.sh

# Build operator packages one at a time (all share one custom OPP root).
bash scripts/operators/p2_op.sh BlockRerankSelect block_rerank_select all
bash scripts/operators/p2_op.sh CubeMm cube_mm all
bash scripts/operators/p2_op.sh SparseFlashAttn sparse_flash_attn all

# Real-model Q/K/V dump, selection, and kernel evaluation (from the repository root).
bash scripts/e2e/p2_e2e_host.sh dump
bash scripts/e2e/p2_e2e_host.sh select
BENCH=10 KDENSE=1 bash scripts/e2e/p2_e2e_host.sh fa

# Online selector TTFT.
bash scripts/speed/p0_3_online.sh

bash scripts/common/mindie_start.sh
```

Cost-model microbenchmarks write timestamped CSVs under `results/p1/`; the analysis scripts take those CSV paths as arguments and `model_cost.py --fit` expects canonical filenames. `docs/REPRODUCE.md` R1-R2 lists the exact commands, including the 16K/32K/64K score runs and the H=4 and H=28/16K compute runs.

## 310B port

The 310B tree is self-contained under `ascendc310b/` and uses SSH instead of Docker. Board connection settings are read from `~/.b310_board.json` or the `B310_HOST`, `B310_PORT`, `B310_USER`, and `B310_PASSWORD` environment variables. No board address or credential is stored in this repository.

```bash
cd ascendc310b/scripts
python push_ascendc310b.py
python b310_ssh.py build80_bin.sh
python b310_ssh.py install80.sh
python b310_ssh.py run_cases.sh 0 1 2 3 4 5 6 7 31
python b310_ssh.py rep_multi.sh

# Independent cost-model refit after exporting E1 results (see docs/REPRODUCE.md R12).
python refit/refit_b310.py --csv e1_results.csv --json --out b310_refit.json
```

The 310B build expects CANN 8.0.RC1 under `/usr/local/Ascend80` and the project at `/root/sfa/proj_ai_core-ascend310b1`. See `ascendc310b/README.md` for the hardware-semantics checklist, operator semantics, and E1/E2/E5/refit instructions.

## What is not included

- Manuscript and LaTeX sources.
- Raw run outputs and intermediate analysis files (`results/`, logs, timestamped CSVs, JSON summaries).
- Model weights and evaluation datasets.
- Compiled operator packages (`.run`, `.so`), object files, and dumped tensors (`.bin`, `.npy`).
- Local board configuration (`~/.b310_board.json`) and scratch scripts.

Every result reported in the manuscript is regenerated by the scripts in this repository on the listed hardware; see `docs/REPRODUCE.md`.
