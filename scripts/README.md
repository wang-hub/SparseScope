# Scripts

This directory contains the host-side drivers and container-side helpers for the 310P experiments. Most `*_host.sh` and `p*.sh` scripts are run on the 310P board host from `/home/HwHiAiUser/sparse_attn_p0` and dispatch work into the `mindie` container with `docker exec`. Python scripts copied into `/root/p2_src` or `/root/p3_src` run inside the container with `torch_npu` and the installed custom operators.

See `docs/ENVIRONMENT.md` for the container, model, and data paths and `docs/REPRODUCE.md` for complete command sequences. Raw outputs are written under `results/` or the repository root and are not tracked.

## Execution conventions

- Stop MindIE before any NPU run: `bash scripts/mindie_stop.sh`. Start it again with `bash scripts/mindie_start.sh` only after experiments finish.
- The custom operator installation in `/root/p2_ascendc/install` holds one operator at a time. `p2_op.sh` and `p2_ascendc.sh` switch it as needed. The online TTFT experiment uses three separate roots, `install_bss`, `install`, and `install_sfa`.
- Run one long-context process at a time and allow a cooldown between arms. The P4/P5 wrappers already launch separate processes per arm.
- On a clean container, `scripts/p2_op_inner.sh` expects an `msopgen` skeleton at `/root/ascendc_test/AddCustom`. Override `TPL` or create the skeleton for your CANN version.
- Scripts that read `/models/Qwen2.5-7B-Instruct-hf` only reflect a directory naming difference on the second board host. Symlink it or override `MODEL`.

## Experiment-to-script map

| Paper experiment | Entry scripts | Notes |
| --- | --- | --- |
| R0 environment check | `p0_env_check5.sh`, `p0_inventory.sh` | Board, driver, container, model and data inventory |
| R1 primitive microbenchmarks | `p1_score.sh`, `p1_select.sh`, `p1_gather.sh`, `p1_compute.sh`, `p1_analyze_*.py`, `p1_verify_select.sh` | Produce cost-model inputs under `results/p1` |
| R2 cost-model fit | `model_cost.py`, `model_fit_p2.py`, `scan_breakeven.py`, `p2_budget_alloc*.sh/.py`, `p2_anchor_*.py`, `p4_cost_*.py` | Fit constants, break-even density, budget tradeoff, anchor and sensitivity checks |
| R3 reference implementation | `p2_ref.sh`, `p2_ref_sparse_attn.py` | `SELF_TEST=1` self-test then 16K equivalence check |
| R4 threshold calibration | `p2_tau_calib.sh`, `p3_tau_kmean.py`, `p4_tau_host.sh`, `p2_tau_layerstat.py` | Pool statistics table and per-model `kseg8` tables |
| R5 operator build/install/test | `p2_ascendc.sh`, `p2_ascendc_inner.sh`, `p2_op.sh`, `p2_op_inner.sh`, `p2_test_*.sh` | Build and install one operator at a time |
| R6 kernel numerical checks | `p2_sfa_case.py`, `p2_sfa_bench.sh`, `p2_sfa_bench_multi.sh`, `p2_sfa_det.sh`, `p2_sfa_v2val.sh`, `p2_sfa_blkdiag.py` | Regression cases, timing, determinism, block diagnostics |
| R7 real-model Q/K/V and layer timing | `p2_e2e_host.sh`, `p2_e2e_dump.py`, `p2_e2e_eval.py`, `p2_e2e_run.sh`, `p2_e2e_metrics_kd.py`, `p2_e2e_report.py`, `p2_e2e_summary.py` | `dump`, `select`, `fa`, synthetic `smoke`; `p2_e2e_*.py` are container-side |
| R8 online selector TTFT | `p0_3_online.sh`, `p0_3_ttft_online.py`, `run_ttft_sfa.sh`, `ttft_sfa_inner.sh`, `p3_ttft_sfa.py` | `p0_3_online.sh` loads three operators from separate roots; `run_ttft_sfa.sh` switches BRS/SFA installs |
| R8 cross-model speed | `p5_host.sh`, `p5_full_b.sh`, `p5_14b_ttft.sh`, `p5_keep.py`, `p5_ttft.py`, `p5_report.py`, `p5_probe_model.py`, `p5_probe_pfa.py` | Real prompts across 7B/8B/14B; `p5_host.sh` switches installations per phase |
| R8 PFA fair comparison | `p5_pfa_fair_host.sh`, `p5_pfa_fair_compare.py`, `analyze_pfa_fair.py` | Four-arm comparison on the same Q/K/V tensors |
| R9 data preparation | `b_prep_data.sh`, `p4_data_prep.py`, `p4_verify_data.py` | Download and verify RULER 16K, LongBench-v2, PG-19 |
| R9 NIAH and task harness | `p4_harness.py`, `p4_selectors.py`, `p4_arm_host.sh`, `p4_w2_host.sh`, `p4_w3_launch.sh`, `p4_trivial_host.sh`, `p4_reg_host.sh`, `p4_sel_matrix.py` | Separate process per arm, resumable JSONL output |
| R9 statistics and reports | `p4_stats.py`, `p4_w2_report.py`, `p4_w3_report.py`, `analyze_ext_eval.py`, `analyze_sweep.py`, `analyze_sweep14b_detail.py` | Paired tests, task summaries, density sweep aggregation |
| R9 selector costs and fidelity | `p4_bench_host.sh`, `p4_bench2_host.sh`, `p4_sel_bench.py`, `p4_sel_bench2.py`, `p4_sel_fidelity.sh` | Per-layer selector overhead and batched-vs-reference agreement |
| R9 density sweep and length anchors | `sweep14b.sh`, `p4_bl_microbench.py`, `p2_sweep_cube.sh`, `p2_sweep_cube.py`, `p2_scorevar.sh`, `p2_score_var16k.py`, `p3_twostage_scan.py`, `p3_needle_recall.py`, `p3_selvar_recall.py` | Transfer sweep and component sensitivities |
| R10 decode static reuse | `p3_decode_host.sh`, `p3_decode_reuse.py`, `p3_decode_reuse_run.sh`, `p3_decode_win_run.sh`, `p3_decode_report.py` | Prefill block table retention during decode |
| R10 decode timing | `run_decode_sparse.sh`, `p3_decode_sparse.py`, `p3_decode_bench.py`, `p3_ttft_compose.py` | Dense vs `s4`/`s28` static-reuse timing |
| R11 cross-platform E3 | `e3_gen_grid.py`, `e3_p310_run.py`, `e3_table.py`, `e3_trend_table.py`, `e3_*_bb.sh`, `analyze_e3_endpoint.py` | 310P and 310B use the same grid and real cases |
| R7/R8 PFA mask and attribution | `p3_mask_cost.sh`, `p3_mask_cost.py`, `p3_g23_probe_run.sh`, `p3_g23_blk_ctrl.sh`, `p3_g23_criterion.py` | Mask construction cost and loss attribution probes |
| Operator wrappers | `p3_bss.py`, `p3_brs.py`, `p3_sfa.py`, `p3_brs_bench_host.sh`, `p2_brs_bench.sh` | ctypes bindings and microbenchmarks for installed custom operators |

## File groups

- **Host-side wrappers (`*.sh`, `p0_*.sh`, `p1_*.sh`, `p2_*host.sh`, `p4_*host.sh`, `p5_*host.sh`, `run_*.sh`, `e3_*_bb.sh`)**: run on the board host, use `docker cp` and `docker exec mindie`, and collect outputs. Server-side container scripts use `/root/...` paths and are copied in by the wrappers.
- **Container-side scripts (`p2_e2e_dump.py`, `p3_*.py`, `p4_harness.py`, `p4_selectors.py`, `p5_keep.py`, `p5_ttft.py`, etc.)**: assume `source /usr/local/Ascend/ascend-toolkit/set_env.sh` and the installed operator environment. Many read `/root/p3_src` and write `/root/p3`; wrappers copy them there.
- **Offline analysis (`analyze_*.py`, `p4_cost_*.py`, `p2_budget_alloc_report.py`, `p4_stats.py`, `e3_*_table.py`)**: pure CPU Python. Some read result files from `results/` produced by earlier board runs.
- **310B scripts**: live under `ascendc310b/scripts/` and use SSH rather than Docker. See `ascendc310b/README.md`.

## Common environment overrides

| Variable | Used by | Meaning |
| --- | --- | --- |
| `ROOT` | `run_ttft_sfa.sh`, `run_decode_sparse.sh`, `p4_trivial_host.sh` | Repository root on the board host, default `/home/HwHiAiUser/sparse_attn_p0` |
| `MODEL` | `p4_arm_host.sh`, `p4_tau_host.sh`, `p4_trivial_host.sh`, `p4_reg_host.sh` | Model directory inside the container |
| `L`, `DENS`, `ITERS`, `WARMUP` | Most timing wrappers | Sequence length, target density label (`010`/`020`/`030`), timing repetitions |
| `INSTALL` | `p2_sfa_bench.sh`, `p2_test_*.sh` | Custom OPP root, default `/root/p2_ascendc/install` |
| `CFGS` | `p2_op.sh ... test` | Comma-separated SFA regression cases |
| `TAU_DIR` | `p2_e2e_host.sh`, `p4_arm_host.sh` | Per-layer threshold table directory |
| `PHASE` | `p4_w2_host.sh` | `matrix`, `niah`, `exp`, `e2e`, or `all` |

## Notes on result paths

`results/` is not shipped. The paper's figure provenance in `paper/FIGURES_DATA_SOURCES.md` refers to internal archives from the authors' runs; the scripts above regenerate those measurements into new timestamped files. The 310B summaries are kept in `ascendc310b/experiments/` as small text files and are described in `ascendc310b/README.md`.
