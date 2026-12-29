# Scripts

This directory contains the host-side drivers, container-side helpers, and offline analysis scripts for the 310P experiments. Most `*_host.sh` and `p*.sh` scripts run on the 310P board host from `/home/HwHiAiUser/sparse_attn_p0` and dispatch work into the `mindie` container with `docker exec`. Python scripts copied into `/root/p2_src` or `/root/p3_src` run inside the container with `torch_npu` and the installed custom operators.

See `docs/ENVIRONMENT.md` for the container, model, and data paths and `docs/REPRODUCE.md` for complete command sequences. Raw outputs are written under `results/`, `/root/...` in the container, or the repository root and are not tracked.

## Folder layout

| Folder | Role | Key entries |
| --- | --- | --- |
| `common/` | Environment checks, MindIE control, shared model runner | `p0_env_check5.sh`, `p0_inventory.sh`, `mindie_stop.sh`, `mindie_start.sh`, `p3_model_run.py`, `p3_run.sh` |
| `cost_model/` | Primitive microbenchmarks, cost-model fitting, break-even, budget and sensitivity analysis | `p1_score.sh`, `p1_select.sh`, `p1_gather.sh`, `p1_compute.sh`, `bench_*.py`, `p1_analyze_*.py`, `model_cost.py`, `model_fit_p2.py`, `scan_breakeven.py`, `p2_anchor_*.py`, `p2_budget_alloc*`, `p4_bl_microbench.py`, `p4_cost_*.py` |
| `reference/` | Pure-PyTorch reference implementation and equivalence test | `p2_ref.sh`, `p2_ref_sparse_attn.py` |
| `calibration/` | Threshold calibration for two-stage selection | `p2_tau_calib.sh`, `p2_tau_calib.py`, `p3_tau_kmean.py`, `p2_tau_layerstat.py`, `p4_tau_host.sh` |
| `operators/` | 310P operator build/install/test wrappers, case generators, ctypes bindings | `p2_ascendc.sh`, `p2_op.sh`, `p2_op_inner.sh`, `p2_test_*.sh`, `p2_sfa_case.py`, `p2_sfa_bench.sh`, `p3_bss.py`, `p3_brs.py`, `p3_sfa.py` |
| `e2e/` | Real-model Q/K/V dump, two-stage selection, kernel evaluation, layer timing | `p2_e2e_host.sh`, `p2_e2e_dump.py`, `p2_e2e_eval.py`, `p2_e2e_gen.py`, `p2_e2e_run.sh`, `p2_e2e_merge.py`, `p2_e2e_report.py`, `p2_e2e_summary.py`, `p2_e2e_metrics_kd.py` |
| `speed/` | Online selector TTFT, TTFT decomposition, PFA fair comparison, cross-model speed, decode reuse and timing | `p0_3_online.sh`, `run_ttft_sfa.sh`, `p3_ttft_compose.py`, `p5_pfa_fair_host.sh`, `p5_host.sh`, `p5_full_b.sh`, `p3_decode_host.sh`, `run_decode_sparse.sh`, `p3_decode_report.py` |
| `quality/` | Accuracy harness, selectors, data preparation, attribution probes, selector microbenchmarks, sweeps, statistics | `b_prep_data.sh`, `p4_data_prep.py`, `p4_harness.py`, `p4_selectors.py`, `p4_w2_host.sh`, `p4_arm_host.sh`, `p4_w3_launch.sh`, `p4_stats.py`, `p4_sel_bench2.py`, `p3_g23_probe.py`, `sweep14b.sh`, `analyze_ext_eval.py`, `analyze_sweep*.py` |
| `cross_platform/` | E3 grid on 310P, cross-platform tables, 14B/8B endpoint NIAH sweeps | `e3_gen_grid.py`, `e3_p310_run.py`, `e3_table.py`, `e3_trend_table.py`, `e3_endpoint_bb.sh`, `e3_stage*_bb.sh`, `analyze_e3_endpoint.py` |

## Result-to-script map

Section, figure, and table numbers refer to the manuscript.

| Result | Entry scripts | Outputs |
| --- | --- | --- |
| Environment and model inventory (Sec. 5.1) | `common/p0_env_check5.sh`, `common/p0_inventory.sh` | Console report |
| Primitive costs: score, select, gather, compute (Sec. 3.1, Fig. 2, Fig. 4, Table 1) | `cost_model/p1_score.sh`, `p1_select.sh`, `p1_gather.sh`, `p1_compute.sh`, `p1_analyze_score.py`, `p1_analyze_select.py`, `p1_analyze_gather.py`, `p1_analyze_compute.py`, `p1_analyze_compute_bs.py`, `p1_verify_select.sh` | `results/p1/*.csv`, markdown tables |
| Independent tile/block split (Fig. 4, Fig. 5, Table 1) | `cost_model/p4_bl_microbench.py`, `analyze_bl_microbench.py` | `bl_microbench.json`, markdown table |
| 16K cost-model calibration and leave-out (Sec. 3.2, Fig. 5, Table 1) | `cost_model/model_cost.py --fit`, `p2_sweep_cube.sh` | `results/p1/constants_20261109.json`, report |
| Real-model per-layer cost decomposition (Fig. 5(b,c), Fig. 6) | `e2e/p2_e2e_host.sh`, `e2e/p2_e2e_merge.py`, `cost_model/model_fit_p2.py` | `results/p2/e2e/metrics_v2.json`, `results/p2/p2_blocked_constants_20261111.json` |
| Break-even density and profitability boundary (Sec. 3.3, Fig. 6) | `cost_model/scan_breakeven.py`, `p4_cost_sensitivity.py`, `p4_cost_joint.py` | `results/p1/breakeven_20261109.*`, `results/p4/cost_*` |
| Cross-length held-out validation (Table 6) | `e2e/p2_e2e_host.sh` at 8K/16K/32K, `cost_model/p2_anchor_report.py`, `p2_anchor_fit.py` | `anchor_report.json`, markdown table |
| Per-head budget allocation and budget controls (Table 5) | `cost_model/p2_budget_alloc.sh`, `p2_budget_alloc_report.py`, `quality/p2_scorevar.sh` | `results/budget_curves.json`, report |
| Reference implementation equivalence (Sec. 4) | `reference/p2_ref.sh` | `results/p2/p2_ref_*.json/.log` |
| Operator build, install, regression, determinism (Sec. 4.1-4.2) | `operators/p2_ascendc.sh`, `operators/p2_op.sh`, `operators/p2_test_*.sh`, `operators/p2_sfa_bench.sh`, `operators/p2_sfa_det.sh`, `operators/p2_sfa_v2val.sh`, `operators/p2_keepchk.sh` | Compile logs, numerical checks, timing |
| Threshold calibration (Sec. 4.1, Sec. 5.1) | `calibration/p2_tau_calib.sh`, `calibration/p3_tau_kmean.py`, `calibration/p4_tau_host.sh` | `results/p2/tau_*`, `/root/tau_calib`, `/root/tau_kseg8_*` |
| Real-model dump, selection, layer timing (Fig. 5, Fig. 8, Table 6 inputs) | `e2e/p2_e2e_host.sh dump|select|fa`, `e2e/p2_e2e_metrics_kd.py`, `e2e/p2_e2e_report.py` | `/root/p2_e2e/L*`, merged metrics JSON |
| Dense prefill fit and TTFT decomposition (Fig. 3) | `cost_model/p0_fit_prefill.py`, `speed/p3_mask_cost.sh`, `speed/p3_ttft_compose.py`, `speed/p0_3_ttft_online.py` | `results/baseline_*.csv`, TTFT JSON/markdown |
| Online selector TTFT and prefill speedup (Sec. 5.2, Fig. 8) | `speed/p0_3_online.sh`, `speed/run_ttft_sfa.sh`, `speed/ttft_sfa_inner.sh` | `/root/p3/online_ttft_*.json`, `results/p3/*` |
| Four-arm fair PFA comparison (Fig. 2, Sec. 2-3) | `speed/p5_pfa_fair_host.sh`, `speed/p5_pfa_fair_compare.py`, `speed/analyze_pfa_fair.py` | `/root/p5_pfa_fair.json`, `results/p4/PFA_fair_comparison.md` |
| Cross-model TTFT transfer (Sec. 5.6, Fig. 13) | `speed/p5_host.sh`, `speed/p5_full_b.sh`, `speed/p5_14b_ttft.sh`, `speed/p5_report.py` | `/root/p5_speed/*.json`, markdown table |
| NIAH and extended-task quality (Fig. 9, Fig. 12, Table 2, Table 3, Table 4) | `quality/b_prep_data.sh`, `quality/p4_harness.py`, `quality/p4_selectors.py`, `quality/p4_w2_host.sh`, `quality/p4_arm_host.sh`, `quality/p4_w3_launch.sh`, `quality/p4_stats.py` | JSONL results, statistical tables, reports |
| Loss attribution and block controls (Fig. 10, Table 5) | `quality/p3_g23_probe.py`, `quality/p3_g23_blk_ctrl.sh`, `quality/p3_g23_criterion.py`, `quality/p3_needle_recall.py`, `quality/p3_selvar_recall.py`, `quality/p3_twostage_scan.py` | Probe JSON/logs, attribution tables |
| Density sweeps and joint feasibility (Fig. 9, Fig. 11, Table 4) | `quality/sweep14b.sh`, `quality/analyze_sweep.py`, `quality/analyze_sweep14b_detail.py`, `quality/p4_trivial_host.sh` | Per-density sweep JSON, report tables |
| Selector cost and porting fidelity (Sec. 5.8, Fig. 15) | `quality/p4_bench_host.sh`, `quality/p4_bench2_host.sh`, `quality/p4_sel_bench.py`, `quality/p4_sel_bench2.py`, `quality/p4_sel_fidelity.sh` | `results/p4_bench2/sel_bench2_*.json`, timing tables |
| Decode static reuse and latency (Sec. 5.7, Fig. 14) | `speed/p3_decode_host.sh`, `speed/p3_decode_reuse.py`, `speed/p3_decode_reuse_run.sh`, `speed/p3_decode_report.py`, `speed/run_decode_sparse.sh`, `speed/p3_decode_sparse.py` | `decode_reuse_16k_*.json`, `decode_sparse_L*.json` |
| Cross-platform grid and transfer endpoints (Sec. 5.6) | `cross_platform/e3_gen_grid.py`, `e3_p310_run.py`, `e3_table.py`, `e3_trend_table.py`, `e3_endpoint_bb.sh`, `analyze_e3_endpoint.py` | `e3_trend.csv`, cross-platform and endpoint tables |

## Execution conventions

- Stop MindIE before any NPU run: `bash scripts/common/mindie_stop.sh`. Start it again with `bash scripts/common/mindie_start.sh` only after experiments finish.
- The custom operator installation in `/root/p2_ascendc/install` holds one operator at a time. `p2_op.sh` and `p2_ascendc.sh` switch it as needed. The online TTFT experiment uses three separate roots, `install_bss`, `install`, and `install_sfa`.
- Run one long-context process at a time and allow a cooldown between arms. The P4/P5 wrappers already launch separate processes per arm.
- On a clean container, `scripts/operators/p2_op_inner.sh` expects an `msopgen` skeleton at `/root/ascendc_test/AddCustom`. Override `TPL` or create the skeleton for your CANN version.
- Scripts that read `/models/Qwen2.5-7B-Instruct-hf` only reflect a directory naming difference on the second board host. Symlink it or override `MODEL`.
- Host wrappers copy only the needed container-side files flat into `/root/p2_src` or `/root/p3_src`. Edit the copy lists in the wrapper if you add a dependency.
- Offline analysis scripts (for example `p1_analyze_*.py`, `p4_cost_*.py`, `p4_stats.py`, `e3_*_table.py`, `refit_b310.py`) run on plain CPU Python with NumPy.

## Common environment overrides

| Variable | Used by | Meaning |
| --- | --- | --- |
| `ROOT` | `run_ttft_sfa.sh`, `run_decode_sparse.sh`, `p4_trivial_host.sh` | Repository root on the board host, default `/home/HwHiAiUser/sparse_attn_p0` |
| `MODEL` | `p4_arm_host.sh`, `p4_tau_host.sh`, `p4_trivial_host.sh`, `p4_reg_host.sh` | Model directory inside the container |
| `L`, `DENS`, `ITERS`, `WARMUP` | Most timing wrappers | Sequence length, target density label (`010`/`020`/`030`), timing repetitions |
| `MODE` | `p1_select.sh` | `cpu` or `npu` selection benchmark |
| `TAG` | `p1_compute.sh`, `run_ttft_sfa.sh`, `run_decode_sparse.sh` | Output file tag |
| `BS` | `p1_compute.sh` | Non-empty selects the block-granularity scan (`pfa_gathered_bs` rows) |
| `ONLY_PFA` | `p1_compute.sh` | `1` runs only the fused PFA path (used for the H=28 / 16K points) |
| `INSTALL` | `p2_sfa_bench.sh`, `p2_test_*.sh` | Custom OPP root, default `/root/p2_ascendc/install` |
| `CFGS` | `p2_op.sh ... test` | Comma-separated SFA regression cases |
| `TAU_DIR` | `p2_e2e_host.sh`, `p4_arm_host.sh` | Per-layer threshold table directory |
| `PHASE` | `p4_w2_host.sh` | `matrix`, `niah`, `exp`, `e2e`, or `all` |

## Output conventions

`results/` is not shipped. Scripts regenerate measurements into timestamped files, and some offline analysis scripts read fixed filenames under `results/` or explicit input paths. `docs/REPRODUCE.md` documents the required file layout and rename steps after each board run.
