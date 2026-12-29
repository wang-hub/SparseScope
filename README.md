# SparseScope

Artifact repository for the SparseScope paper on cost-model-driven sparse attention for NPUs that lack native sparse-attention support.

The repository contains the paper source, Ascend C operator sources for Ascend 310P (primary platform) and Ascend 310B (portability port), and the scripts needed to reproduce the measurements and evaluations in the paper.

## Repository layout

```text
SparseScope/
├── paper/                    # ACM sigplan paper source and built PDF
│   ├── main.tex
│   ├── main.pdf
│   ├── acmart.cls
│   ├── sections/             # Paper sections (inputs of main.tex)
│   ├── figures/              # TikZ/PGFPlots figure sources (unchanged originals)
│   └── FIGURES_DATA_SOURCES.md
├── ascendc/                  # Ascend 310P custom operators + host tests
│   ├── op_host/              # Tiling and operator registration
│   ├── op_kernel/            # Ascend C kernels
│   └── test/                 # aclnn test programs
├── ascendc310b/              # Ascend 310B Sparse Flash Attention port
│   ├── op_host/
│   ├── op_kernel/
│   ├── test/
│   ├── scripts/              # Board transport/build/run scripts + E1/E2/E5 helpers
│   ├── experiments/          # Small text/script summaries only (no raw tensors/bins)
│   ├── README.md             # 310B platform notes and verified target architectures
│   ├── BOUNDARY_310B.md      # Scope of claims supported by 310B
│   └── PLAN_实验计划.md
├── scripts/                  # 310P experiment drivers and analysis scripts
├── docs/
│   ├── ENVIRONMENT.md        # Verified hardware/software environment
│   ├── REPRODUCE.md          # Step-by-step reproduction guide
│   └── eval_task_matrix.md   # Evaluation task/metric matrix
└── .gitignore
```

The 310P and 310B source trees are isolated from each other. In the paper, 310P carries the end-to-end performance, quality, and selector results, while 310B contributes kernel-portability evidence and an independent cost-model refit.

## Key facts

- Primary platform: Ascend 310P1 on an Orange Pi AI Station, 10 AI cores, 96 GB LPDDR4X, CANN 8.5.0.
- Secondary platform: Ascend 310B, one AI core, CANN 8.0.RC1, used for kernel portability and cost-model refit.
- Models evaluated: Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, DeepSeek-R1-Distill-Llama-8B.
- Custom 310P operators: `BlockScoreSelect`, `BlockRerankSelect`, `CubeMm`, `SparseFlashAttn`.
- 310B operator: `SparseFlashAttention` (head dimension 128, block size 128).

The headline results are reported in the paper. See `paper/main.pdf` and `paper/FIGURES_DATA_SOURCES.md`.

## Environment and models

Start with `docs/ENVIRONMENT.md`. Board commands are run on the NPU host and dispatch work into the `mindie` container. The scripts assume the repository is placed at:

```text
/home/HwHiAiUser/sparse_attn_p0
```

and that models are mounted under `/models/`, for example:

```text
/models/Qwen2.5-7B-Instruct
/models/Qwen2.5-14B-Instruct
/models/DeepSeek-R1-Distill-Llama-8B
```

Some scripts written on the second host use the suffix `-hf` for the 7B directory. Create a symlink or override the `MODEL` environment variable for the local mount name.

Long-context evaluation data (RULER 16K, LongBench-v2, PG-19 PPL) is downloaded into `/root/p4_data` inside the container by:

```bash
bash scripts/b_prep_data.sh
```

Ensure that model and dataset licenses permit your use. Model weights and datasets are not included in this repository.

## Quick start

Full command sequences are in `docs/REPRODUCE.md`. A typical flow is:

```bash
# On the 310P board host, from the repository root
bash scripts/p0_env_check5.sh
bash scripts/mindie_stop.sh

# Cost-model microbenchmarks and calibration
bash scripts/p1_score.sh
bash scripts/p1_select.sh
bash scripts/p1_gather.sh
bash scripts/p1_compute.sh
python3 scripts/p1_analyze_score.py
python3 scripts/p1_analyze_select.py
python3 scripts/p1_analyze_gather.py
python3 scripts/p1_analyze_compute.py
python3 scripts/model_cost.py --fit
python3 scripts/model_fit_p2.py
python3 scripts/scan_breakeven.py

# Reference implementation self-test and 16K equivalence
SELF_TEST=1 bash scripts/p2_ref.sh
bash scripts/p2_ref.sh

# Sixteen-K real-model Q/K/V dump (Qwen2.5-7B)
bash scripts/p2_e2e_host.sh dump

# Build operator packages. Each package installs into the same custom OPP root,
# so build/test one operator at a time and keep track of which one is installed.
bash scripts/p2_ascendc.sh all
bash scripts/p2_op.sh BlockRerankSelect block_rerank_select all
bash scripts/p2_op.sh CubeMm cube_mm all
bash scripts/p2_op.sh SparseFlashAttn sparse_flash_attn all
CASE=7 bash scripts/p2_sfa_bench.sh

bash scripts/mindie_start.sh
```

See `scripts/README.md` for the role of each driver and the experiment-to-script map.

## 310B port

The 310B tree is self-contained under `ascendc310b/`. Its board connection settings are read from `~/.b310_board.json` or environment variables (`B310_HOST`, `B310_PORT`, `B310_USER`, `B310_PASSWORD`). No board address is stored in this repository.

Key entry points:

```bash
cd ascendc310b/scripts
python push_ascendc310b.py
python b310_ssh.py build80_bin.sh
python b310_ssh.py install80.sh
python b310_ssh.py run_cases.sh 0 1 2 3 4 5 6 7 31
python b310_ssh.py rep_multi.sh
```

The 310B build expects CANN 8.0.RC1 under `/usr/local/Ascend80` and the project at `/root/sfa/proj_ai_core-ascend310b1`. See `ascendc310b/README.md` for the hardware-semantics checklist and `ascendc310b/PLAN_实验计划.md` for E0-E5/E3/E4 stages.

## What is not included

Raw run outputs, generated binaries, model weights, datasets, and large intermediate tensors are intentionally omitted to keep the repository small and free of site-specific data. This includes `results/`, raw files under `experiments/` and `ascendc310b/experiments/`, compiled `.run`/`.so`/`.bin` files, and dumped `.npy` tensors. Paths mentioned in `paper/FIGURES_DATA_SOURCES.md` and the 310B experiment notes refer to those internal archives and are kept as provenance. The paper contains the reported values.

## Paper build

The paper uses the ACM `sigplan` class. The class file is vendored in `paper/`. From `paper/`:

```bash
pdflatex main.tex
pdflatex main.tex
```

or:

```bash
latexmk -pdf main.tex
```

`paper/main.pdf` is the built copy included for convenience. The bibliography is inline in `paper/main.tex`.
