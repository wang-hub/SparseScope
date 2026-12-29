"""P1.6 成本模型：用 P1.2–P1.5 实测常数预测块稀疏 attention 的开销。

口径：scripts/metrics_schema.md v1.4。纯离线，不依赖 torch/NPU。

四段模型（单位 µs）：
  T_score   = s0 + L·h_kv·d·2 / BW_score
  T_select  = sel0 + M·n_blk·sel_k          M = n_qblk·H_q（整层批量，禁止 per-head）
  T_gather  = g0 + 2·s·L·h_kv·d·2 / BW_gather
  T_compute = f · (c_h·H_q + 4·L·(s·L)·H_q·d / TFLOPS_ref)

  f = 1.0   → PFA 参考口径（非因果，对得上 P1.5 原始数据）
  f = 0.477 → 生产口径（因果 0.5 × kernel 0.954，对得上 P0 二次项）

用法：
  python model_cost.py --fit                       # 标定 + 留出验证 + 生成 constants json
  python model_cost.py --predict --L 16384 --s 0.3
  python model_cost.py --grid                      # L × s 扫描（P1.7 的输入）
"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P1 = ROOT / "results" / "p1"

# ---- 模型维度（Qwen2.5-7B：28 query head / 4 KV head / d=128） ----
H_Q, H_KV, D = 28, 4, 128
BQ = 128          # q 块
B = 64            # KV 块（块稀疏粒度）
N_LAYERS = 28

# ---- P0 基线（05_P0 报告 §3.1，n 为实际 token 数） ----
P0_C = 0.0971          # s
P0_A = 3.750e-4        # s/token
P0_B = 2.267e-8        # s/token^2

# ---- 标定常数（由 calibrate() 覆盖） ----
CONST = {
    "launch_vector_us": 75.5,     # P1.2 null
    "bw_score_gbps": 204.0,       # P1.2 64K 稳态
    "launch_gather_us": 10.0,     # P1.4 拟合截距
    "bw_gather_gbps": 87.8,       # P1.4 读侧
    "select_mask_us": 57.0,       # P1.3 bool mask 单次发射
    "sel_topk_c_us": 165.0,       # P1.3 批量 top-k 截距
    "sel_topk_ns_per_blk": 0.4,   # P1.3 批量 top-k 斜率
    "sel_cpu_c_us": 224.0,        # P1.3 host roundtrip
    "sel_cpu_ns_per_blk": 40.0,   # P1.3 NumPy argpartition
    "tflops_ref": 8.5,            # P1.5 非因果边际算力
    "c_h_ms_per_head": 0.0857,    # P1.5 H=28 截距 / 28
    "f_causal": 0.5,
    "f_kernel": 0.954,            # PFA vs 生产 kernel（16384 token 同口径）
    "f_prod": 0.477,
    # ---- P2 逐块实现（EXP-20261110-05 / 2026-11-11 重标定，见 model_fit_p2.py）----
    "p2_n_core": 10,              # 310P AI Core 数（实测 blockDim）
    "p2_a_tile_us": 35.61,        # 每 tile 固定成本（Q 装载 + acc 初始化 + epilogue）
    "p2_b_blk_us": 37.11,         # 每个选中块成本（串行 Cube→softmax→Cast/NZ→L1→L0A→Cube）
}


def load(name):
    for path in (P1 / name, ROOT / "results" / name):
        if path.exists():
            with open(path, encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))
    raise FileNotFoundError(name)


def fnum(r, k, default=-1.0):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return default


# ---------------------------------------------------------------- 四段

def score_us(L, fused=False, h_kv=H_KV, d=D, dtype_bytes=2):
    c = CONST
    launch = 0.0 if fused else c["launch_vector_us"]
    return launch + L * h_kv * d * dtype_bytes / (c["bw_score_gbps"] * 1e3)


def select_us(L, method="mask", fused=False, h_q=H_Q):
    c = CONST
    if fused or method == "mask_fused":
        return 0.0
    if method == "mask":
        return c["select_mask_us"]
    M = math.ceil(L / BQ) * h_q
    n_blk = math.ceil(L / B)
    if method == "topk":
        return c["sel_topk_c_us"] + M * n_blk * c["sel_topk_ns_per_blk"] * 1e-3
    if method == "cpu":
        return c["sel_cpu_c_us"] + M * n_blk * c["sel_cpu_ns_per_blk"] * 1e-3
    raise ValueError(method)


def gather_us(L, s, fused=False, h_kv=H_KV, d=D, dtype_bytes=2):
    c = CONST
    if fused:
        return 0.0
    nbytes = 2 * s * L * h_kv * d * dtype_bytes
    return c["launch_gather_us"] + nbytes / (c["bw_gather_gbps"] * 1e3)


def compute_us(L, s, h_q=H_Q, d=D, prod=True):
    c = CONST
    flops = 4.0 * L * (s * L) * h_q * d
    t = c["c_h_ms_per_head"] * 1e3 * h_q + flops / (c["tflops_ref"] * 1e12) * 1e6
    return t * (c["f_prod"] if prod else 1.0)


def compute_us_blocked(L, s, h_q=H_Q, n_core=None):
    """P2 逐块实现的 compute：成本由选中块数主导，而不是 FLOPs。

    T = a·(H_q·n_qblk/n_core) + b·(H_q·n_qblk·(n_qblk+1)/2·s/n_core)
    常数由 16K × 7 层 × 3 档实测标定（留出最大误差 17.0%，见 model_fit_p2.py）。
    """
    c = CONST
    n_core = n_core or c["p2_n_core"]
    nb = math.ceil(L / BQ)
    n_tile = h_q * nb / n_core
    n_blk = h_q * nb * (nb + 1) / 2.0 * s / n_core
    return c["p2_a_tile_us"] * n_tile + c["p2_b_blk_us"] * n_blk


def attn_layer_us(L, s, method="mask", fused=True, prod=True, impl="pfa"):
    compute = (compute_us_blocked(L, s) if impl == "blocked"
               else compute_us(L, s, prod=prod))
    return (score_us(L, fused=fused)
            + select_us(L, method=method, fused=fused)
            + gather_us(L, s, fused=fused)
            + compute)


def dense_ref_us(L):
    """P0 二次项 = 全模型 attention 时间（28 层）。"""
    return P0_B * L * L * 1e6


def ttft_dense_us(L):
    return (P0_C + P0_A * L + P0_B * L * L) * 1e6


def ttft_sparse_us(L, s, method="mask", fused=True, prod=True):
    attn = N_LAYERS * attn_layer_us(L, s, method, fused, prod)
    return ttft_dense_us(L) - dense_ref_us(L) + attn


def speedup(L, s, method="mask", fused=True):
    """attention 加速 = 稠密 compute（不含打分/选择/搬运）/ 稀疏四段合计。"""
    return compute_us(L, 1.0) / attn_layer_us(L, s, method, fused)


def breakeven_s(L, method="mask", fused=True):
    """使 T_sparse = T_dense 的密度；>1 表示无 break-even，<0 表示恒赢。"""
    o = score_us(L, fused) + select_us(L, method, fused) + gather_us(L, 0.0, fused)
    k = compute_us(L, 1.0) - compute_us(L, 0.0)
    return (dense_ref_us(L) / N_LAYERS - o - compute_us(L, 0.0)) / k


def s_needed(L, target, method="mask", fused=True):
    """达到目标 TTFT 加速所需的密度；返回 None 表示该目标不可达。"""
    o = score_us(L, fused) + select_us(L, method, fused) + gather_us(L, 0.0, fused)
    k = compute_us(L, 1.0) - compute_us(L, 0.0)
    td = ttft_dense_us(L)
    need = td / target - (td - dense_ref_us(L)) - N_LAYERS * (o + compute_us(L, 0.0))
    if need < 0:      # 连 s=0 都到不了目标：受非 attention 部分限制
        return None
    s = need / (N_LAYERS * k)
    if s > 1.0:
        return None
    return s


# ---------------------------------------------------------------- 标定

def _lstsq(A, b):
    import numpy as np
    x, *_ = np.linalg.lstsq(np.array(A, dtype=float),
                            np.array(b, dtype=float), rcond=None)
    return [float(v) for v in x]


def calibrate():
    """用 P1.2–P1.5 的原始 CSV 重新标定常数，返回标定摘要。"""
    c = CONST
    notes = {}

    # score：P1.2 64K 稳态（单趟 meanpool/amax），发射地板取同文件 null
    sc = load("score_20261108_173921.csv")
    null = next(r for r in sc if r["variant"] == "null")
    c["launch_vector_us"] = fnum(null, "t_us")
    rows = [r for r in sc if r["variant"] in ("meanpool", "amax_only")
            and fnum(r, "L") == 65536]
    bws = [fnum(r, "logical_bytes") / ((fnum(r, "t_us") - c["launch_vector_us"]) * 1e-6) / 1e9
           for r in rows]
    c["bw_score_gbps"] = sum(bws) / len(bws)
    notes["score"] = {"rows": len(rows), "bw_min": min(bws), "bw_max": max(bws)}

    # select：P1.3 NPU 批量 top-k（M=128/512），mask 取中位数
    sel = load("select_npu_20261109_111549.csv")
    tk = [r for r in sel if r["variant"] == "npu_topk_sorted"
          and fnum(r, "batch") in (128.0, 512.0)]
    x = _lstsq([[1.0, fnum(r, "batch") * fnum(r, "n_blocks") * 1e-3] for r in tk],
               [fnum(r, "t_us") for r in tk])
    c["sel_topk_c_us"], c["sel_topk_ns_per_blk"] = x[0], x[1]
    masks = [fnum(r, "t_us") for r in sel if r["variant"] == "npu_thresh_mask"]
    masks.sort()
    c["select_mask_us"] = masks[len(masks) // 2]
    notes["select"] = {"topk_rows": len(tk), "mask_rows": len(masks)}

    # gather：P1.4 块级 gather，16/32 MB 两点
    ga = load("gather_20261108_164621.csv")
    gr = [r for r in ga if r["variant"] == "block_gather"
          and fnum(r, "logical_bytes") >= 16 * 1024 * 1024]
    x = _lstsq([[1.0, fnum(r, "logical_bytes")] for r in gr],
               [fnum(r, "t_us") for r in gr])
    c["launch_gather_us"] = x[0]
    c["bw_gather_gbps"] = 1.0 / (x[1] * 1e3)
    notes["gather"] = {"rows": len(gr)}

    # compute：生产常数只用 H=28、16K 的 4 个点拟合（t = c_h·H + flops/TFLOPS）
    comp = load("compute_20261109_113158.csv") + load("compute_20261109_115024.csv")
    pts, p28 = [], []
    for r in comp:
        if r["variant"] not in ("pfa_gathered", "pfa_gqa28"):
            continue
        if fnum(r, "t_us") <= 1.5 * fnum(r, "t_null_us"):
            continue
        p = {"H": fnum(r, "n_heads"), "L": int(fnum(r, "L")),
             "s": fnum(r, "density"), "flops": fnum(r, "flops"),
             "t_us": fnum(r, "t_us"), "note": r["note"]}
        pts.append(p)
        if p["H"] == H_Q and p["L"] == 16384:
            p28.append(p)
    x = _lstsq([[p["H"], p["flops"] * 1e-12] for p in p28], [p["t_us"] for p in p28])
    c["c_h_ms_per_head"] = x[0] / 1e3
    c["tflops_ref"] = 1e6 / x[1]
    notes["compute"] = {"rows": len(pts), "h28_rows": len(p28)}

    # 生产因子：P0 二次项 / 非因果参考，在 16384 token 同口径下取比值
    ref = compute_us(16384, 1.0, prod=False)
    c["f_prod"] = dense_ref_us(16384) / (N_LAYERS * ref)
    c["f_kernel"] = c["f_prod"] / c["f_causal"]
    return notes, pts


# ---------------------------------------------------------------- 验证

def _err(pred, meas):
    return abs(pred - meas) / meas


def validate(pts, holdout=0.2):
    """按 (H,L,s) 排序后等间隔留出 ~20% 配置，训练集拟合 2 参数。"""
    pts = sorted(pts, key=lambda p: (p["H"], p["L"], p["s"]))
    # 同一 (H,L,s) 只保留一条（两次运行重复测量）
    uniq, seen = [], set()
    for p in pts:
        key = (p["H"], p["L"], round(p["s"], 4))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    stride = max(2, round(1 / holdout))
    test = [p for i, p in enumerate(uniq) if i % stride == stride - 1]
    train = [p for i, p in enumerate(uniq) if i % stride != stride - 1]

    x = _lstsq([[p["H"], p["flops"] * 1e-12] for p in train], [p["t_us"] for p in train])
    rows = []
    for p in test:
        pred = x[0] * p["H"] + x[1] * p["flops"] * 1e-12
        rows.append({"H": p["H"], "L": p["L"], "s": p["s"], "meas": p["t_us"],
                     "pred": pred, "err": _err(pred, p["t_us"])})
    mape = sum(r["err"] for r in rows) / len(rows)
    return {"train": len(train), "test": rows, "mape": mape,
            "max_err": max(r["err"] for r in rows),
            "c_h_ms_per_head": x[0] / 1e3, "tflops": 1e6 / x[1]}


def validate_score():
    """64K 稳态标定，32K 作留出（含缓存乐观，预期误差 8–15%）。"""
    sc64 = load("score_20261108_173921.csv")
    sc32 = load("score_20261108_173504.csv")
    rows = [r for r in sc32 if r["variant"] in ("meanpool", "amax_only")]
    out = []
    for r in rows:
        pred = score_us(fnum(r, "L"))
        out.append({"L": int(fnum(r, "L")), "variant": r["variant"],
                    "B": int(fnum(r, "block_size")), "meas": fnum(r, "t_us"),
                    "pred": pred, "err": _err(pred, fnum(r, "t_us"))})
    return {"rows": out, "mape": sum(o["err"] for o in out) / len(out),
            "max_err": max(o["err"] for o in out), "n64": len(sc64)}


def validate_select():
    """M=128/512 标定，M=1 作留出（逐次调用）。用行内实测 M，不重算生产形状。"""
    sel = load("select_npu_20261109_111549.csv")
    tk = [r for r in sel if r["variant"] == "npu_topk_sorted"]
    train = [r for r in tk if fnum(r, "batch") in (128.0, 512.0)]
    test = [r for r in tk if fnum(r, "batch") == 1.0]
    x = _lstsq([[1.0, fnum(r, "batch") * fnum(r, "n_blocks") * 1e-3] for r in train],
               [fnum(r, "t_us") for r in train])
    out = []
    for r in test:
        pred = x[0] + x[1] * fnum(r, "batch") * fnum(r, "n_blocks") * 1e-3
        out.append({"n_blk": int(fnum(r, "n_blocks")), "meas": fnum(r, "t_us"),
                    "pred": pred, "err": _err(pred, fnum(r, "t_us"))})
    return {"rows": out, "mape": sum(o["err"] for o in out) / len(out),
            "max_err": max(o["err"] for o in out),
            "c_us": x[0], "ns_per_blk": x[1]}


def validate_gather():
    """B=64/256 标定，B=128 作留出。"""
    ga = load("gather_20261108_164621.csv")
    gr = [r for r in ga if r["variant"] == "block_gather"
          and fnum(r, "logical_bytes") >= 16 * 1024 * 1024]
    train = [r for r in gr if int(fnum(r, "block_size")) in (64, 256)]
    test = [r for r in gr if int(fnum(r, "block_size")) == 128]
    x = _lstsq([[1.0, fnum(r, "logical_bytes")] for r in train],
               [fnum(r, "t_us") for r in train])
    out = []
    for r in test:
        pred = x[0] + x[1] * fnum(r, "logical_bytes")
        out.append({"MB": fnum(r, "logical_bytes") / 2**20, "meas": fnum(r, "t_us"),
                    "pred": pred, "err": _err(pred, fnum(r, "t_us"))})
    return {"rows": out, "mape": sum(o["err"] for o in out) / len(out),
            "max_err": max(o["err"] for o in out)}


# ---------------------------------------------------------------- 输出

def pct(x):
    return "%.1f%%" % (x * 100)


def report(notes, pts, cv, vs, vsel, vg):
    print("# P1.6 成本模型标定与验证\n")
    print("## 1. 标定常数（来自 P1.2–P1.5 原始 CSV）\n")
    print("| 常数 | 值 | 来源 |")
    print("|---|---|---|")
    print("| 发射地板（Vector） | %.1f µs | P1.2 null |" % CONST["launch_vector_us"])
    print("| 打分稳态读带宽 | %.1f GB/s | P1.2 64K（%d 行均值） |"
          % (CONST["bw_score_gbps"], notes["score"]["rows"]))
    print("| 选择 mask（单次发射） | %.1f µs | P1.3 中位数 |" % CONST["select_mask_us"])
    print("| 选择 top-k 截距 | %.1f µs | P1.3 批量拟合（%d 行） |"
          % (CONST["sel_topk_c_us"], notes["select"]["topk_rows"]))
    print("| 选择 top-k 斜率 | %.2f ns/(向量·块) | P1.3 批量拟合 |"
          % CONST["sel_topk_ns_per_blk"])
    print("| 搬运截距 | %.1f µs | P1.4 两点拟合（%d 行） |"
          % (CONST["launch_gather_us"], notes["gather"]["rows"]))
    print("| 搬运读侧带宽 | %.1f GB/s | P1.4 |" % CONST["bw_gather_gbps"])
    print("| 参考算力（非因果） | %.2f TFLOPS | P1.5 拟合（H=28/16K 的 %d 行） |"
          % (CONST["tflops_ref"], notes["compute"]["h28_rows"]))
    print("| PFA 截距 | %.3f ms/head | P1.5 拟合 |" % CONST["c_h_ms_per_head"])
    print("| 生产因子 f | %.3f | P0 二次项 / 非因果参考 @16384 |" % CONST["f_prod"])
    print("|   ├ 因果 | %.2f | 下三角 |" % CONST["f_causal"])
    print("|   └ kernel 差 | %.3f | PFA / 生产，同 token 口径 |" % CONST["f_kernel"])
    print()

    print("## 2. 留出验证（20% 配置不参与拟合）\n")
    print("| 段 | 训练/标定点 | 留出点 | MAPE | 最大误差 | 判定 |")
    print("|---|---|---|---|---|---|")
    for name, v, ntrain in (("compute", cv, cv["train"]),
                            ("score", vs, 6), ("select", vsel, 6), ("gather", vg, 4)):
        rows = v.get("rows", v.get("test", []))
        ok = "PASS" if v["max_err"] < 0.20 else "FAIL"
        print("| %s | %d | %d | %s | %s | %s |"
              % (name, ntrain, len(rows), pct(v["mape"]), pct(v["max_err"]), ok))
    print()
    print("### 2.1 compute 留出明细（P1.5 融合路径）\n")
    print("| H | L | s | 实测 (µs) | 预测 (µs) | 误差 |")
    print("|---|---|---|---|---|---|")
    for r in cv["test"]:
        print("| %d | %d | %.3f | %.1f | %.1f | %s |"
              % (r["H"], r["L"], r["s"], r["meas"], r["pred"], pct(r["err"])))
    print()
    print("### 2.2 score 留出明细（32K，含缓存乐观）\n")
    print("| L | 变体 | B | 实测 (µs) | 预测 (µs) | 误差 |")
    print("|---|---|---|---|---|---|")
    for r in vs["rows"]:
        print("| %d | %s | %d | %.1f | %.1f | %s |"
              % (r["L"], r["variant"], r["B"], r["meas"], r["pred"], pct(r["err"])))
    print()
    print("### 2.3 select 留出明细（M=1，逐次调用）\n")
    print("| n_blk | 实测 (µs) | 预测 (µs) | 误差 |")
    print("|---|---|---|---|")
    for r in vsel["rows"]:
        print("| %d | %.1f | %.1f | %s |" % (r["n_blk"], r["meas"], r["pred"], pct(r["err"])))
    print()
    print("### 2.4 gather 留出明细（B=128）\n")
    print("| 搬运量 (MB) | 实测 (µs) | 预测 (µs) | 误差 |")
    print("|---|---|---|---|")
    for r in vg["rows"]:
        print("| %.0f | %.1f | %.1f | %s |" % (r["MB"], r["meas"], r["pred"], pct(r["err"])))
    print()

    print("## 3. 与 P0 基线的互校（生产口径，L 为实际 token 数）\n")
    print("| L | P0 二次项/层 (ms) | 模型 compute/层 (ms) | 误差 |")
    print("|---|---|---|---|")
    for L in (4096, 8192, 16384, 32768):
        p0 = dense_ref_us(L) / N_LAYERS / 1e3
        m = compute_us(L, 1.0) / 1e3
        print("| %d | %.1f | %.1f | %s |" % (L, p0, m, pct(_err(m, p0))))
    print()

    print("## 4. 端到端预测（28 层，L 为实际 token 数）\n")
    print("| L | s | 方法 | 每层 (ms) | attention 加速 | TTFT (s) | TTFT 加速 |")
    print("|---|---|---|---|---|---|---|")
    for L in (16384, 32768):
        td = ttft_dense_us(L) / 1e6
        for s in (0.1, 0.3, 0.5, 1.0):
            ts = ttft_sparse_us(L, s) / 1e6
            print("| %d | %.1f | 融合+mask | %.1f | %.2f× | %.2f | %.2f× |"
                  % (L, s, attn_layer_us(L, s) / 1e3, speedup(L, s), ts, td / ts))
    print()
    print("> P0 的 11.35 s TTFT 对应 15491 个实际 token；本表 L 为 token 数，")
    print("> 故 L=16384 的 dense TTFT 是外推值 12.33 s，两者不可直接相减。\n")

    print("## 5. 达到目标 TTFT 加速所需的密度（融合+mask，生产口径）\n")
    print("| L | 1.3× | 1.5× | 2.0× | 3.0× |")
    print("|---|---|---|---|---|")
    for L in (8192, 16384, 32768):
        cells = []
        for t in (1.3, 1.5, 2.0, 3.0):
            s = s_needed(L, t)
            cells.append("—" if s is None else "%.2f" % s)
        print("| %d | %s |" % (L, " | ".join(cells)))
    print()
    print("> 16K 的物理上限约 1.92×（P0：二次项占 47.9%），3.0× 不可达；")
    print("> 32K 二次项占 65.7%，理论上限约 2.9×，同样达不到 3.0×。\n")


def dump_constants(cv, vs, vsel, vg, notes):
    out = {
        "schema_version": "p1.4",
        "generated": "2026-11-09",
        "exp_id": "EXP-20261109-08",
        "dim": {"H_q": H_Q, "H_kv": H_KV, "d": D, "Bq": BQ, "B": B, "n_layers": N_LAYERS},
        "constants": CONST,
        "p0": {"c": P0_C, "a": P0_A, "b": P0_B},
        "calibration_rows": notes,
        "validation": {
            "compute": {"mape": cv["mape"], "max_err": cv["max_err"],
                        "train": cv["train"], "test": cv["test"]},
            "score": {"mape": vs["mape"], "max_err": vs["max_err"]},
            "select": {"mape": vsel["mape"], "max_err": vsel["max_err"]},
            "gather": {"mape": vg["mape"], "max_err": vg["max_err"]},
        },
    }
    path = P1 / "constants_20261109.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("constants -> %s" % path)


def validate_p2():
    """用 EXP-20261110-05 的 21 个实测点检查 G2 第 4 条（模型误差 < 25%）。"""
    path = ROOT / "results" / "p2" / "e2e" / "EXP05" / "metrics_v2.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for layer, e in data.items():
        for tag, m in e["metrics"].items():
            ms = e["bench_ms"].get(tag)
            if ms is None:
                continue
            meas = ms * 1e3
            pred = attn_layer_us(16384, m["density_global"], impl="blocked")
            rows.append({"layer": int(layer), "tag": tag, "s": m["density_global"],
                         "meas": meas, "pred": pred, "err": abs(pred - meas) / meas})
    rows.sort(key=lambda r: (r["layer"], r["tag"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--check-p2", action="store_true")
    ap.add_argument("--impl", choices=("pfa", "blocked"), default="pfa")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--s", type=float, default=0.3)
    args = ap.parse_args()

    if args.check_p2:
        rows = validate_p2()
        if rows is None:
            print("missing results/p2/e2e/EXP05/metrics_v2.json")
            return 1
        print("| 层 | 档 | 密度 | 实测 (ms) | 预测 (ms) | 误差 |")
        print("|---:|---|---:|---:|---:|---:|")
        for r in rows:
            print("| %d | %s | %.4f | %.2f | %.2f | %.1f%% |"
                  % (r["layer"], r["tag"], r["s"], r["meas"] / 1e3,
                     r["pred"] / 1e3, r["err"] * 100))
        mx = max(r["err"] for r in rows)
        mape = sum(r["err"] for r in rows) / len(rows)
        print("\nMAPE %.1f%%，最大误差 %.1f%% → %s（G2 第 4 条阈值 25%%）"
              % (mape * 100, mx * 100, "PASS" if mx < 0.25 else "FAIL"))
        return 0

    if args.predict:
        print("L=%d s=%.3f impl=%s" % (args.L, args.s, args.impl))
        print("  score   %8.1f µs" % score_us(args.L))
        print("  select  %8.1f µs" % select_us(args.L, "mask"))
        print("  gather  %8.1f µs" % gather_us(args.L, args.s))
        if args.impl == "blocked":
            print("  compute %8.1f µs (逐块实现)" % compute_us_blocked(args.L, args.s))
        else:
            print("  compute %8.1f µs (生产)" % compute_us(args.L, args.s))
        print("  每层    %8.1f ms" % (attn_layer_us(args.L, args.s, impl=args.impl) / 1e3))
        print("  TTFT    %8.2f s  (dense %.2f s, %.2f×)"
              % (ttft_sparse_us(args.L, args.s) / 1e6,
                 ttft_dense_us(args.L) / 1e6, speedup(args.L, args.s)))
        return 0

    if args.grid:
        print("| L | s | 每层 (ms) | attn 加速 | TTFT 加速 | s* |")
        print("|---|---|---|---|---|---|")
        for L in (4096, 8192, 16384, 32768):
            for s in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
                td = ttft_dense_us(L)
                ts = ttft_sparse_us(L, s)
                print("| %d | %.2f | %.1f | %.2f× | %.2f× | %.2f |"
                      % (L, s, attn_layer_us(L, s) / 1e3, speedup(L, s),
                         td / ts, breakeven_s(L)))
        return 0

    notes, pts = calibrate()
    cv = validate(pts)
    vs = validate_score()
    vsel = validate_select()
    vg = validate_gather()
    report(notes, pts, cv, vs, vsel, vg)
    dump_constants(cv, vs, vsel, vg, notes)


if __name__ == "__main__":
    main()
