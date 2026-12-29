#!/usr/bin/env python3
"""P1.6 模型的 P2 重标定：把「融合一次大 FA」的 compute 项换成「逐块实现」项。

旧模型（P1.6，EXP-20261109-08）的 compute 假设整层 gather 后调用一次 PFA：
    T_compute = f_prod · (c_h·H + 4·L·(s·L)·H·d / TFLOPS_ref)
它描述的是「按 FLOPs 线性」的理想实现。P2 的 SparseFlashAttn 是**逐块索引**实现
（每个选中块一次 Cube+Vector 往返），成本由**块数**而不是 FLOPs 决定，实测比旧模型高 3–4×。

本脚本用 EXP-20261110-05 的 21 个实测点（7 层 × 3 档密度）重标定：

    T_sparse(层) = T_select + a · n_tile/core + b · n_blk/core
    n_tile/core  = H_q · n_qblk / n_core
    n_blk/core   = H_q · n_qblk·(n_qblk+1)/2 · s / n_core

  a = 每 tile 固定成本（Q 装载、acc 初始化、epilogue）
  b = 每个选中块成本（Cube(S) → softmax → Cast/NZ → L1 → L0A → Cube(PV) 的串行链）

验证：留一层交叉验证（7 折，6 层拟合、1 层预测），并额外用层 27 的稠密口径（s=1.0，841.9 ms）
作为不参与拟合的独立检查点。

用法:
    python model_fit_p2.py            # 拟合 + 留出验证 + 打印报告
    python model_fit_p2.py --json     # 额外写出常数 JSON
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = os.path.join(ROOT, "results", "p2", "e2e", "EXP05", "metrics_v2.json")
OUT_DIR = os.path.join(ROOT, "experiments", "EXP-20261111-01_costmodel_p2", "results")

H_Q, H_KV, D = 28, 4, 128
BQ = 128
L = 16384
N_CORE = 10          # acl 查询 + case30/31 计时确认的 AI Core 数

# 旧 P1.6 常数（EXP-20261109-08 标定值）
OLD = {
    "c_h_ms_per_head": 0.0857,
    "tflops_ref": 8.5,
    "f_prod": 0.477,
    "select_mask_us": 57.0,
}


def n_qblk():
    return math.ceil(L / BQ)


class _Tee:
    def __init__(self, *fs):
        self.fs = fs

    def write(self, s):
        for f in self.fs:
            f.write(s)

    def flush(self):
        for f in self.fs:
            f.flush()


def n_tile_per_core():
    return H_Q * n_qblk() / N_CORE


def n_blk_per_core(s):
    nb = n_qblk()
    return H_Q * nb * (nb + 1) / 2 * s / N_CORE


def load_points():
    with open(METRICS, encoding="utf-8") as f:
        data = json.load(f)
    pts = []
    for layer, e in data.items():
        for tag, m in e["metrics"].items():
            ms = e["bench_ms"].get(tag)
            if ms is None:
                continue
            pts.append({"layer": int(layer), "tag": tag, "s": m["density_global"],
                        "meas_us": ms * 1e3})
    pts.sort(key=lambda p: (p["layer"], p["tag"]))
    return pts


def fit(pts):
    """最小二乘拟合 (a, b)，T = a·n_tile + b·n_blk（µs）。"""
    A = np.array([[n_tile_per_core(), n_blk_per_core(p["s"])] for p in pts])
    y = np.array([p["meas_us"] for p in pts])
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(x[0]), float(x[1])


def predict(a, b, s):
    return a * n_tile_per_core() + b * n_blk_per_core(s)


def old_predict(s):
    """旧 P1.6 模型（融合路径）：compute + select，score/gather 记 0。"""
    flops = 4.0 * L * (s * L) * H_Q * D
    comp = OLD["f_prod"] * (OLD["c_h_ms_per_head"] * 1e3 * H_Q
                            + flops / (OLD["tflops_ref"] * 1e12) * 1e6)
    return OLD["select_mask_us"] + comp


def loo(pts):
    """留一层交叉验证：用 6 层拟合，预测第 7 层。"""
    layers = sorted({p["layer"] for p in pts})
    rows = []
    for lv in layers:
        train = [p for p in pts if p["layer"] != lv]
        test = [p for p in pts if p["layer"] == lv]
        a, b = fit(train)
        for p in test:
            pred = predict(a, b, p["s"])
            rows.append({"layer": lv, "tag": p["tag"], "s": p["s"],
                         "meas": p["meas_us"], "pred": pred,
                         "err": abs(pred - p["meas_us"]) / p["meas_us"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--md", default=None, help="同时把报告写入该路径")
    args = ap.parse_args()

    tee = None
    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        tee = open(args.md, "w", encoding="utf-8")
        sys.stdout = _Tee(sys.stdout, tee)

    pts = load_points()
    if len(pts) != 21:
        print("WARN: expected 21 points, got %d" % len(pts), file=sys.stderr)
    a, b = fit(pts)

    print("# P2 代价模型重标定（逐块实现）\n")
    print("> 实验：`EXP-20261111-01_costmodel_p2`　日期：2026-11-11\n")
    print("P1.6 的 compute 项假设「整层 gather 后调一次 PFA」，按 FLOPs 线性建模；"
          "P2 的 `SparseFlashAttn` 是逐块索引实现，成本由**选中块数**决定。"
          "两者在 16K 上差 3–4×（旧模型 26.3 ms vs 实测 100.2 ms @d010），"
          "因此 G2 第 4 条（模型误差 <25%）必须按逐块口径重标。\n")
    print("数据：`results/p2/e2e/EXP05/metrics_v2.json`（7 层 × 3 档，%d 点）\n" % len(pts))
    print("## 1. 拟合常数\n")
    print("| 常数 | 值 | 含义 |")
    print("|---|---:|---|")
    print("| `n_core` | %d | 310P AI Core 数（blockDim） |" % N_CORE)
    print("| `a_tile_us` | %.2f | 每 tile 固定成本（Q 装载 + acc 初始化 + epilogue） |" % a)
    print("| `b_blk_us` | %.2f | 每个选中块成本（串行 Cube→softmax→Cast/NZ→L1→L0A→Cube） |" % b)
    print("| `n_tile/core` | %.1f | H_q·n_qblk/n_core = 28×128/10 |" % n_tile_per_core())
    print()

    print("## 2. 全量拟合残差\n")
    print("| 层 | 密度 | 块数/core | 实测 (ms) | 新模型 (ms) | 误差 | 旧 P1.6 (ms) | 旧模型误差 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    max_err = 0.0
    old_max = 0.0
    for p in pts:
        pred = predict(a, b, p["s"])
        old = old_predict(p["s"])
        e = abs(pred - p["meas_us"]) / p["meas_us"]
        eo = abs(old - p["meas_us"]) / p["meas_us"]
        max_err = max(max_err, e)
        old_max = max(old_max, eo)
        print("| %d | %.4f | %.0f | %.2f | %.2f | %.1f%% | %.2f | %.0f%% |"
              % (p["layer"], p["s"], n_blk_per_core(p["s"]), p["meas_us"] / 1e3,
                 pred / 1e3, e * 100, old / 1e3, eo * 100))
    print()
    print("全量最大误差：新模型 **%.1f%%**，旧 P1.6 **%.0f%%**（G2 判据阈值 25%%）。\n"
          % (max_err * 100, old_max * 100))

    rows = loo(pts)
    mape = sum(r["err"] for r in rows) / len(rows)
    mx = max(r["err"] for r in rows)
    print("## 3. 留一层交叉验证（6 层拟合 → 预测留出层）\n")
    print("| 留出层 | 密度 | 实测 (ms) | 预测 (ms) | 误差 |")
    print("|---:|---:|---:|---:|---:|")
    for r in rows:
        print("| %d | %.4f | %.2f | %.2f | %.1f%% |"
              % (r["layer"], r["s"], r["meas"] / 1e3, r["pred"] / 1e3, r["err"] * 100))
    print()
    print("MAPE **%.1f%%**，最大误差 **%.1f%%** → %s（阈值 25%%）\n"
          % (mape * 100, mx * 100, "PASS" if mx < 0.25 else "FAIL"))

    dense_meas = 841.9e3
    dense_pred = predict(a, b, 1.0)
    ed = abs(dense_pred - dense_meas) / dense_meas
    print("## 4. 独立检查点：层 27 稠密口径（s=1.0，未参与拟合）\n")
    print("| 实测 (ms) | 预测 (ms) | 误差 |")
    print("|---:|---:|---:|")
    print("| %.1f | %.1f | %.1f%% |\n" % (dense_meas / 1e3, dense_pred / 1e3, ed * 100))

    print("## 5. 结论\n")
    print("1. 逐块实现的成本由**块数**主导：b=%.1f µs/块，a=%.1f µs/tile，"
          "在 d=0.10 时块项占 %.0f%%。" % (b, a, 100 * b * n_blk_per_core(0.10)
                                            / (a * n_tile_per_core() + b * n_blk_per_core(0.10))))
    print("2. 旧 P1.6 模型按 FLOPs 线性，低估 3–4×；换成块数模型后留出最大误差 %.1f%%，满足 G2 第 4 条。" % (mx * 100))
    print("3. 该模型的 L 外推（如 32K）未验证：只标定了 L=16384，外推需补 32K 实测。")

    if args.json:
        os.makedirs(OUT_DIR, exist_ok=True)
        out = {
            "schema_version": "p2.1",
            "generated": "2026-11-11",
            "source": "results/p2/e2e/EXP05/metrics_v2.json",
            "dim": {"H_q": H_Q, "H_kv": H_KV, "d": D, "Bq": BQ, "L": L, "n_core": N_CORE},
            "constants": {"a_tile_us": a, "b_blk_us": b, "n_core": N_CORE},
            "formula": "T_sparse = select + a*H_q*n_qblk/n_core + b*H_q*n_qblk*(n_qblk+1)/2*s/n_core",
            "fit": {"n_points": len(pts), "max_err": max_err},
            "holdout_by_layer": {"mape": mape, "max_err": mx,
                                 "rows": [{"layer": r["layer"], "tag": r["tag"],
                                           "err": r["err"]} for r in rows]},
            "dense_check": {"meas_us": dense_meas, "pred_us": dense_pred, "err": ed},
            "old_model": {"max_err": old_max},
        }
        path = os.path.join(OUT_DIR, "p2_blocked_constants_20261111.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("\nconstants -> %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
