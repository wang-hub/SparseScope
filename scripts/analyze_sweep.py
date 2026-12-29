#!/usr/bin/env python3
"""P0-2 密度扫描汇总：把 s=0.16–0.26 六个 36 任务结果与稠密基线配对，判 C1/C2/C3。

口径（与论文 §5.4 一致）：
    Δlp      = lp_sparse − lp_dense（负值表示稀疏更差）
    C1 主判据 = Δlp 的单侧 95% 上界（任务级配对 bootstrap 10000 次的 95 分位）≤ 0.20
    C2 辅助   = Δlp 点估计 ≥ −0.10
    C3 护栏   = 稠密 tok_acc ≥ 0.50 的任务中，稀疏 tok_acc < 0.15 的数量 = 0

用法：
    python analyze_sweep.py [--dir DIR] [--dense FILE]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

DENS_ORDER = ["016", "018", "020", "022", "024", "026"]
N_BOOT = 10000
SEED = 0


def load_rows(path):
    d = json.load(open(path, encoding="utf-8"))
    return d, d["rows"]


def key(r):
    return (str(r["kind"]), str(r["depth"]), str(r["seed"]))


def boot_upper(delta, alpha=0.05, n_boot=N_BOOT, seed=SEED):
    """单侧 95% 上界：bootstrap 均值的 95 分位。"""
    rng = np.random.default_rng(seed)
    n = len(delta)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = delta[idx].mean(1)
    return float(np.percentile(means, 100 * (1 - alpha)))


def pair(dense_rows, sparse_rows):
    kd = {key(r): r for r in dense_rows}
    ks = {key(r): r for r in sparse_rows}
    keys = sorted(set(kd) & set(ks))
    dlp, dtok, dacc, sacc = [], [], [], []
    for k in keys:
        a, b = kd[k], ks[k]
        dlp.append(float(b["lp"]) - float(a["lp"]))
        dtok.append((float(b["tok_acc"]) - float(a["tok_acc"])) * 100.0)
        dacc.append(float(a["tok_acc"]))
        sacc.append(float(b["tok_acc"]))
    return keys, np.array(dlp), np.array(dtok), np.array(dacc), np.array(sacc)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--dir", default=here)
    ap.add_argument("--dense", default="")
    a = ap.parse_args()

    dense_path = a.dense or os.path.join(a.dir, "kseg8x36_tf_dense_16384.json")
    _, dense_rows = load_rows(dense_path)

    rows_out = []
    for d in DENS_ORDER:
        p = os.path.join(a.dir, f"s2s{d}_x36_16384.json")
        if not os.path.isfile(p):
            continue
        meta, srows = load_rows(p)
        keys, dlp, dtok, dacc, sacc = pair(dense_rows, srows)
        n = len(keys)
        c3 = int(np.sum((dacc >= 0.50) & (sacc < 0.15)))
        up = boot_upper(dlp)
        row = {
            "dens_arg": d,
            "dens_global": meta.get("dens_global"),
            "n_tasks": n,
            "lp_dense": meta_dense_lp(dense_rows),
            "lp_sparse": meta.get("lp"),
            "dlp_point": round(float(dlp.mean()), 4),
            "dlp_upper95": round(up, 4),
            "dtok_acc_pp": round(float(dtok.mean()), 2),
            "tok_acc_sparse": meta.get("tok_acc"),
            "top1_sparse": meta.get("top1"),
            "c1": "PASS" if up <= 0.20 else "FAIL",
            "c2": "PASS" if float(dlp.mean()) >= -0.10 else "FAIL",
            "c3_count": c3,
            "c3": "PASS" if c3 == 0 else "FAIL",
        }
        rows_out.append(row)
        print(json.dumps(row, ensure_ascii=False))

    if not rows_out:
        print("no sweep results found")
        return 1

    out_csv = os.path.join(a.dir, "sweep_summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("written", out_csv)
    return 0


def meta_dense_lp(rows):
    w = sum(int(r["n"]) for r in rows)
    return round(sum(float(r["lp"]) * int(r["n"]) for r in rows) / w, 4)


if __name__ == "__main__":
    raise SystemExit(main())
