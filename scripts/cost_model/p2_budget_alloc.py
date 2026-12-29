#!/usr/bin/env python3
"""per-head 密度扫描：导出每层 28 个 head 在密度网格上的 (实际密度, 召回)

背景
    EXP-20261111-02 的变体对比结论：pool 打分已接近结构上限（同块数 oracle 只高 3-6pp），
    剩余缺口不在打分信号，而在「预算分配」——所有 head 用同一个目标密度并不合理。
    本脚本只负责在板端把曲线扫出来（召回按行拆分 A/B，便于离线做分配并做留出检验），
    分配求解与对比在 p2_budget_alloc_report.py 里离线完成。

用法（容器内）
    python3 p2_budget_alloc.py --root /root/p2_e2e/L16384 --layers 0,4,9,13,18,22,27 \
        --out /root/budget_curves.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "quality"))
from p2_score_var16k import (  # noqa: E402
    BLK, BQ, causal_valid, diag_ids, global_density, load_bin, mm_score, normalized_r, select,
)


def head_curve(qh, lo, hi, mass_h, rows, valid, diag, grid, k_min):
    """返回 dens[G]、tau[G]、rec_rows[G, nr]（该 head 每行被保留的注意力质量占比）。"""
    nqb = qh.shape[0] // BQ
    qbar = qh.reshape(nqb, BQ, qh.shape[-1]).mean(1)
    S = mm_score(qbar, lo, hi)
    r = normalized_r(S, valid)
    v = r[valid]
    v = v[np.isfinite(v)]
    qbidx = rows // BQ
    tot = np.maximum(mass_h.sum(-1), 1e-12)
    dens, rec, taus = [], [], []
    for d in grid:
        tau = float(np.quantile(v, 1.0 - d)) if v.size else 0.0
        keep = select(S, valid, diag, tau, k_min)
        sel = keep[qbidx]
        dens.append(global_density(keep, valid))
        rec.append((mass_h * sel).sum(-1) / tot)
        taus.append(tau)
    return np.array(dens), np.array(taus), np.array(rec)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/p2_e2e/L16384")
    ap.add_argument("--layers", default="0,4,9,13,18,22,27")
    ap.add_argument("--grid", default="0.02,0.04,0.06,0.08,0.10,0.13,0.16,0.20,0.25,0.30,0.40")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    grid = [float(x) for x in args.grid.split(",")]
    layers = [int(x) for x in args.layers.split(",")]
    out = []

    for l in layers:
        d = os.path.join(args.root, f"layer{l:02d}")
        z = np.load(os.path.join(d, "ref_rows.npz"))
        rows = z["rows"].astype(np.int64)
        mass = z["mass"].astype(np.float32)
        Hq, L, D, Hkv = mass.shape[0], args.L, args.D, args.Hkv
        nb, nqb = L // BLK, L // BQ
        q = load_bin(os.path.join(d, "q.bin"), (Hq, L, D))
        k = load_bin(os.path.join(d, "k.bin"), (Hkv, L, D))
        g = Hq // Hkv
        kb = k.astype(np.float32).reshape(Hkv, nb, BLK, D)
        lo, hi = kb.min(2), kb.max(2)
        del kb, k
        valid = causal_valid(L, BLK, BQ)
        diag = diag_ids(L, BLK, BQ)

        dens = np.zeros((Hq, len(grid)))
        taus = np.zeros((Hq, len(grid)))
        rec = np.zeros((Hq, len(grid), rows.size))
        for h in range(Hq):
            dh, th, rh = head_curve(q[h].astype(np.float32), lo[h // g], hi[h // g],
                                    mass[h], rows, valid, diag, grid, args.k_min)
            dens[h], taus[h], rec[h] = dh, th, rh
        del q

        out.append({
            "layer": l, "grid": grid,
            "dens": [[round(float(x), 4) for x in row] for row in dens],
            "tau": [[round(float(x), 5) for x in row] for row in taus],
            "rec": [[round(float(x), 4) for x in row] for row in rec.mean(-1)],
            "rec_A": [[round(float(x), 4) for x in row] for row in rec[:, :, 0::2].mean(-1)],
            "rec_B": [[round(float(x), 4) for x in row] for row in rec[:, :, 1::2].mean(-1)],
        })
        print(json.dumps({"layer": l, "done": True,
                          "rec_all_mean": [round(float(x), 4) for x in rec.mean((0, 2))]}),
              flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"curves": out}, f, ensure_ascii=False, indent=1)
        print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
