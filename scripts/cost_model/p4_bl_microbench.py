#!/usr/bin/env python3
"""P1-1 路线 B：独立改变 n_tile 与 n_blk，分离 a_tile 与 b_blk。

模型（与 EXP-20261111-01 同口径）:
    T_sfa = c0 + a * n_tile/core + b * n_blk/core
    n_tile/core = Hq * n_qblk / n_core
    n_blk/core  = 实际选中块数 / n_core

设计：5 个长度 × 多档每 q 块选中块数 m 的全网格。固定 L 内变 m 只动 n_blk（斜率=b）；
跨 L 的等 n_blk 配对只动 n_tile（斜率=a）。全点再做三元最小二乘，与路线 A 有效系数对照。

容器内用法:
  python3 p4_bl_microbench.py --out /root/p3/bl_microbench/bl_microbench.json
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/p3_src")
import torch_npu  # noqa: E402
from p3_sfa import SparseFlashAttn  # noqa: E402

torch.npu.set_device(0)

BLK = 128
D = 128
HQ = 28
HKV = 4
N_CORE = 10.0
SCALE = 1.0 / np.sqrt(D)

# 每长度的 m 档（m<=n_qblk）；最后一个点取满 = 稠密因果锚点
GRID = {
    2048: [1, 2, 4, 8, 16],
    4096: [1, 2, 4, 8, 16, 32],
    8192: [1, 2, 4, 8, 16, 32, 64],
    16384: [1, 2, 4, 8, 16, 32, 64, 128],
    32768: [1, 2, 4, 8, 16, 32, 64, 128, 256],
}


def count_sel(nblk, m):
    """解析计数：m>=nblk 时退化为稠密因果；fp16 直接 sum 会溢出（>65504）。"""
    per_head = nblk * (nblk + 1) // 2 if m >= nblk else m * nblk - m * (m - 1) // 2
    return HQ * per_head


def build_keep(L, m, seed=0):
    nblk = L // BLK
    rng = np.random.default_rng(seed)
    kp = np.zeros((HQ, nblk, nblk), dtype=np.float16)
    for i in range(nblk):
        hi = min(m - 1, i)
        js = rng.choice(i, size=hi, replace=False) if hi > 0 else np.array([], dtype=int)
        kp[:, i, np.append(js, i)] = 1.0
    keep = torch.from_numpy(kp).npu()
    return keep, count_sel(nblk, m)


def bench_call(op, q, k, v, keep, mask, cfg, reps=5, warm=2):
    out = torch.empty_like(q)
    for _ in range(warm):
        op(q, k, v, keep, mask, cfg, out)
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        op(q, k, v, keep, mask, cfg, out)
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), min(ts), int(torch.isnan(out).sum()), int(torch.isinf(out).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/p3/bl_microbench/bl_microbench.json")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    op = SparseFlashAttn()
    mask = torch.triu(torch.full((BLK, BLK), -3.0e38, dtype=torch.float32, device="npu"), 1)
    cfg = torch.tensor([0], dtype=torch.int32, device="npu")

    points = []
    for L, ms in GRID.items():
        nblk = L // BLK
        g = torch.Generator().manual_seed(7)
        q = (torch.randn((HQ, L, D), generator=g, dtype=torch.float32) * SCALE).half().npu()
        k = (torch.randn((HKV, L, D), generator=g, dtype=torch.float32) * SCALE).half().npu()
        v = torch.randn((HKV, L, D), generator=g, dtype=torch.float32).half().npu()
        for m in ms:
            keep, n_sel = build_keep(L, m)
            med, mn, nan, inf = bench_call(op, q, k, v, keep, mask, cfg, reps=args.reps)
            n_tile = HQ * nblk / N_CORE
            n_blk = n_sel / N_CORE
            points.append(dict(L=L, n_qblk=nblk, m=m, n_sel=n_sel,
                               n_tile_core=n_tile, n_blk_core=n_blk,
                               ms_med=med, ms_min=mn, nan=nan, inf=inf))
            print(f"L={L:6d} nblk={nblk:4d} m={m:4d} sel={n_sel:8d} "
                  f"n_tile/core={n_tile:8.1f} n_blk/core={n_blk:9.1f} "
                  f"med={med:9.2f} ms min={mn:9.2f} nan={nan} inf={inf}", flush=True)
            del keep
        del q, k, v
        torch.npu.empty_cache()

    A = np.array([[1.0, p["n_tile_core"], p["n_blk_core"]] for p in points])
    y = np.array([p["ms_med"] for p in points])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    mape = float(np.mean(np.abs(pred - y) / y) * 100)
    maxe = float(np.max(np.abs(pred - y) / y) * 100)
    cond = float(np.linalg.cond(A))

    # 固定 L 内相邻 m 差分 -> b（只动 n_blk）
    b_ests = []
    for L in GRID:
        pts = [p for p in points if p["L"] == L]
        for p1, p2 in zip(pts, pts[1:]):
            dn = p2["n_blk_core"] - p1["n_blk_core"]
            if dn > 1:
                b_ests.append((p2["ms_med"] - p1["ms_med"]) / dn * 1e3)
    # 跨 L 等 n_blk 配对 -> a（只动 n_tile）
    a_pairs = []
    for L1 in GRID:
        for L2 in GRID:
            if L2 <= L1:
                continue
            for p1 in [p for p in points if p["L"] == L1]:
                best = min((p for p in points if p["L"] == L2),
                           key=lambda p: abs(p["n_blk_core"] - p1["n_blk_core"]))
                rel = abs(best["n_blk_core"] - p1["n_blk_core"]) / p1["n_blk_core"]
                if rel < 0.03:
                    a_pairs.append(dict(L1=L1, L2=L2, m1=p1["m"], m2=best["m"],
                                        nb1=p1["n_blk_core"], nb2=best["n_blk_core"],
                                        a_us=float((best["ms_med"] - p1["ms_med"]) /
                                                   (best["n_tile_core"] - p1["n_tile_core"]) * 1e3)))

    res = dict(
        model="T = c0 + a*n_tile/core + b*n_blk/core",
        n_core=N_CORE, Hq=HQ, Hkv=HKV, D=D, reps=args.reps,
        fit=dict(c0_ms=float(coef[0]), a_tile_us=float(coef[1] * 1e3),
                 b_blk_us=float(coef[2] * 1e3), mape=mape, max_err=maxe,
                 cond=cond, n_points=len(points)),
        b_from_within_L=[float(x) for x in b_ests],
        b_median_us=float(np.median(b_ests)),
        a_pairs=a_pairs,
        a_median_us=float(np.median([p["a_us"] for p in a_pairs])) if a_pairs else None,
        route_a=dict(a_tile_us=35.61, b_blk_us=37.11, n_core=10.0,
                     source="EXP-20261111-01 / p2_blocked_constants_20261111.json"),
        points=points,
    )
    res["fit"]["a_vs_routeA"] = res["fit"]["a_tile_us"] / 35.61
    res["fit"]["b_vs_routeA"] = res["fit"]["b_blk_us"] / 37.11
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    print("\n=== FIT ===")
    print(f"c0={coef[0]:.3f} ms  a_tile={coef[1]*1e3:.2f} us  b_blk={coef[2]*1e3:.2f} us")
    print(f"MAPE={mape:.1f}%  max={maxe:.1f}%  cond(A)={cond:.1f}  n={len(points)}")
    print(f"routeA a=35.61 b=37.11 -> a {res['fit']['a_vs_routeA']:.2f}x  b {res['fit']['b_vs_routeA']:.2f}x")
    print(f"b within-L median = {res['b_median_us']:.2f} us (n={len(b_ests)})")
    print(f"a matched-pair median = {res['a_median_us']} us (n={len(a_pairs)})")
    for p in a_pairs:
        print("   pair L%d(m%d) -> L%d(m%d): nb %.0f/%.0f  a=%.2f us"
              % (p["L1"], p["m1"], p["L2"], p["m2"], p["nb1"], p["nb2"], p["a_us"]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
