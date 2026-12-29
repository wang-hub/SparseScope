#!/usr/bin/env python3
"""层 0 稠密参考可信度检查：out_dense(PFA) vs fp32 抽样参考

读 out_dense.npy 与 ref_rows.npz，按行报最大误差，并给出该行注意力的集中度指标
（top1 token 质量、top1 块质量、有效块数），判断大误差是否来自极端集中的分布。
"""
from __future__ import annotations

import argparse
import os

import numpy as np

BLK = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--Hq", type=int, default=28)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    d = args.dir
    od = np.load(os.path.join(d, "out_dense.npy")).astype(np.float32)
    z = np.load(os.path.join(d, "ref_rows.npz"))
    rows = z["rows"]
    ref = z["out_ref"].astype(np.float32)
    mass = z["mass"].astype(np.float32)          # (Hq, nr, nb)

    err = np.abs(od[:, rows] - ref).max(axis=2)   # (Hq, nr)
    print(f"out_dense vs fp32: max={err.max():.4f} mean={err.mean():.4f} "
          f"p99={np.quantile(err, 0.99):.4f}")
    print(f"|ref| max={np.abs(ref).max():.4f}  |out_dense| max={np.abs(od).max():.4f}")

    flat = np.argsort(-err.ravel())[:args.topk]
    nr = rows.size
    for idx in flat:
        h, i = int(idx // nr), int(idx % nr)
        r = int(rows[i])
        m = mass[h, i]
        top1_blk = int(np.argmax(m))
        print(f"  h={h:2d} row={r:5d} err={err[h, i]:.4f} |ref|max={np.abs(ref[h, i]).max():.4f} "
              f"top1blk_mass={m[top1_blk]:.4f} nblk>1e-3={int((m > 1e-3).sum())}")
    # 误差与集中度的相关性
    print("\n按 top1 块质量分桶的平均误差：")
    t1 = mass.max(axis=2)
    for a, b in ((0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 0.99), (0.99, 1.01)):
        sel = (t1 >= a) & (t1 < b)
        if sel.sum():
            print(f"  top1mass[{a:.2f},{b:.2f}): n={int(sel.sum()):4d} "
                  f"mean_err={err[sel].mean():.4f} max_err={err[sel].max():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
