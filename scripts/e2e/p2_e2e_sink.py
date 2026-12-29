#!/usr/bin/env python3
"""P2.4 诊断：attention sink 块未被选中导致的误差

对每个 layer：
  1. 统计 keep 里 block0（含 sink token）的选中率、score 行 max<=0 的行数
  2. 抽样 query 行，用 fp32 精确计算每个 KV 块的注意力质量，比较：
       - 当前 keep 的 kept mass
       - keep ∪ {block 0} 的 kept mass
     并给出"只在 keep 上重归一化"的输出误差 vs "keep+block0" 的误差
"""
from __future__ import annotations

import argparse
import os

import numpy as np

BLK = 128


def load(path, shape, dtype):
    n = int(np.prod(shape))
    a = np.fromfile(path, dtype=dtype, count=n)
    if a.size != n:
        raise RuntimeError(f"{path}: got {a.size} want {n}")
    return a.reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--Hq", type=int, default=28)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--tag", default="d010")
    ap.add_argument("--nqblk", type=int, default=2, help="每个 head 抽多少个 query 块")
    ap.add_argument("--rows-per-blk", type=int, default=8)
    args = ap.parse_args()

    d = args.dir
    Hq, Hkv, L, D = args.Hq, args.Hkv, args.L, args.D
    nb = L // BLK
    g = Hq // Hkv
    scale = D ** -0.5

    keep = load(os.path.join(d, f"keep_{args.tag}.bin"), (Hq, nb, nb), np.float16) > 0.5
    score = load(os.path.join(d, f"score_{args.tag}.bin"), (Hq, nb, nb), np.float32)
    q = load(os.path.join(d, "q.bin"), (Hq, L, D), np.float16)
    k = load(os.path.join(d, "k.bin"), (Hkv, L, D), np.float16)
    v = load(os.path.join(d, "v.bin"), (Hkv, L, D), np.float16)

    # score 行 max（只看因果有效块）
    causal_blk = np.tril(np.ones((nb, nb), dtype=bool))
    smax = np.where(causal_blk[None], score, -np.inf).max(axis=2)
    n_rowmax_le0 = int((smax <= 0).sum())
    tot = int(causal_blk.sum()) * Hq
    print(f"[{os.path.basename(d)} {args.tag}] rows={Hq * nb} rowmax<=0: {n_rowmax_le0} "
          f"({n_rowmax_le0 / (Hq * nb) * 100:.1f}%)")

    blk0_sel = keep[:, :, 0]
    cand0 = np.ones_like(blk0_sel, dtype=bool)
    print(f"  block0 选中率: {blk0_sel.sum()}/{Hq * nb} = {blk0_sel.mean() * 100:.1f}%  "
          f"密度(全)={keep[causal_blk[None].repeat(Hq, 0)].mean():.4f}")

    rng = np.random.default_rng(0)
    qblks = np.unique(np.linspace(0, nb - 1, args.nqblk).astype(int))
    rows = np.concatenate([np.arange(b * BLK, (b + 1) * BLK) for b in qblks])[:]
    rows = rows[:: max(1, BLK // args.rows_per_blk)]

    res = {"cur": [], "plus0": []}
    sink_mass, kept_cur, kept_plus = [], [], []
    for h in range(Hq):
        qf = q[h, rows].astype(np.float32)
        kf = k[h // g].astype(np.float32)
        vf = v[h // g].astype(np.float32)
        s = (qf @ kf.T) * scale
        s = np.where(rows[:, None] >= np.arange(L)[None, :], s, -np.inf)
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        pm = p.reshape(len(rows), nb, BLK).sum(-1)          # (nr, nb) 每块质量
        ref = p @ vf
        qb = rows // BLK
        cur = keep[h][qb] & (np.arange(nb)[None, :] <= qb[:, None])
        plus = cur.copy()
        plus[:, 0] = True
        for name, sel in (("cur", cur), ("plus0", plus)):
            tok = np.repeat(sel, BLK, axis=1)                # (nr, L)
            w = np.where(tok, p, 0.0)
            w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
            res[name].append(np.abs(w @ vf - ref).max(axis=1))
        sink_mass.append(pm[:, 0])
        kept_cur.append((pm * cur).sum(1))
        kept_plus.append((pm * plus).sum(1))
        del s, p, pm, qf, kf, vf, ref

    for name in ("cur", "plus0"):
        e = np.concatenate(res[name])
        print(f"  {name:5s}: out maxabs vs fp32  mean={e.mean():.4f} p99={np.quantile(e, 0.99):.4f} max={e.max():.4f}")
    sm = np.concatenate(sink_mass)
    kc = np.concatenate(kept_cur)
    kp = np.concatenate(kept_plus)
    print(f"  sink(block0) mass: mean={sm.mean():.4f} p50={np.median(sm):.4f} p95={np.quantile(sm, 0.95):.4f}")
    print(f"  kept mass cur: mean={kc.mean():.4f} min={kc.min():.4f}  "
          f"rows<0.9: {(kc < 0.9).sum()}/{kc.size}")
    print(f"  kept mass +b0: mean={kp.mean():.4f} min={kp.min():.4f}  "
          f"rows<0.9: {(kp < 0.9).sum()}/{kp.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
