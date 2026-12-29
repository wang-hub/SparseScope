#!/usr/bin/env python3
"""P2.3 BlockScoreSelect 测试数据与 numpy 参考实现。

镜像 op_kernel/block_score_select.cpp 的语义（含 fp16 量化 lo/hi、fp32 打分、
阈值选块、恒保对角与 sink 块、k_min 兜底、负行按 |rowmax| 相对间隙归一化），用于板端对拍。

数据生成：
  q/k 为 fp16 高斯噪声；--spread>0 时对 K 的每个块乘衰减因子 exp(-spread*j/nblk)，
  使块分数沿 j 明显拉开（否则随机数据下各块分数几乎相同，阈值退化、对拍无意义）。
  --tau<0 时按目标密度在参考分数上标定每 head 的 tau（与 P2.2 的离线标定同口径）。
"""
import argparse
import os

import numpy as np

BLK = 128
PAD = 32
NEG_BIG = np.float32(-3.0e38)
BIG = np.float32(1.0e12)
EPS = 1e-9


def block_pool(q, k):
    """返回 lo/hi (Hkv,nBlk,D) fp32（已过一遍 fp16）与 qbar (Hq,nQblk,D) fp32"""
    hq, L, D = q.shape
    hkv = k.shape[0]
    nblk = L // BLK
    qf = q.astype(np.float32).reshape(hq, nblk, BLK, D)
    kf = k.astype(np.float32).reshape(hkv, nblk, BLK, D)
    lo = kf.min(axis=2).astype(np.float16).astype(np.float32)
    hi = kf.max(axis=2).astype(np.float16).astype(np.float32)
    qbar = qf.mean(axis=2)
    return lo, hi, qbar


def block_scores(lo, hi, qbar):
    """s (Hq,nQblk,nBlk) fp32，非因果位置 NEG_BIG（与 kernel 落盘一致）"""
    hq, nblk, D = qbar.shape
    group = hq // lo.shape[0]
    score = np.full((hq, nblk, nblk), NEG_BIG, dtype=np.float32)
    for h in range(hq):
        g = h // group
        for i in range(nblk):
            qb = qbar[h, i]
            a = qb[None, :] * lo[g, : i + 1]
            b = qb[None, :] * hi[g, : i + 1]
            score[h, i, : i + 1] = np.maximum(a, b).sum(axis=1, dtype=np.float32)
    return score


def calib_tau(score, density):
    """按目标密度标定每 head 的 tau：r = s/rowmax 的 (1-density) 分位数"""
    hq, nblk, _ = score.shape
    tau = np.zeros(hq, dtype=np.float16)
    for h in range(hq):
        rs = []
        for i in range(nblk):
            s = score[h, i, : i + 1]
            mx = np.float32(s.max())
            if mx > EPS:
                rs.append(s / mx)
            elif mx < -EPS:
                rng = np.float32(mx - s.min())
                if rng > np.float32(EPS):
                    rs.append((s - np.float32(s.min())) / rng)
        if not rs:
            tau[h] = np.float16(1.0)
            continue
        r = np.concatenate(rs)
        q = float(np.quantile(r, 1.0 - density))
        tau[h] = np.float16(max(0.0, min(1.0, q)))
    return tau


def select(score, tau, kmin=4):
    """keep (Hq,nBlk,nBlk) fp16；阈值判定严格按 fp32 算术，与 kernel 一致"""
    hq, nblk, _ = score.shape
    keep = np.zeros((hq, nblk, nblk), dtype=np.float16)
    for h in range(hq):
        for i in range(nblk):
            s = score[h, i, : i + 1]
            rowmax = np.float32(s.max())
            kv = np.zeros(nblk, dtype=np.float32)
            if rowmax > np.float32(EPS):
                thr = np.float32(tau[h]) * rowmax
            elif rowmax < np.float32(-EPS):
                # 负行：|rowmax| 会被离群通道放大，块间间隙相对它极小，改用行内动态范围
                rowmin = np.float32(s.min())
                rng = np.float32(rowmax - rowmin)
                thr = (np.float32(rowmin) + np.float32(tau[h]) * rng
                       if rng > np.float32(EPS) else np.float32(NEG_BIG * np.float32(0.5)))
            else:
                thr = np.float32(NEG_BIG * np.float32(0.5))
            kv[: i + 1] = (s >= thr).astype(np.float32)
            kv[i] = 1.0
            kv[0] = 1.0
            n = float(kv.sum())
            guard = 0
            while n < kmin and n < i + 1 and guard < 8:
                guard += 1
                t2 = s - kv[: i + 1] * BIG
                mv = np.float32(t2.max())
                kv[: i + 1] = np.maximum(kv[: i + 1], (s == mv).astype(np.float32))
                n = float(kv.sum())
            keep[h, i, :nblk] = kv.astype(np.float16)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq", type=int, default=28)
    ap.add_argument("--hkv", type=int, default=4)
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--tau", type=float, default=-1.0, help="<0 表示按 --density 标定")
    ap.add_argument("--density", type=float, default=0.30)
    ap.add_argument("--spread", type=float, default=3.0, help="K 块间尺度衰减强度")
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qshift", type=float, default=0.0, help="q 整体加常数（负偏置可造负 rowmax 行）")
    ap.add_argument("--kshift", type=float, default=0.0, help="k 整体加常数")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    assert args.L % BLK == 0 and args.D == 128 and args.hq % args.hkv == 0
    nblk = args.L // BLK
    rng = np.random.default_rng(args.seed)
    q = rng.standard_normal((args.hq, args.L, args.D)).astype(np.float16)
    if args.qshift:
        q = (q.astype(np.float32) + args.qshift).astype(np.float16)
    k = rng.standard_normal((args.hkv, args.L, args.D)).astype(np.float32)
    if args.kshift:
        k = k + args.kshift
    if args.spread > 0:
        decay = np.exp(-args.spread * np.arange(nblk) / float(nblk)).astype(np.float32)
        k = k.reshape(args.hkv, nblk, BLK, args.D) * decay[None, :, None, None]
        k = k.reshape(args.hkv, args.L, args.D)
    k = k.astype(np.float16)

    lo, hi, qbar = block_pool(q, k)
    score = block_scores(lo, hi, qbar)
    if args.tau >= 0:
        tau = np.full((args.hq,), args.tau, dtype=np.float16)
    else:
        tau = calib_tau(score, args.density)
    keep = select(score, tau, args.kmin)

    os.makedirs(args.out, exist_ok=True)
    q.tofile(os.path.join(args.out, "q.bin"))
    k.tofile(os.path.join(args.out, "k.bin"))
    tau.tofile(os.path.join(args.out, "tau.bin"))
    keep.tofile(os.path.join(args.out, "ref_keep.bin"))
    score.tofile(os.path.join(args.out, "ref_score.bin"))

    causal = np.broadcast_to(np.tril(np.ones((nblk, nblk), dtype=bool))[None, :, :], keep.shape)
    den = float(causal.sum())
    print("gen hq=%d hkv=%d L=%d nBlk=%d spread=%.2f tau=%s" %
          (args.hq, args.hkv, args.L, nblk, args.spread,
           ("calib[d=%.2f]" % args.density) if args.tau < 0 else ("%.3f" % args.tau)))
    print("tau min/max/mean: %.4f / %.4f / %.4f" %
          (float(tau.min()), float(tau.max()), float(tau.mean())))
    print("ref density causal=%.4f kept=%d" %
          (keep.astype(np.float32)[causal].sum() / den, keep.astype(np.float32).sum()))


if __name__ == "__main__":
    main()
