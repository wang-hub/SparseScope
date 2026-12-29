#!/usr/bin/env python3
"""BlockRerankSelect 数值对拍（板端容器内跑，torch CPU 参考实现）。

参考语义与 kernel 完全一致：
  块分 = max_{query 块末 8 行, 块内 128 token} (q·k)/sqrt(D)
  非因果块与 cand=0 的块 -> -3e38
  选块 = 恒保对角块 j=i 与 sink 块 j=0，其余取前 max(0, k-2) 个最大块分，
         k = max(kMin, round(density*(i+1)))
"""
import argparse
import os

import numpy as np
import torch

NEG = -3.0e38


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--max-report", type=int, default=12)
    a = ap.parse_args()

    meta = {}
    with open(os.path.join(a.dir, "meta.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) == 2:
                meta[p[0]] = p[1]
    hq, hkv = int(meta["hq"]), int(meta["hkv"])
    L, D = int(meta["L"]), int(meta["D"])
    dens, kmin = float(meta["density"]), int(meta["kmin"])
    nblk = L // 128
    group = hq // hkv
    scale = 1.0 / np.sqrt(D)

    q = np.fromfile(os.path.join(a.dir, "q.bin"), np.float16).reshape(hq, L, D)
    k = np.fromfile(os.path.join(a.dir, "k.bin"), np.float16).reshape(hkv, L, D)
    cand = np.fromfile(os.path.join(a.dir, "cand.bin"), np.float16).reshape(hq, nblk, nblk)
    keep = np.fromfile(os.path.join(a.dir, "keep.bin"), np.float16).reshape(hq, nblk, nblk)
    score = np.fromfile(os.path.join(a.dir, "score.bin"), np.float32).reshape(hq, nblk, nblk)

    ref_keep = np.zeros((hq, nblk, nblk), np.float16)
    ref_score = np.full((hq, nblk, nblk), NEG, np.float32)

    for g in range(hkv):
        kg = torch.from_numpy(k[g]).float()
        hs = list(range(g * group, (g + 1) * group))
        for i in range(nblk):
            qr = torch.from_numpy(q[hs, i * 128 + 120:i * 128 + 128, :]).float()
            s = torch.einsum("hrd,nd->hrn", qr, kg[:(i + 1) * 128]) * scale
            s = s.view(group, 8, i + 1, 128).amax(dim=1).amax(dim=2).numpy()
            k_all = max(kmin, int(dens * (i + 1) + 0.5))
            kfree = max(0, k_all - 2)
            for hh, h in enumerate(hs):
                c = cand[h, i, :i + 1] > 0.5
                sc = np.where(c, s[hh], NEG).astype(np.float32)
                ref_score[h, i, :i + 1] = sc
                forced = {0, i}
                idx = [j for j in range(i + 1) if c[j] and j not in forced]
                order = sorted(idx, key=lambda j: -sc[j])[:kfree]
                ref_keep[h, i, list(forced | set(order))] = 1

    # ---- keep 对比（只看因果区域）
    causal = np.tril(np.ones((nblk, nblk), bool))[None, :, :]
    keep_mis = int(((keep > 0.5) != (ref_keep > 0.5))[np.broadcast_to(causal, keep.shape)].sum())
    keep_ones = int((keep > 0.5)[np.broadcast_to(causal, keep.shape)].sum())
    ref_ones = int((ref_keep > 0.5)[np.broadcast_to(causal, keep.shape)].sum())

    # ---- score 对比（只看参考有效的因果位置）
    valid = causal & (ref_score > NEG * 0.5)
    a1 = score[valid]
    b1 = ref_score[valid]
    denom = np.maximum(np.abs(b1), 1e-6)
    rel = np.abs(a1 - b1) / denom
    bad = rel > a.tol
    print(f"score valid={a1.size} max_rel={rel.max():.3e} p99_rel={np.quantile(rel, 0.99):.3e} "
          f"mean_abs={np.abs(a1 - b1).mean():.3e} over_tol={int(bad.sum())}")
    # 非因果/未候选位置必须是 NEG
    invalid = causal & (ref_score <= NEG * 0.5)
    print(f"invalid pos={int(invalid.sum())} all_neg={bool((score[invalid] <= NEG * 0.5).all())}")

    print(f"keep ones: got={keep_ones} ref={ref_ones} mismatch={keep_mis}")
    if keep_mis:
        pos = np.argwhere(((keep > 0.5) != (ref_keep > 0.5)) & np.broadcast_to(causal, keep.shape))
        print(f"first {min(len(pos), a.max_report)} keep mismatch (h,i,j,got,ref):")
        for h, i, j in pos[:a.max_report]:
            print(f"  h={h} i={i} j={j} got={int(keep[h, i, j] > 0.5)} "
                  f"ref={int(ref_keep[h, i, j] > 0.5)} score={score[h, i, j]:.6f} "
                  f"refscore={ref_score[h, i, j]:.6f}")

    ok = (keep_mis == 0) and (int(bad.sum()) == 0) and bool((score[invalid] <= NEG * 0.5).all())
    print("CHECK_OK" if ok else "CHECK_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
