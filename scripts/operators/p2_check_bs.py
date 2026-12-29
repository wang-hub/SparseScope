#!/usr/bin/env python3
"""P2.3 BlockScoreSelect 板端结果对拍：keep.bin / score.bin vs numpy 参考。

keep 的逐块差异分两类统计：
  robust  —— |s - thr| > tol，属于真正的语义错误
  tie     —— |s - thr| <= tol，位于阈值边界，由 kernel 与 numpy 的归约顺序差异导致
             （score 本身相对误差已在 1e-6 量级），不计为失败
"""
import argparse
import json
import os

import numpy as np

EPS = 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--hq", type=int, default=28)
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--tol", type=float, default=1e-4, help="相对 rowmax 的 tie 容差")
    args = ap.parse_args()

    nblk = args.L // 128
    shape = (args.hq, nblk, nblk)
    n = int(np.prod(shape))

    keep = np.fromfile(os.path.join(args.dir, "keep.bin"), dtype=np.float16, count=n).reshape(shape)
    score = np.fromfile(os.path.join(args.dir, "score.bin"), dtype=np.float32, count=n).reshape(shape)
    rkeep = np.fromfile(os.path.join(args.dir, "ref_keep.bin"), dtype=np.float16, count=n).reshape(shape)
    rscore = np.fromfile(os.path.join(args.dir, "ref_score.bin"), dtype=np.float32, count=n).reshape(shape)
    tau = np.fromfile(os.path.join(args.dir, "tau.bin"), dtype=np.float16, count=args.hq)

    causal = np.broadcast_to(np.tril(np.ones((nblk, nblk), dtype=bool))[None, :, :], shape)
    kf = keep.astype(np.float32)
    rkf = rkeep.astype(np.float32)
    diff = np.abs(score.astype(np.float64) - rscore.astype(np.float64))
    diff_c = diff[causal]
    denom = np.maximum(np.abs(rscore[causal].astype(np.float64)), 1e-6)
    rel = diff_c / denom

    # tie 判定：|s - thr| <= tol * max(|rowmax|, 1)
    rowmax = np.full((args.hq, nblk), np.float32(-1.0), dtype=np.float32)
    for h in range(args.hq):
        for i in range(nblk):
            rowmax[h, i] = rscore[h, i, : i + 1].max()
    thr = np.zeros_like(rowmax)
    for h in range(args.hq):
        for i in range(nblk):
            mx = rowmax[h, i]
            if mx > np.float32(EPS):
                thr[h, i] = np.float32(tau[h]) * mx
            elif mx < np.float32(-EPS):
                rowmin = rscore[h, i, : i + 1].min()
                rng = np.float32(mx - rowmin)
                thr[h, i] = (np.float32(rowmin) + np.float32(tau[h]) * rng
                             if rng > np.float32(EPS) else np.float32(-1.5e38))
            else:
                thr[h, i] = np.float32(-1.5e38)
    margin = np.abs(rscore - thr[:, :, None])
    # tie 容差尺度：正行用 |rowmax|，负行用行内动态范围（与 kernel 的归一化尺度一致）
    scale = np.abs(rowmax).astype(np.float32)
    for h in range(args.hq):
        for i in range(nblk):
            if rowmax[h, i] < np.float32(-EPS):
                scale[h, i] = np.float32(rowmax[h, i] - rscore[h, i, : i + 1].min())
    tol = args.tol * np.maximum(scale, 1.0)
    is_tie = margin <= tol[:, :, None]

    mism = (keep != rkeep) & causal
    mism_robust = mism & (~is_tie)
    mism_tie = mism & is_tie
    upper_nonzero = int((kf[~causal] != 0).sum())
    nan_cnt = int(np.isnan(keep).sum())

    res = {
        "L": args.L,
        "nBlk": nblk,
        "tau_mean": float(tau.astype(np.float32).mean()),
        "score_max_abs_err": float(diff_c.max()),
        "score_mean_abs_err": float(diff_c.mean()),
        "score_max_rel_err": float(rel.max()),
        "score_p99_rel_err": float(np.percentile(rel, 99)),
        "keep_mismatch_robust": int(mism_robust.sum()),
        "keep_mismatch_tie": int(mism_tie.sum()),
        "keep_mismatch_causal": int(mism.sum()),
        "keep_mismatch_total": int((keep != rkeep).sum()),
        "keep_density_causal": float(kf[causal].sum()) / float(causal.sum()),
        "ref_density_causal": float(rkf[causal].sum()) / float(causal.sum()),
        "keep_density_global": float(kf.sum()) / float(shape[0] * nblk * nblk),
        "ref_density_global": float(rkf.sum()) / float(shape[0] * nblk * nblk),
        "keep_nan": nan_cnt,
        "upper_nonzero": upper_nonzero,
        "pass": bool(diff_c.max() < 1e-2 and mism_robust.sum() == 0 and upper_nonzero == 0 and nan_cnt == 0),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    with open(os.path.join(args.dir, "check.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
