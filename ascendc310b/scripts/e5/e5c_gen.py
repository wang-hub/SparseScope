#!/usr/bin/env python3
"""E5-c：用 E5-a 的真实 Q/K/V + E5-b 的真实 keep 生成 310B kernel 用例。

输出目录（case_dir）只放需要上传板端的文件：
    q.bin (Hq,L,D) fp16, k.bin/v.bin (Hkv,L,D) fp16,
    keep.bin (Hq,nb,nb) fp16, mask.bin (128,128) fp32, cfg.bin int32, meta.txt
参考输出 ref.bin (Hq,L,D) fp32 单独放 ref_dir，仅本地对拍用，不上传。

keep 生成口径与 E5-b 一致：块重要性 = 每 query 块分给各 key 块的 softmax 质量，
按 top-k 保留，sink(j=0) 与对角块强制保留。mode=rand 时同密度随机 keep 作对照。

用法：
    python e5c_gen.py --e5a <e5a_dir> --layer 13 --L 4096 --rho 0.20 --mode real \
        --case-dir <dir> --ref-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

BLK = 128
D = 128


def build_keep_from_imp(imp, nb, kk):
    keep = np.zeros((nb, nb), dtype=bool)
    tri = np.tril(np.ones((nb, nb), dtype=bool))
    for i in range(nb):
        cand = np.where(tri[i])[0]
        order = cand[np.argsort(-imp[i, cand])]
        keep[i, order[: min(kk, cand.size)]] = True
        keep[i, 0] = True
        keep[i, i] = True
    return keep


def build_keep_rand(nb, kk, rng):
    keep = np.zeros((nb, nb), dtype=bool)
    for i in range(nb):
        base = {0, i}
        rest = np.setdiff1d(np.arange(i + 1), list(base))
        extra = max(0, kk - len(base))
        if extra > 0 and rest.size:
            pick = rng.choice(rest, size=min(extra, rest.size), replace=False)
            base.update(int(x) for x in pick)
        keep[i, list(base)] = True
    return keep


def build_keep_rand_counts(cnt, nb, rng):
    """按参考 keep 表的逐行保留块数随机选取，保证与真实 keep 同成本。"""
    keep = np.zeros((nb, nb), dtype=bool)
    for i in range(nb):
        base = {0, i}
        rest = np.setdiff1d(np.arange(i + 1), list(base))
        extra = max(0, int(cnt[i]) - len(base))
        if extra > 0 and rest.size:
            pick = rng.choice(rest, size=min(extra, rest.size), replace=False)
            base.update(int(x) for x in pick)
        keep[i, list(base)] = True
    return keep


def block_importance(q, k, nb, L, scale):
    """返回 (Hq, nb, nb) 的块注意力质量，仅下三角有效。"""
    Hq = q.shape[0]
    Hkv = k.shape[0]
    g = Hq // Hkv
    imp = np.zeros((Hq, nb, nb), np.float32)
    rows = np.arange(BLK)[:, None]
    for h in range(Hq):
        kf = k[h // g].astype(np.float32)
        qf = q[h].astype(np.float32)
        for i in range(nb):
            rs, re = i * BLK, min((i + 1) * BLK, L)
            S = qf[rs:re] @ kf[:re].T * scale          # (rows, re)
            col = np.arange(re)[None, :]
            S = np.where(rows[: re - rs] + rs >= col, S, -np.inf)
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            ncb = re // BLK
            mass = P.reshape(re - rs, ncb, BLK).sum(axis=(0, 2))
            imp[h, i, :ncb] = mass
    return imp


def sparse_ref(q, k, v, keep, cfg, scale):
    Hq, L, _ = q.shape
    Hkv = k.shape[0]
    g = Hq // Hkv
    nb = keep.shape[1]
    rows = np.arange(BLK)[:, None]
    O = np.zeros((Hq, L, D), np.float32)
    for h in range(Hq):
        kf = k[h // g].astype(np.float32)
        vf = v[h // g].astype(np.float32)
        qf = q[h].astype(np.float32)
        for i in range(nb):
            rs, re = i * BLK, min((i + 1) * BLK, L)
            js = [j for j in range(i + 1) if keep[h, i, j]]
            cols = np.concatenate([np.arange(j * BLK, min((j + 1) * BLK, L)) for j in js])
            S = qf[rs:re] @ kf[cols].T * scale
            S = np.where(rows[: re - rs] + rs >= cols[None, :], S, -np.inf)
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            O[h, rs:re] = P @ vf[cols]
    return O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e5a", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--mode", choices=["real", "rand"], default="real")
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--kk", type=int, default=0,
                    help="直接指定每行保留块数（>0 时跳过全局密度匹配，用于 real/rand 同 kk 对照）")
    ap.add_argument("--match-count-from", default="",
                    help="rand 模式下按该 keep_table.npy 的逐行块数选取，保证与真实 keep 同成本")
    a = ap.parse_args()

    q = np.load(os.path.join(a.e5a, "q_l%d_L%d.npy" % (a.layer, a.L)))
    k = np.load(os.path.join(a.e5a, "k_l%d_L%d.npy" % (a.layer, a.L)))
    v = np.load(os.path.join(a.e5a, "v_l%d_L%d.npy" % (a.layer, a.L)))
    Hq, L, Dd = q.shape
    Hkv = k.shape[0]
    assert Dd == D and L % BLK == 0, (q.shape, L)
    nb = L // BLK
    scale = 1.0 / np.sqrt(D)
    ncand = nb * (nb + 1) // 2

    def dens(keeps):
        return float(sum(int(x.sum()) for x in keeps)) / float(Hq * ncand)

    if a.mode == "real":
        imp = block_importance(q, k, nb, L, scale)
        if a.kk > 0:
            keeps = [build_keep_from_imp(imp[h], nb, a.kk) for h in range(Hq)]
            kk, dens_real = a.kk, dens(keeps)
        else:
            # 目标为全局密度：线性扫 kk 取最接近目标者（含 sink/对角强制保留的额外块）
            best = None
            for kk in range(1, nb + 1):
                keeps = [build_keep_from_imp(imp[h], nb, kk) for h in range(Hq)]
                d = dens(keeps)
                if best is None or abs(d - a.rho) < abs(best[1] - a.rho):
                    best = (keeps, d, kk)
            keeps, dens_real, kk = best
    else:
        if a.match_count_from:
            ref_keep = np.load(a.match_count_from)
            cnt = ref_keep.sum(axis=2).astype(np.int32)  # (Hq,nb)
            rng = np.random.default_rng(20261127 + a.layer * 10 + L)
            keeps = [build_keep_rand_counts(cnt[h], nb, rng) for h in range(Hq)]
            kk, dens_real = -1, dens(keeps)
        elif a.kk > 0:
            rng = np.random.default_rng(1234 + a.layer * 10 + L + a.kk)
            keeps = [build_keep_rand(nb, a.kk, rng) for _ in range(Hq)]
            kk, dens_real = a.kk, dens(keeps)
        else:
            best = None
            for kk in range(1, nb + 1):
                rng = np.random.default_rng(1234 + a.layer * 10 + L + kk)
                keeps = [build_keep_rand(nb, kk, rng) for _ in range(Hq)]
                d = dens(keeps)
                if best is None or abs(d - a.rho) < abs(best[1] - a.rho):
                    best = (keeps, d, kk)
            keeps, dens_real, kk = best

    keep = np.stack(keeps).astype(np.float16)  # (Hq,nb,nb)

    os.makedirs(a.case_dir, exist_ok=True)
    os.makedirs(a.ref_dir, exist_ok=True)
    q.astype(np.float16).tofile(os.path.join(a.case_dir, "q.bin"))
    k.astype(np.float16).tofile(os.path.join(a.case_dir, "k.bin"))
    v.astype(np.float16).tofile(os.path.join(a.case_dir, "v.bin"))
    keep.tofile(os.path.join(a.case_dir, "keep.bin"))
    np.save(os.path.join(a.case_dir, "keep_table.npy"), keep)

    r = np.arange(BLK)
    m = np.where(r[:, None] >= r[None, :], 0.0, -3.0e38).astype(np.float32)
    m.tofile(os.path.join(a.case_dir, "mask.bin"))
    np.array([0], np.int32).tofile(os.path.join(a.case_dir, "cfg.bin"))
    with open(os.path.join(a.case_dir, "meta.txt"), "w") as f:
        f.write("%d %d %d %d 0\n" % (Hq, Hkv, L, D))

    ref = sparse_ref(q, k, v, keep.astype(bool), 0, scale)
    ref.astype(np.float32).tofile(os.path.join(a.ref_dir, "ref.bin"))

    print(json.dumps({
        "layer": a.layer, "L": L, "Hq": int(Hq), "Hkv": int(Hkv),
        "nblk": nb, "kk": kk, "dens_target": a.rho, "mode": a.mode,
        "dens_global": round(dens_real, 4),
        "ref_absmax": float(np.abs(ref).max()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
