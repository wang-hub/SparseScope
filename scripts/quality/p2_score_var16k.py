#!/usr/bin/env python3
"""16K 块打分变体对比：哪种打分能提高单 token 主导块的命中率

背景
    EXP-03/04 定位到精度瓶颈是「单 token 主导块的打分命中率」：kept mass 均值 0.84–0.92，
    但 19%–38% 的行 <0.9，误差集中在这些行。EXP-10 在 4K 上比过 pool_minmax /
    token_minmax / pool_mean，结论是 pool_minmax 最好，但当时没测「query 通道 max」。

变体（块分数 s[h,i,j]，KV 块 j 的逐通道 lo/hi 已由 K 块 min/max 得到）
    pool    : s = Σ_c max(qbar_c*lo_c, qbar_c*hi_c)      —— 现状（kernel 已实现）
    qmax    : s = Σ_c max(qmx_c *lo_c, qmx_c *hi_c)      —— query 块逐通道 max，成本与 pool 相同
    hybrid  : s = Σ_c max over {qbar*lo, qbar*hi, qmx*lo, qmx*hi}
    token   : s = max_t Σ_c max(q_t,c*lo_c, q_t,c*hi_c)  —— token 级上界，需 Cube 逐 token，成本 ×Bq

评测口径
    与 kernel 一致：行内归一化（正行 s/rowmax，负行动态范围）+ 每 head 单一 tau（按 (1-d) 分位）
    + 对角块与 sink 块恒保 + k_min=4 兜底；密度为全局口径。
    召回用 ref_rows.npz 里 512 抽样行的真实注意力块质量（fp32 全量 softmax 得到）。

用法（容器内）
    python3 p2_score_var16k.py --root /root/p2_e2e/L16384 --layers 0,4,9,13,18,22,27 \
        --densities 0.1,0.2,0.3 --out /root/score_var16k.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

BLK = 128
BQ = 128


def causal_valid(L, B, Bq):
    nqb, nb = math.ceil(L / Bq), math.ceil(L / B)
    last_row = np.minimum((np.arange(nqb) + 1) * Bq, L) - 1
    return (np.arange(nb)[None, :] * B) <= last_row[:, None]


def diag_ids(L, B, Bq):
    return [list(range((i * Bq) // B, (min((i + 1) * Bq, L) - 1) // B + 1))
            for i in range(math.ceil(L / Bq))]


def normalized_r(s, valid):
    sm = np.where(valid, s, -np.inf)
    rowmax = sm.max(axis=-1, keepdims=True)
    rowmin = np.where(valid, s, np.inf).min(axis=-1, keepdims=True)
    pos = rowmax > 0
    neg = rowmax < 0
    rng = rowmax - rowmin
    ok = (pos | neg) & ~(neg & (rng <= 0))
    scale = np.where(pos, rowmax, np.where(neg, rng, 1.0))
    r = np.where(np.isfinite(sm) & ok, np.where(pos, sm / scale, (sm - rowmin) / scale), -np.inf)
    return r


def select(s, valid, diag, tau, k_min):
    sm = np.where(valid, s, -np.inf)
    rowmax = sm.max(axis=-1, keepdims=True)
    rowmin = np.where(valid, s, np.inf).min(axis=-1, keepdims=True)
    pos = rowmax > 0
    neg = rowmax < 0
    rng = rowmax - rowmin
    ok = pos | (neg & (rng > 0))
    thr_neg = np.where(rng > 1e-9, rowmin + tau * rng, -np.inf)
    thr = np.where(pos, tau * rowmax, np.where(neg, thr_neg, -np.inf))
    keep = np.where(np.isfinite(sm), sm >= thr, False) & valid
    keep |= (~ok).squeeze(-1)[:, None] & valid
    for i, js in enumerate(diag):
        for j in js:
            if j < keep.shape[1]:
                keep[i, j] = True
    keep[:, 0] = True
    cnt = keep.sum(axis=-1)
    cand = valid.sum(axis=-1)
    need = cnt < np.minimum(k_min, cand)
    if need.any():
        topk = np.argsort(-np.where(valid, s, -np.inf), axis=-1)[..., :k_min]
        add = np.zeros_like(keep)
        np.put_along_axis(add, topk, True, axis=-1)
        keep |= add & need[..., None] & valid
    return keep


def global_density(keep, valid):
    return float(keep.sum()) / max(int(valid.sum()), 1)


def mm_score(v, lo, hi):
    """v:(nqb,D) -> (nqb,nb)，逐通道 max(v*lo, v*hi) 再求和。"""
    a = v[:, None, :] * lo[None, :, :]
    b = v[:, None, :] * hi[None, :, :]
    return np.maximum(a, b).sum(-1)


def hybrid_score(qbar, qmx, lo, hi):
    a = qbar[:, None, :] * lo[None, :, :]
    b = qbar[:, None, :] * hi[None, :, :]
    c = qmx[:, None, :] * lo[None, :, :]
    d = qmx[:, None, :] * hi[None, :, :]
    return np.maximum(np.maximum(a, b), np.maximum(c, d)).sum(-1)


def tok_score(qh, lo, hi, nqb, Bq):
    """逐 token 上界再在块内取 max。

    max(q*lo, q*hi) 逐通道等于 q>0 ? q*hi : q*lo，因此可拆成两次 Cube 矩阵乘：
    q_pos @ hi^T + q_neg @ lo^T，成本为 pool 的 Bq 倍但仍是纯 Cube。
    """
    qp = np.maximum(qh, 0.0)
    qn = np.minimum(qh, 0.0)
    s = qp @ hi.T + qn @ lo.T                            # (L,nb)
    return s.reshape(nqb, Bq, -1).max(1)


def load_bin(path, shape, dtype=np.float16):
    a = np.fromfile(path, dtype=dtype)
    if a.size != int(np.prod(shape)):
        raise RuntimeError(f"{path}: {a.size} != {np.prod(shape)}")
    return a.reshape(shape)


def eval_variant(name, S, mass, rows, qbidx, valid, diag, dens, k_min):
    out = {}
    r = normalized_r(S, valid)
    v = r[valid]
    v = v[np.isfinite(v)]
    for d in dens:
        tau = float(np.quantile(v, 1.0 - d)) if v.size else 0.0
        keep = select(S, valid, diag, tau, k_min)
        den = global_density(keep, valid)

        sel = keep[qbidx]                                    # (nr,nb)
        keep_m = mass * sel
        tot = np.maximum(mass.sum(-1), 1e-12)
        rec = keep_m.sum(-1) / tot
        top1 = mass.max(-1)
        dom = top1 >= 0.9
        top1_j = mass.argmax(-1)
        miss = ~sel[np.arange(sel.shape[0]), top1_j]

        # oracle：同样选块数，但按真实质量挑
        kk = np.maximum(sel.sum(-1), 1)
        order = np.argsort(-mass, axis=-1)
        orc = np.zeros_like(mass, dtype=bool)
        np.put_along_axis(orc, order, np.arange(mass.shape[1])[None, :] < kk[:, None], axis=-1)
        rec_orc = (mass * orc).sum(-1) / tot

        out[f"{d:.2f}"] = {
            "tau": round(tau, 5),
            "density": round(den, 4),
            "recall": round(float(rec.mean()), 4),
            "recall_dom": round(float(rec[dom].mean()), 4) if dom.any() else None,
            "dom_frac": round(float(dom.mean()), 4),
            "miss_top1": round(float(miss.mean()), 4),
            "oracle": round(float(rec_orc.mean()), 4),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/p2_e2e/L16384")
    ap.add_argument("--layers", default="0,4,9,13,18,22,27")
    ap.add_argument("--densities", default="0.1,0.2,0.3")
    ap.add_argument("--heads", default="")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--variants", default="pool,qmax,hybrid,token")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    dens = [float(x) for x in args.densities.split(",")]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    layers = [int(x) for x in args.layers.split(",")]
    fh = open(args.out, "w", encoding="utf-8") if args.out else None

    for l in layers:
        d = os.path.join(args.root, f"layer{l:02d}")
        z = np.load(os.path.join(d, "ref_rows.npz"))
        rows = z["rows"].astype(np.int64)
        mass = z["mass"].astype(np.float32)                  # (Hq,nr,nb)
        Hq, L, D, Hkv = mass.shape[0], args.L, args.D, args.Hkv
        nb, nqb = L // BLK, L // BQ
        q = load_bin(os.path.join(d, "q.bin"), (Hq, L, D))
        k = load_bin(os.path.join(d, "k.bin"), (Hkv, L, D))
        g = Hq // Hkv
        kb = k.astype(np.float32).reshape(Hkv, nb, BLK, D)
        lo = kb.min(2)
        hi = kb.max(2)
        del kb, k
        valid = causal_valid(L, BLK, BQ)
        diag = diag_ids(L, BLK, BQ)
        qbidx = rows // BQ
        heads = [int(x) for x in args.heads.split(",")] if args.heads else list(range(Hq))

        for h in heads:
            qh = q[h].astype(np.float32)
            qb = qh.reshape(nqb, BQ, D)
            qbar = qb.mean(1)
            qmx = qb.max(1)
            S = {}
            if "pool" in variants:
                S["pool"] = mm_score(qbar, lo[h // g], hi[h // g])
            if "qmax" in variants:
                S["qmax"] = mm_score(qmx, lo[h // g], hi[h // g])
            if "hybrid" in variants:
                S["hybrid"] = hybrid_score(qbar, qmx, lo[h // g], hi[h // g])
            if "token" in variants:
                S["token"] = tok_score(qh, lo[h // g], hi[h // g], nqb, BQ)
            for name, s in S.items():
                rec = {"layer": l, "head": h, "variant": name}
                rec.update(eval_variant(name, s, mass[h], rows, qbidx, valid, diag, dens, args.k_min))
                line = json.dumps(rec)
                print(line, flush=True)
                if fh:
                    fh.write(line + "\n")
            del qh, qb, qbar, qmx, S
        del q
        print(json.dumps({"layer": l, "done": True}), flush=True)
    if fh:
        fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
