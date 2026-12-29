#!/usr/bin/env python3
"""P2.3 v1：sparse_flash_attn 的输入生成与对拍（板端容器内运行）

用法:
    python3 p2_sfa_case.py gen   --case 3 --dir /root/p2_ascendc/sfa_work
    python3 p2_sfa_case.py check --case 3 --dir /root/p2_ascendc/sfa_work

gen 写出 q/k/v/keep/mask/cfg/meta/ref；check 读 out.bin 与 ref.bin 比较。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

BLK = 128
D = 128

# (L, Hq, Hkv, cfg, keep_mode)
CASES = {
    0: dict(L=2048, Hq=1, Hkv=1, cfg=1, keep="dense"),
    1: dict(L=2048, Hq=1, Hkv=1, cfg=2, keep="dense"),
    2: dict(L=2048, Hq=2, Hkv=1, cfg=0, keep="all"),
    3: dict(L=2048, Hq=2, Hkv=1, cfg=0, keep="sparse"),
    4: dict(L=8192, Hq=2, Hkv=1, cfg=1, keep="dense"),
    5: dict(L=8192, Hq=2, Hkv=1, cfg=0, keep="sparse"),
    6: dict(L=8192, Hq=2, Hkv=2, cfg=0, keep="sparse"),
    7: dict(L=16384, Hq=1, Hkv=1, cfg=0, keep="sparse"),
    # 30/31：同总块数的单头 vs 8 头，用于判定实际 blockDim（并行核数）
    30: dict(L=2048, Hq=1, Hkv=1, cfg=1, keep="dense"),
    31: dict(L=2048, Hq=8, Hkv=8, cfg=1, keep="dense"),
    9: dict(L=2048, Hq=1, Hkv=1, cfg=9, keep="dense"),
    10: dict(L=2048, Hq=1, Hkv=1, cfg=10, keep="dense"),
    12: dict(L=2048, Hq=1, Hkv=1, cfg=12, keep="dense"),
    13: dict(L=2048, Hq=1, Hkv=1, cfg=13, keep="dense"),
    14: dict(L=2048, Hq=1, Hkv=1, cfg=14, keep="dense"),
    15: dict(L=2048, Hq=1, Hkv=1, cfg=15, keep="dense"),
    16: dict(L=2048, Hq=1, Hkv=1, cfg=16, keep="dense"),
    17: dict(L=2048, Hq=1, Hkv=1, cfg=17, keep="dense"),
    20: dict(L=2048, Hq=1, Hkv=1, cfg=20, keep="dense"),
    22: dict(L=2048, Hq=1, Hkv=1, cfg=22, keep="dense"),
    24: dict(L=2048, Hq=1, Hkv=1, cfg=24, keep="dense"),
    28: dict(L=2048, Hq=1, Hkv=1, cfg=28, keep="dense"),
    35: dict(L=2048, Hq=1, Hkv=1, cfg=35, keep="dense"),
    # 小规模阶梯：单块 / 双块 / 三块 / 单 tile 满 16 块
    40: dict(L=128, Hq=1, Hkv=1, cfg=1, keep="dense"),
    41: dict(L=256, Hq=1, Hkv=1, cfg=1, keep="dense"),
    42: dict(L=384, Hq=1, Hkv=1, cfg=1, keep="dense"),
    43: dict(L=512, Hq=1, Hkv=1, cfg=1, keep="dense"),
    44: dict(L=1024, Hq=1, Hkv=1, cfg=1, keep="dense"),
    45: dict(L=128, Hq=1, Hkv=1, cfg=2, keep="all"),
    46: dict(L=256, Hq=1, Hkv=1, cfg=2, keep="all"),
}


def build_keep(h, i, j, mode):
    """块表：j 是否保留（调用方已保证 j<=i）。"""
    if mode == "all":
        return True
    if mode == "sparse":
        if j >= i - 1:
            return True
        return (h * 7 + i * 13 + j * 17) % 2 == 0
    return True


def make_inputs(case, seed=0):
    spec = CASES[case]
    L, Hq, Hkv, cfg = spec["L"], spec["Hq"], spec["Hkv"], spec["cfg"]
    mode = spec["keep"]
    rng = np.random.default_rng(1000 + case * 17 + seed)
    scale = 1.0 / np.sqrt(D)

    Q = (rng.standard_normal((Hq, L, D)) * scale).astype(np.float16)
    K = (rng.standard_normal((Hkv, L, D)) * scale).astype(np.float16)
    V = rng.standard_normal((Hkv, L, D)).astype(np.float16)

    nblk = L // BLK
    keep = np.zeros((Hq, nblk, nblk), np.float16)
    for h in range(Hq):
        for i in range(nblk):
            for j in range(i + 1):
                if build_keep(h, i, j, mode):
                    keep[h, i, j] = 1.0

    r = np.arange(BLK)
    m = np.where(r[:, None] >= r[None, :], 0.0, -3.0e38).astype(np.float32)
    return Q, K, V, keep, m, cfg, scale


def reference(Q, K, V, keep, cfg, scale):
    Hq, L, _ = Q.shape
    Hkv = K.shape[0]
    g = Hq // Hkv
    nblk = L // BLK
    Qf = Q.astype(np.float32)
    Kf = K.astype(np.float32)
    Vf = V.astype(np.float32)
    O = np.zeros((Hq, L, D), np.float32)
    rows_all = np.arange(L)

    for h in range(Hq):
        kg = h // g
        for i in range(nblk):
            rs = i * BLK
            re = rs + BLK
            if cfg == 2:
                cols = rows_all
            elif cfg == 1:
                cols = rows_all[:re]
            else:
                js = [j for j in range(i + 1) if keep[h, i, j] > 0.5]
                cols = np.concatenate([np.arange(j * BLK, (j + 1) * BLK) for j in js])
            S = Qf[h, rs:re] @ Kf[kg][cols].T * scale
            if cfg != 2:
                S = np.where(rows_all[rs:re, None] >= cols[None, :], S, -np.inf)
            mx = S.max(axis=-1, keepdims=True)
            P = np.exp(S - mx)
            P /= P.sum(axis=-1, keepdims=True)
            O[h, rs:re] = P @ Vf[kg][cols]
    return O


def cmd_gen(args):
    Q, K, V, keep, m, cfg, scale = make_inputs(args.case, args.seed)
    d = args.dir
    os.makedirs(d, exist_ok=True)
    Q.tofile(os.path.join(d, "q.bin"))
    K.tofile(os.path.join(d, "k.bin"))
    V.tofile(os.path.join(d, "v.bin"))
    keep.tofile(os.path.join(d, "keep.bin"))
    m.tofile(os.path.join(d, "mask.bin"))
    np.array([cfg], np.int32).tofile(os.path.join(d, "cfg.bin"))
    ref = reference(Q, K, V, keep, cfg, scale)
    ref.astype(np.float32).tofile(os.path.join(d, "ref.bin"))
    Hq, L, _ = Q.shape
    meta = dict(case=args.case, Hq=int(Hq), Hkv=int(K.shape[0]), L=int(L), D=D, cfg=int(cfg))
    with open(os.path.join(d, "meta.txt"), "w") as f:
        f.write(f"{meta['Hq']} {meta['Hkv']} {meta['L']} {meta['D']} {meta['cfg']}\n")
    dens = keep.sum() / max(sum(range(1, keep.shape[1] + 1)) * keep.shape[0], 1)
    print(json.dumps({"gen": meta, "keep_density": float(dens),
                      "ref_absmax": float(np.abs(ref).max())}))
    return 0


def cmd_check(args):
    d = args.dir
    with open(os.path.join(d, "meta.txt")) as f:
        Hq, Hkv, L, Dd, cfg = [int(x) for x in f.read().split()]
    ref = np.fromfile(os.path.join(d, "ref.bin"), np.float32).reshape(Hq, L, Dd)
    out = np.fromfile(os.path.join(d, "out.bin"), np.float16).reshape(Hq, L, Dd).astype(np.float32)
    diff = np.abs(out - ref)
    scale_ref = max(float(np.abs(ref).max()), 1e-9)
    res = dict(case=args.case, shape=[Hq, Hkv, L, Dd], cfg=cfg,
               maxabs=float(diff.max()), maxrel=float(diff.max() / scale_ref),
               meanabs=float(diff.mean()), ref_absmax=scale_ref,
               nan_out=int(np.isnan(out).sum()), inf_out=int(np.isinf(out).sum()))
    res["pass"] = (res["maxrel"] < args.tol) and res["nan_out"] == 0
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "check", "cases"])
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--dir", default="/root/p2_ascendc/sfa_work")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=5e-3)
    args = ap.parse_args(argv)
    if args.cmd == "cases":
        print(json.dumps(CASES, indent=2))
        return 0
    return cmd_gen(args) if args.cmd == "gen" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
