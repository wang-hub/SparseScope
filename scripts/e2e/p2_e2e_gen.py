#!/usr/bin/env python3
"""P2.4 冒烟用：合成 (Hq,L,D) Q/K/V，块尺度沿 j 指数衰减，保证块分数有强弱结构。

只用于验证 28 head × 16K 的链路与计时，不用于精度结论。

用法:
    python3 p2_e2e_gen.py --out /root/p2_e2e/smoke/layer00 --Hq 28 --Hkv 4 --L 16384 \
        --density 0.30 --spread 3.0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

BLK = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--Hq", type=int, default=28)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--spread", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    nb = args.L // BLK
    decay = np.exp(-args.spread * np.arange(nb) / nb).astype(np.float32)  # 近块强、远块弱
    q = (rng.standard_normal((args.Hq, args.L, args.D)) * 0.1).astype(np.float16)
    k = np.empty((args.Hkv, args.L, args.D), np.float16)
    v = np.empty_like(k)
    for g in range(args.Hkv):
        k[g] = (rng.standard_normal((args.L, args.D)) * decay.repeat(BLK)[:, None]).astype(np.float16)
        v[g] = rng.standard_normal((args.L, args.D)).astype(np.float16)

    os.makedirs(args.out, exist_ok=True)
    q.tofile(os.path.join(args.out, "q.bin"))
    k.tofile(os.path.join(args.out, "k.bin"))
    v.tofile(os.path.join(args.out, "v.bin"))
    np.full(args.Hq, 0.6, np.float16).tofile(os.path.join(args.out, "tau_d030.bin"))
    print(json.dumps({"out": args.out, "shape": [args.Hq, args.Hkv, args.L, args.D]}))


if __name__ == "__main__":
    main()
