#!/usr/bin/env python3
"""E3 趋势对照：在 310P 侧按 310B E1 的同一网格生成合成用例（随机 Q/K/V + 密度 keep）。

网格与 EXP-20261127-04_b310_e1_baseline/e1_results.csv 一致：
    L ∈ {2048,4096,8192,16384}, BH=8 (Hq=Hkv=8), D=128
    cfg=1 (dense) + cfg=0, s ∈ {1.0,0.5,0.3,0.2,0.1}
用途仅为计时趋势，不做数值判据（数值一致性已由 E5-c 真实用例完成）。

输出：<out>/case_L{L}_cfg{cfg}_s{int(s*100)}/{meta.txt,q,k,v,keep,mask,cfg.bin}
      <out>/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

BLK = 128
D = 128


def build_keep(nb, dens, rng):
    keep = np.zeros((nb, nb), dtype=bool)
    for i in range(nb):
        cand = np.arange(i + 1)
        kk = max(2, int(round(dens * (i + 1))))
        kk = min(kk, cand.size)
        pick = rng.choice(cand, size=kk, replace=False)
        keep[i, pick] = True
        keep[i, 0] = True
        keep[i, i] = True
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--Ls", default="2048,4096,8192,16384")
    ap.add_argument("--dens", default="1.0,0.5,0.3,0.2,0.1")
    ap.add_argument("--Hq", type=int, default=8)
    ap.add_argument("--Hkv", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()

    Ls = [int(x) for x in a.Ls.split(",")]
    denss = [float(x) for x in a.dens.split(",")]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    r = np.arange(BLK)
    mask = np.where(r[:, None] >= r[None, :], 0.0, -3.0e38).astype(np.float32)

    for L in Ls:
        nb = L // BLK
        rng = np.random.default_rng(a.seed + L)
        q = (rng.standard_normal((a.Hq, L, D)) * 0.5).astype(np.float16)
        k = (rng.standard_normal((a.Hkv, L, D)) * 0.5).astype(np.float16)
        v = (rng.standard_normal((a.Hkv, L, D)) * 0.5).astype(np.float16)

        jobs = [(1, 1.0)]
        jobs += [(0, s) for s in denss]
        for cfg, s in jobs:
            name = "case_L%d_cfg%d_s%02d" % (L, cfg, int(round(s * 100)))
            d = os.path.join(a.out, name)
            os.makedirs(d, exist_ok=True)
            q.tofile(os.path.join(d, "q.bin"))
            k.tofile(os.path.join(d, "k.bin"))
            v.tofile(os.path.join(d, "v.bin"))
            if cfg == 1:
                keep = np.ones((a.Hq, nb, nb), dtype=bool)
                for i in range(nb):
                    keep[:, i, i + 1:] = False
            else:
                rngk = np.random.default_rng(a.seed + L * 7 + int(round(s * 100)))
                keep = np.stack([build_keep(nb, s, rngk) for _ in range(a.Hq)])
            keep.astype(np.float16).tofile(os.path.join(d, "keep.bin"))
            mask.tofile(os.path.join(d, "mask.bin"))
            np.array([cfg], np.int32).tofile(os.path.join(d, "cfg.bin"))
            with open(os.path.join(d, "meta.txt"), "w") as f:
                f.write("%d %d %d %d %d\n" % (a.Hq, a.Hkv, L, D, cfg))
            ncand = nb * (nb + 1) // 2
            dens_real = float(keep.sum()) / float(a.Hq * ncand)
            rows.append({"case": name, "L": L, "cfg": cfg, "dens_target": s,
                         "dens_real": round(dens_real, 4)})
            print(name, "dens_real=%.4f" % dens_real, flush=True)

    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
