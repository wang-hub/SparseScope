#!/usr/bin/env python3
"""BlockRerankSelect 输入生成（板端容器内跑，纯 numpy）。

产物（全部 row-major 连续）：
  q.bin    (Hq, L, D) fp16
  k.bin    (Hkv, L, D) fp16
  cand.bin (Hq, nQblk, nBlk) fp16  0/1
  cfg.bin  int32[2] = [kMin, density*1e4]
  meta.txt 逐行 key value
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq", type=int, default=28)
    ap.add_argument("--hkv", type=int, default=4)
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--density", type=float, default=0.2)
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--cand-p", type=float, default=0.5,
                    help="候选表里 1 的比例；>=1 表示全 1（全量精确扫描）")
    ap.add_argument("--spread", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    assert a.L % 128 == 0 and a.hq % a.hkv == 0
    nblk = a.L // 128
    rng = np.random.default_rng(a.seed)

    q = (rng.standard_normal((a.hq, a.L, a.D)) * a.spread).astype(np.float16)
    k = (rng.standard_normal((a.hkv, a.L, a.D)) * a.spread).astype(np.float16)
    if a.cand_p >= 1.0:
        cand = np.ones((a.hq, nblk, nblk), np.float16)
    else:
        cand = (rng.random((a.hq, nblk, nblk)) < a.cand_p).astype(np.float16)
    cfg = np.array([a.kmin, int(round(a.density * 1e4))], np.int32)

    os.makedirs(a.out, exist_ok=True)
    q.tofile(os.path.join(a.out, "q.bin"))
    k.tofile(os.path.join(a.out, "k.bin"))
    cand.tofile(os.path.join(a.out, "cand.bin"))
    cfg.tofile(os.path.join(a.out, "cfg.bin"))
    with open(os.path.join(a.out, "meta.txt"), "w") as f:
        f.write(f"hq {a.hq}\nhkv {a.hkv}\nL {a.L}\nD {a.D}\n")
        f.write(f"density {a.density}\nkmin {a.kmin}\ncand_p {a.cand_p}\n")
    print(f"gen done: Hq={a.hq} Hkv={a.hkv} L={a.L} nblk={nblk} "
          f"cand_p={a.cand_p} density={a.density} -> {a.out}")


if __name__ == "__main__":
    main()
