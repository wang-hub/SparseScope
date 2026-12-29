#!/usr/bin/env python3
"""生成 CubeMm 冒烟输入与 numpy 参考输出（128x128x128 fp16 -> fp32）。

a:    [128,128] fp16 随机
bkn:  [128,128] fp16，语义为 B[K,N] 连续
bnk:  [128,128] fp16，语义为 B[N,K] 连续（即 bnk = bkn.T）

参考:
  s1 = a @ bkn
  s2 = a @ bkn
用法: python3 p2_gen_cube_inputs.py --out DIR [--seed 0]
"""
import argparse
import os

import numpy as np

N = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    a = rng.standard_normal((N, N)).astype(np.float16)
    bkn = rng.standard_normal((N, N)).astype(np.float16)
    bnk = np.ascontiguousarray(bkn.T)

    # 参考用 fp32 计算，贴近 Cube 的 fp32 累加
    s1 = a.astype(np.float32) @ bkn.astype(np.float32)
    s2 = a.astype(np.float32) @ bnk.astype(np.float32).T

    a.tofile(os.path.join(args.out, "a.bin"))
    bkn.tofile(os.path.join(args.out, "bkn.bin"))
    bnk.tofile(os.path.join(args.out, "bnk.bin"))
    s1.astype(np.float32).tofile(os.path.join(args.out, "ref_s1.bin"))
    s2.astype(np.float32).tofile(os.path.join(args.out, "ref_s2.bin"))

    print("gen ok: a=%s bkn=%s bnk=%s" % (a.shape, bkn.shape, bnk.shape))
    print("ref s1[0,:3]=%s" % s1[0, :3])
    print("ref s2[0,:3]=%s" % s2[0, :3])


if __name__ == "__main__":
    main()
