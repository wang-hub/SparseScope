#!/usr/bin/env python3
"""CubeMm 配方扫描：按 cfg 列表逐个跑，比较 s1/s2 与 numpy 参考。

cfg 语义（见 cube_mm.cpp）:
  0      两路都跑（s1 = a@bnk^T，s2 = a@bkn）
  10     只跑 s2
  20     只跑 s1
  98     入口级空内核（验证 launch）
  190    读 tiling + InitBuffer 后直接返回

容器内用法:
  python3 p2_sweep_cube.py --dir DIR --bin BIN [--cfgs 0,10,20] [--verbose]
"""
import argparse
import os
import subprocess

import numpy as np

N = 128
FR = 16
M1 = N // FR
N1 = N // FR


def nz_to_nd(a):
    """NZ 内存([n1][m1][r][s]) -> ND 矩阵。"""
    return a.reshape(N1, M1, FR, FR).transpose(1, 2, 0, 3).reshape(N, N)


def rel(got, ref):
    return float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--cfgs", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)

    rng = np.random.default_rng(3)
    a = rng.standard_normal((N, N)).astype(np.float16)
    bkn = rng.standard_normal((N, N)).astype(np.float16)
    bnk = np.ascontiguousarray(bkn.T)
    a.tofile(os.path.join(args.dir, "a.bin"))
    bkn.tofile(os.path.join(args.dir, "bkn.bin"))
    bnk.tofile(os.path.join(args.dir, "bnk.bin"))

    ref_s1 = a.astype(np.float32) @ bnk.astype(np.float32).T   # = a @ bkn
    ref_s2 = a.astype(np.float32) @ bkn.astype(np.float32)

    print("cfg  s1_rel   s2_rel   note")
    for cfg in [int(x) for x in args.cfgs.split(",") if x.strip()]:
        for f in ("s1.bin", "s2.bin"):
            p = os.path.join(args.dir, f)
            if os.path.exists(p):
                os.remove(p)
        r = subprocess.run([args.bin, "a.bin", "bkn.bin", "bnk.bin", "s1.bin", "s2.bin", str(cfg)],
                           cwd=args.dir, capture_output=True, text=True)
        if args.verbose:
            print("--- cfg=%d rc=%d ---" % (cfg, r.returncode))
            print(r.stdout.strip())
            if r.stderr.strip():
                print("stderr:", r.stderr.strip()[-500:])

        e1 = e2 = float("nan")
        if os.path.exists(os.path.join(args.dir, "s1.bin")):
            s1 = np.fromfile(os.path.join(args.dir, "s1.bin"), dtype=np.float32).reshape(N, N)
            e1 = rel(nz_to_nd(s1), ref_s1)
        if os.path.exists(os.path.join(args.dir, "s2.bin")):
            s2 = np.fromfile(os.path.join(args.dir, "s2.bin"), dtype=np.float32).reshape(N, N)
            e2 = rel(nz_to_nd(s2), ref_s2)

        note = []
        if e1 == e1 and e1 < 2e-3:
            note.append("S1_OK")
        if e2 == e2 and e2 < 2e-3:
            note.append("S2_OK")
        if r.returncode != 0:
            note.append("rc=%d" % r.returncode)
        print("%3d  %7.3g  %7.3g   %s" % (cfg, e1, e2, " ".join(note)))


if __name__ == "__main__":
    main()
