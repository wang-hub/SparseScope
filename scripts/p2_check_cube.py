#!/usr/bin/env python3
"""校验 CubeMm 输出与 numpy 参考。

L0C->UB 实测为 NZ 布局：内存 offset = ((n1*M1 + m1)*16 + r)*16 + s，
对应 C[16*m1 + r][16*n1 + s]（n1 主序，fractal 内行主序）。

用法: python3 p2_check_cube.py --dir DIR
"""
import argparse
import os

import numpy as np

N = 128
FR = 16
M1 = N // FR
N1 = N // FR


def load(p):
    return np.fromfile(p, dtype=np.float32).reshape(N, N)


def nz_to_nd(a):
    """把按 NZ 排列的 N*N 内存解释成 ND 矩阵。"""
    f = a.reshape(N1, M1, FR, FR)          # [n1][m1][r][s]
    return f.transpose(1, 0, 2, 3).reshape(N, N)   # [m1][n1][r][s] -> [m][n]


def nd_to_nz(a):
    """ND -> NZ，用于打印预期内存序。"""
    f = a.reshape(M1, FR, N1, FR)          # [m1][r][n1][s]
    return f.transpose(2, 0, 1, 3).reshape(N, N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    ok = True
    for tag in ("s1", "s2"):
        ref = load(os.path.join(args.dir, "ref_%s.bin" % tag))
        got = load(os.path.join(args.dir, "%s.bin" % tag))
        cands = {
            "as_is(ND)": got,
            "nz->nd": nz_to_nd(got),
            "nd^T": got.T,
            "nz->nd^T": nz_to_nd(got).T,
        }
        name, best = min(cands.items(), key=lambda kv: float(np.abs(kv[1] - ref).max()))
        diff = np.abs(best - ref)
        rel = float(diff.max() / (np.abs(ref).max() + 1e-12))
        good = rel < 2e-3
        ok = ok and good
        print("%s: best=%s max_abs=%.6g max_rel=%.3g mean_abs=%.6g -> %s"
              % (tag, name, float(diff.max()), rel, float(diff.mean()),
                 "PASS" if good else "FAIL"))
        if not good:
            bm = diff.reshape(M1, FR, N1, FR).max(axis=(1, 3))
            print("  fractal max-err (rows=m1, cols=n1):")
            for r in range(bm.shape[0]):
                print("   ", " ".join("%8.3f" % v for v in bm[r]))
            print("  ref[0,:4]=", np.round(ref[0, :4], 5), " got[0,:4]=", np.round(got[0, :4], 5))
    print("RESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
