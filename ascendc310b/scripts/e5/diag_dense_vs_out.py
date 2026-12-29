#!/usr/bin/env python3
"""诊断：out.bin 到底等于稠密还是稀疏参考。"""
import os
import sys

import numpy as np

B = 128
D = 128


def main():
    e5a = sys.argv[1]
    out_path = sys.argv[2]
    layer, L = int(sys.argv[3]), int(sys.argv[4])

    q = np.load(os.path.join(e5a, "q_l%d_L%d.npy" % (layer, L))).astype(np.float32)
    k = np.load(os.path.join(e5a, "k_l%d_L%d.npy" % (layer, L))).astype(np.float32)
    v = np.load(os.path.join(e5a, "v_l%d_L%d.npy" % (layer, L))).astype(np.float32)
    Hq, L, _ = q.shape
    Hkv = k.shape[0]
    g = Hq // Hkv
    nb = L // B
    scale = 1.0 / np.sqrt(D)
    out = np.fromfile(out_path, np.float16).reshape(Hq, L, D).astype(np.float32)

    rows = np.arange(B)[:, None]
    maxdiff_dense = 0.0
    refmax = 0.0
    for h in range(Hq):
        kf, vf, qf = k[h // g], v[h // g], q[h]
        O = np.zeros((L, D), np.float32)
        for i in range(nb):
            rs, re = i * B, (i + 1) * B
            S = qf[rs:re] @ kf[:re].T * scale
            S = np.where(rows + rs >= np.arange(re)[None, :], S, -np.inf)
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            O[rs:re] = P @ vf[:re]
        d = np.abs(out[h] - O)
        maxdiff_dense = max(maxdiff_dense, float(d.max()))
        refmax = max(refmax, float(np.abs(O).max()))

    print("out vs DENSE: maxabs=%.4e maxrel=%.4e ref_absmax=%.4f"
          % (maxdiff_dense, maxdiff_dense / refmax, refmax))


if __name__ == "__main__":
    main()
