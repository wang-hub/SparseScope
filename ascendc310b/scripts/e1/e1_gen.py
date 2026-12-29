#!/usr/bin/env python3
"""E1 基线：按 (L, Hq, Hkv, 密度, cfg) 生成 sfa_test 输入（板端运行）。

与 p2_sfa_case.py 的区别：
  - 密度可参数化（dens = 非对角块被保留的比例），用于 L×s 扫描；
  - 默认不生成 ref（计时用），--ref 时用 numpy 生成参考（对拍用）。

用法:
  python3 e1_gen.py --L 16384 --Hq 8 --Hkv 8 --dens 0.5 --cfg 2 --dir /root/sfa/e1/case
  python3 e1_gen.py ... --ref          # 额外写 ref.bin（慢）
"""
import argparse
import os

import numpy as np

BLK = 128
D = 128


def build_keep(Hq, nblk, dens, seed):
    rng = np.random.default_rng(seed)
    keep = np.zeros((Hq, nblk, nblk), np.float16)
    for h in range(Hq):
        for i in range(nblk):
            keep[h, i, i] = 1.0  # 对角块必留
            for j in range(i):
                if rng.random() < dens:
                    keep[h, i, j] = 1.0
    return keep


def reference(Q, K, V, keep, cfg, scale):
    Hq, L, _ = Q.shape
    Hkv = K.shape[0]
    g = Hq // Hkv
    nblk = L // BLK
    Qf, Kf, Vf = Q.astype(np.float32), K.astype(np.float32), V.astype(np.float32)
    O = np.zeros((Hq, L, D), np.float32)
    rows_all = np.arange(L)
    for h in range(Hq):
        kg = h // g
        for i in range(nblk):
            rs, re = i * BLK, (i + 1) * BLK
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--Hq", type=int, default=1)
    ap.add_argument("--Hkv", type=int, default=1)
    ap.add_argument("--dens", type=float, default=0.5)
    ap.add_argument("--cfg", type=int, default=0)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", action="store_true")
    a = ap.parse_args()

    L, Hq, Hkv = a.L, a.Hq, a.Hkv
    assert L % BLK == 0, "L 必须是 128 的倍数"
    assert Hq % Hkv == 0, "Hq 必须是 Hkv 的整数倍"
    os.makedirs(a.dir, exist_ok=True)
    rng = np.random.default_rng(1000 + a.seed)
    scale = 1.0 / np.sqrt(D)
    Q = (rng.standard_normal((Hq, L, D)) * scale).astype(np.float16)
    K = (rng.standard_normal((Hkv, L, D)) * scale).astype(np.float16)
    V = rng.standard_normal((Hkv, L, D)).astype(np.float16)
    nblk = L // BLK
    keep = build_keep(Hq, nblk, a.dens, 7 + a.seed)
    r = np.arange(BLK)
    m = np.where(r[:, None] >= r[None, :], 0.0, -3.0e38).astype(np.float32)

    Q.tofile(os.path.join(a.dir, "q.bin"))
    K.tofile(os.path.join(a.dir, "k.bin"))
    V.tofile(os.path.join(a.dir, "v.bin"))
    keep.tofile(os.path.join(a.dir, "keep.bin"))
    m.tofile(os.path.join(a.dir, "mask.bin"))
    np.array([a.cfg], np.int32).tofile(os.path.join(a.dir, "cfg.bin"))
    with open(os.path.join(a.dir, "meta.txt"), "w") as f:
        f.write(f"{Hq} {Hkv} {L} {D} {a.cfg}\n")

    if a.ref:
        ref = reference(Q, K, V, keep, a.cfg, scale)
        ref.astype(np.float32).tofile(os.path.join(a.dir, "ref.bin"))

    dens_real = float(keep.sum()) / max(sum(range(1, nblk + 1)) * Hq, 1)
    print(f"gen L={L} Hq={Hq} Hkv={Hkv} cfg={a.cfg} dens_target={a.dens} "
          f"dens_real={dens_real:.3f} ref={a.ref}")


if __name__ == "__main__":
    main()
