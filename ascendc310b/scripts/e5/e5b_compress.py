#!/usr/bin/env python3
"""E5-b：Qwen2.5-1.5B 真实 Q/K/V 上的块稀疏可压缩性曲线。

maxrel 口径与 kernel 测试一致：max|O_sparse - O_dense| / max|O_dense|；
另报相对 L2 误差以削弱单点离群的影响。
块重要性用 softmax 质量（每个 query 块分给各 key 块的注意力概率之和），
按 top-k 保留 KV 块（sink 块 + 对角块必留），在保留块上重归一化 softmax。

用法：python e5b_compress.py <e5a_dir> [out_csv]
"""
import sys
import os
import numpy as np

B = 128  # 块大小，与 kernel BLK=128 对齐


def softmax_lastdim(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def causal_S(Q, K, scale):
    L = Q.shape[0]
    S = (Q @ K.T) * scale
    causal = np.tril(np.ones((L, L), dtype=bool))
    return np.where(causal, S, -np.inf), causal


def block_mass(P, nb, L):
    pad = nb * B - L
    if pad:
        P = np.pad(P, ((0, pad), (0, pad)))
    return P.reshape(nb, B, nb, B).sum(axis=(1, 3))  # (nb,nb) 注意力质量


def sparse_out(S, V, keep, causal):
    L = S.shape[0]
    bi = np.arange(L) // B
    allowed = keep[bi][:, bi] & causal
    Sm = np.where(allowed, S, -np.inf)
    return softmax_lastdim(Sm) @ V


def real_keep(imp, nb, kk):
    tri = np.tril(np.ones((nb, nb), dtype=bool))
    keep = np.zeros((nb, nb), dtype=bool)
    for i in range(nb):
        cand = np.where(tri[i])[0]
        order = cand[np.argsort(-imp[i, cand])]
        keep[i, order[:min(kk, cand.size)]] = True
        keep[i, 0] = True  # sink
        keep[i, i] = True  # diagonal
    return keep


def rand_keep(nb, kk, rng):
    keep = np.zeros((nb, nb), dtype=bool)
    for i in range(nb):
        cand = np.arange(i + 1)
        base = {0, i}
        rest = np.setdiff1d(cand, list(base))
        extra = max(0, kk - len(base))
        if extra > 0 and rest.size:
            pick = rng.choice(rest, size=min(extra, rest.size), replace=False)
            base.update(int(x) for x in pick)
        keep[i, list(base)] = True
    return keep


def run_case(q, k, v, rhos, rng):
    q = q.astype(np.float32); k = k.astype(np.float32); v = v.astype(np.float32)
    HQ, L, D = q.shape
    HKV = k.shape[0]; g = HQ // HKV
    scale = 1.0 / np.sqrt(D)
    nb = (L + B - 1) // B

    # pass1：稠密输出 + 块质量
    dense, imp = [], []
    refmax = 0.0
    for h in range(HQ):
        kh = h // g
        S, causal = causal_S(q[h], k[kh], scale)
        P = softmax_lastdim(S)
        dh = P @ v[kh]
        dense.append(dh)
        imp.append(block_mass(P, nb, L))
        refmax = max(refmax, float(np.abs(dh).max()))
    dense = np.stack(dense)
    ref_l2 = float(np.sqrt((dense.astype(np.float64) ** 2).sum()))

    res = {}
    for rho in rhos:
        kk = min(nb, max(2, int(round(rho * nb))))
        md_r = md_n = 0.0
        sd_r = sd_n = 0.0
        for h in range(HQ):
            kh = h // g
            S, causal = causal_S(q[h], k[kh], scale)
            # real
            O = sparse_out(S, v[kh], real_keep(imp[h], nb, kk), causal)
            diff = O - dense[h]
            md_r = max(md_r, float(np.abs(diff).max()))
            sd_r += float((diff.astype(np.float64) ** 2).sum())
            # random
            Or = sparse_out(S, v[kh], rand_keep(nb, kk, rng), causal)
            diffr = Or - dense[h]
            md_n = max(md_n, float(np.abs(diffr).max()))
            sd_n += float((diffr.astype(np.float64) ** 2).sum())
        res[rho] = (md_r / refmax, np.sqrt(sd_r) / ref_l2,
                    md_n / refmax, np.sqrt(sd_n) / ref_l2)
    return res, refmax


def main():
    d = sys.argv[1]
    out_csv = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, "e5b_curve.csv")
    rhos = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]
    lines = ["layer,L,rho,real_maxrel,real_relL2,rand_maxrel,rand_relL2"]
    print("%-5s %-5s %-5s | %-11s %-11s | %-11s %-11s" %
          ("layer", "L", "rho", "real_max", "real_L2", "rand_max", "rand_L2"))
    for layer in (0, 13, 27):
        for L in (2048, 4096):
            qp = os.path.join(d, "q_l%d_L%d.npy" % (layer, L))
            if not os.path.exists(qp):
                continue
            q = np.load(qp); k = np.load(os.path.join(d, "k_l%d_L%d.npy" % (layer, L)))
            v = np.load(os.path.join(d, "v_l%d_L%d.npy" % (layer, L)))
            rng = np.random.default_rng(1234 + layer * 10 + L)
            res, refmax = run_case(q, k, v, rhos, rng)
            for rho in rhos:
                rm, rl, nm, nl = res[rho]
                print("%-5d %-5d %-5.2f | %-11.3e %-11.3e | %-11.3e %-11.3e" %
                      (layer, L, rho, rm, rl, nm, nl))
                lines.append("%d,%d,%.2f,%.4e,%.4e,%.4e,%.4e" % (layer, L, rho, rm, rl, nm, nl))
            print("  [ref max|dense|=%.3f]" % refmax, flush=True)
    open(out_csv, "w").write("\n".join(lines) + "\n")
    print("WROTE", out_csv)


if __name__ == "__main__":
    main()
