#!/usr/bin/env python3
"""P2.4 端到端评估：稠密 PFA 参考 + fp32 抽样参考 + 精度指标

两个子命令：

dense   —— 读 layerXX/{q,k,v}.bin，跑 npu_prompt_flash_attention 稠密因果（计时），
           落 out_dense.npy；同时对抽样的 4 个 query 块算 fp32 参考输出与逐块注意力质量。
metrics —— 读 kernel 产出的 keep.bin / out_sparse.bin，与 dense 产物比较：
           全量相对误差、抽样行 vs fp32 误差、选中块的注意力质量召回。

用法（容器内，已 source set_env.sh）:
    python3 p2_e2e_eval.py dense   --dir /root/p2_e2e/L16384/layer00
    python3 p2_e2e_eval.py metrics --dir /root/p2_e2e/L16384/layer00 \
        --keep keep_d030.bin --sparse out_d030.bin --tag d030
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

BLK = 128


def load_bin(path, shape, dtype):
    n = int(np.prod(shape))
    a = np.fromfile(path, dtype=dtype, count=n)
    if a.size != n:
        raise RuntimeError(f"{path}: got {a.size} want {n}")
    return a.reshape(shape)


def cmd_dense(args):
    import torch
    import torch_npu  # noqa: F401

    Hq, Hkv, L, D = args.Hq, args.Hkv, args.L, args.D
    d = args.dir
    q = load_bin(os.path.join(d, "q.bin"), (Hq, L, D), np.float16)
    k = load_bin(os.path.join(d, "k.bin"), (Hkv, L, D), np.float16)
    v = load_bin(os.path.join(d, "v.bin"), (Hkv, L, D), np.float16)

    dev = torch.device("npu:0")
    tq = torch.from_numpy(q).to(dev)
    tk = torch.from_numpy(k).to(dev)
    tv = torch.from_numpy(v).to(dev)
    causal = torch.from_numpy(np.triu(np.ones((L, L), dtype=bool), 1)).to(dev)
    scale = D ** -0.5
    # BSND 4 维（batch=1），与 EXP-10 标定时使用的调用形态一致
    tq4 = tq.unsqueeze(0).transpose(1, 2).contiguous()
    tk4 = tk.unsqueeze(0).transpose(1, 2).contiguous()
    tv4 = tv.unsqueeze(0).transpose(1, 2).contiguous()

    def pfa():
        return torch_npu.npu_prompt_flash_attention(
            tq4, tk4, tv4, atten_mask=causal, num_heads=Hq, num_key_value_heads=Hkv,
            input_layout="BSND", scale_value=scale, pre_tokens=L, sparse_mode=1)

    # 预热 3 次（含首次 TBE 编译），再计时 10 次
    for _ in range(3):
        o = pfa()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.iters):
        o = pfa()
    torch.npu.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / args.iters

    od = o[0].transpose(0, 1).contiguous().to(torch.float16).cpu().numpy()
    np.save(os.path.join(d, "out_dense.npy"), od)
    print(json.dumps({"dense_pfa_ms": round(float(ms), 3), "shape": [Hq, L, D]}))

    # ---- fp32 抽样参考：4 个 query 块（首/中/后/尾），逐 head 全行 softmax
    nb = L // BLK
    qblks = [0, nb // 3, 2 * nb // 3, nb - 1]
    rows = np.concatenate([np.arange(b * BLK, (b + 1) * BLK) for b in qblks])
    nr = rows.size
    g = Hq // Hkv
    out_ref = np.zeros((Hq, nr, D), np.float32)
    mass = np.zeros((Hq, nr, nb), np.float16)
    for h in range(Hq):
        qf = q[h, rows].astype(np.float32)                  # (nr,D)
        kf = k[h // g].astype(np.float32)                   # (L,D)
        vf = v[h // g].astype(np.float32)
        s = (qf @ kf.T) * scale                             # (nr,L)
        valid = rows[:, None] >= np.arange(L)[None, :]
        s = np.where(valid, s, -np.inf)
        s -= s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=-1, keepdims=True)
        out_ref[h] = p @ vf
        mass[h] = p.reshape(nr, nb, BLK).sum(-1).astype(np.float16)
        del s, p, qf, kf, vf

    np.savez_compressed(os.path.join(d, "ref_rows.npz"),
                        rows=rows, out_ref=out_ref.astype(np.float16),
                        mass=mass, out_pfa_rows=od[:, rows])
    print(json.dumps({"rows": rows.tolist()[:4] + ["..."] + rows.tolist()[-2:],
                      "n_rows": int(nr), "qblks": qblks}))
    return 0


def cmd_metrics(args):
    Hq, Hkv, L, D = args.Hq, args.Hkv, args.L, args.D
    d = args.dir
    nb = L // BLK
    keep = load_bin(os.path.join(d, args.keep), (Hq, nb, nb), np.float16) > 0.5
    out_s = load_bin(os.path.join(d, args.sparse), (Hq, L, D), np.float16).astype(np.float32)
    out_d = np.load(os.path.join(d, "out_dense.npy")).astype(np.float32)
    z = np.load(os.path.join(d, "ref_rows.npz"))
    rows, out_ref, mass = z["rows"], z["out_ref"].astype(np.float32), z["mass"].astype(np.float32)

    causal = np.broadcast_to(np.tril(np.ones((nb, nb), dtype=bool))[None], keep.shape)
    density = float(keep[causal].sum()) / float(causal.sum())

    # 选中块的注意力质量召回（抽样行）
    recall_h = []
    for h in range(Hq):
        m = mass[h]                                            # (nr,nb)
        sel = keep[h][rows // BLK] & (np.arange(nb)[None, :] <= (rows // BLK)[:, None])
        rec = (m * sel).sum(-1) / np.maximum(m.sum(-1), 1e-12)
        recall_h.append(float(rec.mean()))

    # 全量：稀疏 vs 稠密 PFA
    diff = np.abs(out_s - out_d)
    scale_ref = max(float(np.abs(out_d).max()), 1e-9)
    cos_h = []
    for h in range(Hq):
        a = out_s[h].ravel().astype(np.float64)
        b = out_d[h].ravel().astype(np.float64)
        cos_h.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))

    # 抽样行：稀疏 / 稠密 PFA 各自 vs fp32 参考
    es = np.abs(out_s[:, rows] - out_ref)
    ed = np.abs(out_d[:, rows] - out_ref)
    ref_scale = max(float(np.abs(out_ref).max()), 1e-9)

    res = {
        "tag": args.tag,
        "L": L,
        "density_global": round(density, 4),
        "recall_mass_rows": round(float(np.mean(recall_h)), 4),
        "recall_mass_head_min": round(float(np.min(recall_h)), 4),
        "recall_mass_head_max": round(float(np.max(recall_h)), 4),
        "vs_dense_maxabs": float(diff.max()),
        "vs_dense_maxrel": float(diff.max() / scale_ref),
        "vs_dense_meanabs": float(diff.mean()),
        "cos_vs_dense_mean": round(float(np.mean(cos_h)), 6),
        "cos_vs_dense_min": round(float(np.min(cos_h)), 6),
        "rows_sparse_vs_fp32_maxrel": float(es.max() / ref_scale),
        "rows_sparse_vs_fp32_meanabs": float(es.mean()),
        "rows_dense_vs_fp32_maxrel": float(ed.max() / ref_scale),
        "rows_dense_vs_fp32_meanabs": float(ed.mean()),
        "nan_sparse": int(np.isnan(out_s).sum()),
        "inf_sparse": int(np.isinf(out_s).sum()),
    }
    out_path = os.path.join(d, f"metrics_{args.tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dense", "metrics"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--Hq", type=int, default=28)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--keep", default="keep.bin")
    ap.add_argument("--sparse", default="out.bin")
    ap.add_argument("--tag", default="d000")
    args = ap.parse_args(argv)
    return cmd_dense(args) if args.cmd == "dense" else cmd_metrics(args)


if __name__ == "__main__":
    raise SystemExit(main())
