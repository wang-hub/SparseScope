#!/usr/bin/env python3
"""E3 跨平台一致性：310P 侧用与 310B E5-c 完全相同的用例目录跑 SFA，输出 out.bin 与数值对照。

用例目录（由 310B E5-c 生成，格式两平台一致）：
    meta.txt  -> "Hq Hkv L D cfg"
    q.bin (Hq,L,D) fp16 | k.bin v.bin (Hkv,L,D) fp16
    keep.bin (Hq,nb,nb) fp16 | mask.bin (128,128) fp32 | cfg.bin int32[1]
    ref.bin (Hq,L,D) fp32  （可选，本地 fp32 稀疏参考）

用法（310P 容器内，已 source set_env.sh 且 ASCEND_CUSTOM_OPP_PATH 指向 SFA 安装目录）
    python3 e3_p310_run.py --case-dir <dir> [--iters 5 --warmup 1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
from p3_sfa import SparseFlashAttn  # noqa: E402

BLK = 128


def load_case(d):
    with open(os.path.join(d, "meta.txt")) as f:
        Hq, Hkv, L, D, cfg = [int(x) for x in f.read().split()]
    nb = (L + BLK - 1) // BLK

    def rd(name, dt, shape):
        return np.fromfile(os.path.join(d, name), dt).reshape(shape)

    q = torch.from_numpy(rd("q.bin", np.float16, (Hq, L, D))).npu()
    k = torch.from_numpy(rd("k.bin", np.float16, (Hkv, L, D))).npu()
    v = torch.from_numpy(rd("v.bin", np.float16, (Hkv, L, D))).npu()
    keep = torch.from_numpy(rd("keep.bin", np.float16, (Hq, nb, nb))).npu()
    mask = torch.from_numpy(rd("mask.bin", np.float32, (BLK, BLK))).npu()
    cfg_t = torch.from_numpy(rd("cfg.bin", np.int32, (1,))).npu()
    return (Hq, Hkv, L, D, cfg, nb), (q, k, v, keep, mask, cfg_t)


def maxrel(out, ref):
    diff = np.abs(out - ref)
    denom = max(float(np.abs(ref).max()), 1e-9)
    relL2 = float(np.sqrt((diff.astype(np.float64) ** 2).sum()) /
                  max(np.sqrt((ref.astype(np.float64) ** 2).sum()), 1e-9))
    return {"maxabs": float(diff.max()), "maxrel": float(diff.max() / denom),
            "relL2": relL2, "meanabs": float(diff.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()

    torch.npu.set_device(0)
    (Hq, Hkv, L, D, cfg, nb), (q, k, v, keep, mask, cfg_t) = load_case(a.case_dir)
    op = SparseFlashAttn()

    for _ in range(a.warmup):
        op(q, k, v, keep, mask, cfg_t)
    torch.npu.synchronize()
    ts = []
    out = None
    for _ in range(a.iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        out = op(q, k, v, keep, mask, cfg_t)
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)

    out_np = out.float().cpu().numpy()
    res = {"case_dir": os.path.basename(a.case_dir.rstrip("/")),
           "shape": [Hq, Hkv, L, D], "cfg": cfg, "nb": nb,
           "ms_median": round(float(np.median(ts)), 3),
           "ms_runs": [round(x, 3) for x in ts],
           "nan": int(np.isnan(out_np).sum()), "inf": int(np.isinf(out_np).sum())}

    ref_p = os.path.join(a.case_dir, "ref.bin")
    if os.path.isfile(ref_p):
        ref = np.fromfile(ref_p, np.float32).reshape(Hq, L, D)
        res["numeric"] = maxrel(out_np, ref)

    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        out_np.astype(np.float16).tofile(os.path.join(a.out_dir, "out_310p.bin"))
        json.dump(res, open(os.path.join(a.out_dir, "e3_310p.json"), "w", encoding="utf-8"), indent=1)

    print(json.dumps(res, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
