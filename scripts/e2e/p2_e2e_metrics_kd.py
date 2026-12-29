#!/usr/bin/env python3
"""用自研 kernel 的稠密口径（cfg=1）作为参考，计算稀疏输出的精度指标

层 27 的 npu_prompt_flash_attention 输出为 NaN（fp16 softmax 溢出），无法作为参考。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

BLK = 128


def load(path, shape, dtype):
    n = int(np.prod(shape))
    a = np.fromfile(path, dtype=dtype, count=n)
    if a.size != n:
        raise RuntimeError(f"{path}: got {a.size} want {n}")
    return a.reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--Hq", type=int, default=28)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--ref", default="out_kdense.bin")
    ap.add_argument("--tags", default="d010,d020,d030")
    args = ap.parse_args()

    d = args.dir
    Hq, L, D = args.Hq, args.L, args.D
    nb = L // BLK
    ref = load(os.path.join(d, args.ref), (Hq, L, D), np.float16).astype(np.float32)
    print(f"ref={args.ref} nan={np.isnan(ref).sum()} inf={np.isinf(ref).sum()} maxabs={np.nanmax(np.abs(ref)):.4f}")
    scale = max(float(np.nanmax(np.abs(ref))), 1e-9)
    out = {}
    for t in args.tags.split(","):
        s = load(os.path.join(d, f"out_{t}.bin"), (Hq, L, D), np.float16).astype(np.float32)
        keep = load(os.path.join(d, f"keep_{t}.bin"), (Hq, nb, nb), np.float16) > 0.5
        causal = np.broadcast_to(np.tril(np.ones((nb, nb), bool))[None], keep.shape)
        diff = np.abs(s - ref)
        cos = [float(s[h].ravel().astype(np.float64) @ ref[h].ravel().astype(np.float64) /
                     (np.linalg.norm(s[h]) * np.linalg.norm(ref[h]) + 1e-30)) for h in range(Hq)]
        r = {
            "tag": t, "density_global": round(float(keep[causal].mean()), 4),
            "cos_mean": round(float(np.mean(cos)), 6), "cos_min": round(float(np.min(cos)), 6),
            "maxrel": float(diff.max() / scale), "meanabs": float(diff.mean()),
            "nan": int(np.isnan(s).sum()), "inf": int(np.isinf(s).sum()),
        }
        out[t] = r
        print(json.dumps(r))
    with open(os.path.join(d, "metrics_vs_kdense.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
