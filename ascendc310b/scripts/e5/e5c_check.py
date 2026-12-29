#!/usr/bin/env python3
"""E5-c 本地对拍：kernel out.bin(fp16) vs 本地 fp32 稀疏参考 ref.bin。

用法：
    python e5c_check.py --case-dir <dir> --ref <ref.bin> --out <out.bin> [--tol 5e-3]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=5e-3)
    a = ap.parse_args()

    with open(os.path.join(a.case_dir, "meta.txt")) as f:
        Hq, Hkv, L, D, cfg = [int(x) for x in f.read().split()]
    ref = np.fromfile(a.ref, np.float32).reshape(Hq, L, D)
    out = np.fromfile(a.out, np.float16).reshape(Hq, L, D).astype(np.float32)

    diff = np.abs(out - ref)
    denom = max(float(np.abs(ref).max()), 1e-9)
    maxrel = float(diff.max() / denom)
    # relL2：整张量相对 L2，削弱单点离群
    relL2 = float(np.sqrt((diff.astype(np.float64) ** 2).sum()) /
                  max(np.sqrt((ref.astype(np.float64) ** 2).sum()), 1e-9))
    res = {
        "shape": [Hq, Hkv, L, D], "cfg": cfg,
        "maxabs": float(diff.max()), "maxrel": maxrel, "relL2": relL2,
        "meanabs": float(diff.mean()), "ref_absmax": denom,
        "nan_out": int(np.isnan(out).sum()), "inf_out": int(np.isinf(out).sum()),
    }
    res["pass"] = bool(maxrel < a.tol and res["nan_out"] == 0 and res["inf_out"] == 0)
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
