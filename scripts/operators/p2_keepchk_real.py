#!/usr/bin/env python3
"""真实模型数据上 keep 语义对拍：kernel keep.bin vs numpy 参考（同一份 score.bin）

用于区分「密度偏离标定」是 kernel 选块逻辑问题，还是 numpy 参考/标定口径问题。
用法: python3 p2_keepchk_real.py --dir <layerDir> --tags d010,d020,d030
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2_gen_bs_inputs import select  # noqa: E402

HQ, NBLK = 28, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tags", default="d010,d020,d030")
    args = ap.parse_args()

    print("| tag | kernel密度 | 参考密度 | 失配块 | 非因果非零 |")
    print("|---|---:|---:|---:|---:|")
    for tag in args.tags.split(","):
        sp = os.path.join(args.dir, f"score_{tag}.bin")
        kp = os.path.join(args.dir, f"keep_{tag}.bin")
        tp = os.path.join(args.dir, f"tau_{tag}.bin")
        if not (os.path.exists(sp) and os.path.exists(kp)):
            print(f"| {tag} | SKIP | | | |")
            continue
        score = np.fromfile(sp, dtype=np.float32, count=HQ * NBLK * NBLK).reshape(HQ, NBLK, NBLK)
        keep = np.fromfile(kp, dtype=np.float16, count=HQ * NBLK * NBLK).reshape(HQ, NBLK, NBLK)
        tau = np.fromfile(tp, dtype=np.float16, count=HQ)
        ref = select(score, tau)
        causal = np.tril(np.ones((NBLK, NBLK), dtype=bool))[None].repeat(HQ, 0)
        dk = float(keep.astype(np.float32)[causal].sum()) / causal.sum()
        dr = float(ref.astype(np.float32)[causal].sum()) / causal.sum()
        mism = int(((keep > 0.5) != (ref > 0.5))[causal].sum())
        upper = int((keep.astype(np.float32)[~causal] != 0).sum())
        print(f"| {tag} | {dk:.4f} | {dr:.4f} | {mism} | {upper} |")


if __name__ == "__main__":
    main()
