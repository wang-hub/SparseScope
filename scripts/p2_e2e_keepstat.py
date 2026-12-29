#!/usr/bin/env python3
"""keep 表统计：选中块数、全选 tile 数、以及相邻密度档的 IoU

用于解释 FA kernel 的耗时异常（静态分核下被最重的 tile 拖住）。
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np

BLK = 128
W = "/root/p2_e2e/L16384"


def load(path, shape):
    n = int(np.prod(shape))
    a = np.fromfile(path, dtype=np.float16, count=n)
    return a.reshape(shape) > 0.5


def main():
    print("| layer | tag | 选中块 | 全局密度 | 全选 tile | 单 tile 最大选中 | IoU vs d010 |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for L in (0, 4, 9, 13, 18, 22, 27):
        d = os.path.join(W, f"layer{L:02d}")
        keeps = {}
        for tag in ("d010", "d020", "d030"):
            p = os.path.join(d, f"keep_{tag}.bin")
            if os.path.exists(p):
                keeps[tag] = load(p, (28, 128, 128))
        base = keeps.get("d010")
        for tag in ("d010", "d020", "d030"):
            k = keeps.get(tag)
            if k is None:
                continue
            causal = np.tril(np.ones((128, 128), bool))[None].repeat(28, 0)
            nsel = int(k.sum())
            dens = nsel / int(causal.sum())
            per_tile = k.sum(2)
            full = int((per_tile == (np.arange(128)[None, :] + 1)).sum())
            iou = ""
            if tag != "d010":
                inter = (k & base).sum()
                union = (k | base).sum()
                iou = f"{inter / max(union, 1):.3f}"
            print(f"| {L} | {tag} | {nsel} | {dens:.4f} | {full} | {int(per_tile.max())} | {iou} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
