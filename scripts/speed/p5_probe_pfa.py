#!/usr/bin/env python3
"""受控探针：同一 L 下不同 (nh,hkv) 的 PFA 单算子耗时，判断 7B/14B 的 in-model 差异是否真实。

用法：python3 p5_probe_pfa.py --L 16384
"""
import argparse
import math
import sys
import time

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402

DEV = P.DEV


def bench(nh, hkv, L, iters=3):
    # 310P 上 torch.randn(device=npu) 依赖的 StatelessRandomNormalV2 已失效（aicpu 0x2a），
    # 必须在 CPU 生成再搬上去。
    q = torch.randn(1, L, nh, 128, dtype=torch.float16).npu()
    k = torch.randn(1, L, hkv, 128, dtype=torch.float16).npu()
    v = torch.randn(1, L, hkv, 128, dtype=torch.float16).npu()
    mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=DEV), diagonal=1)
    torch.npu.synchronize()
    for _ in range(2):
        P.pfa(q, k, v, mask, 1.0 / math.sqrt(128), nh, hkv, L)
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        P.pfa(q, k, v, mask, 1.0 / math.sqrt(128), nh, hkv, L)
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    del q, k, v, mask
    torch.npu.empty_cache()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16384)
    a = ap.parse_args()
    for nh, hkv, tag in ((28, 4, "7B"), (40, 8, "14B"), (32, 8, "Llama8B")):
        ms = bench(nh, hkv, a.L)
        print(f"[probe] L={a.L} {tag} nh={nh} hkv={hkv} -> {ms:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
