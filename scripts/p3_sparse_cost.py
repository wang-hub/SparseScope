#!/usr/bin/env python3
"""量化稀疏评估路径的代价：逐 head 掩码构建 vs 单 head PFA vs 多头 PFA。

目的：G2-3 的稀疏 teacher-forcing 每个样本要跑 28 层 × 28 head，
需要知道 20 分钟/样本 的时间到底花在「掩码构建」还是「单 head PFA」上。
"""
import math
import sys
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402

torch.npu.set_device(0)
L = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
D = 128
H = 28


def bench(name, fn, reps=3):
    fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    print(f"{name:44s} {min(ts):9.2f} ms   ({', '.join(f'{t:.1f}' for t in ts)})", flush=True)


def cpu_rand(*shape):
    return torch.from_numpy(np.random.randn(*shape).astype(np.float32)).half().to(P.DEV)


q = cpu_rand(1, L, H, D)
k = cpu_rand(1, L, H, D)
v = cpu_rand(1, L, H, D)
q1 = q[:, :, :1, :].contiguous()
k1 = k[:, :, :1, :].contiguous()
v1 = v[:, :, :1, :].contiguous()
scale = 1.0 / math.sqrt(D)

dense_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=P.DEV), diagonal=1)
keep = np.zeros((math.ceil(L / P.BQ), math.ceil(L / P.BLK)), bool)
keep[:, :] = True
keep_block = P.head_mask(keep, L, None)
keep_tok = P.head_mask(keep, L, dense_mask)

print(f"L={L} H={H} D={D}", flush=True)
bench("build mask  (block only)", lambda: P.head_mask(keep, L, None), 3)
bench("build mask  (+token causal)", lambda: P.head_mask(keep, L, dense_mask), 3)
bench("PFA 1 head, block-only mask", lambda: P.pfa(q1, k1, v1, keep_block, scale, 1, 1, L), 3)
bench("PFA 1 head, +token mask", lambda: P.pfa(q1, k1, v1, keep_tok, scale, 1, 1, L), 3)
bench("PFA 1 head, no mask", lambda: P.pfa(q1, k1, v1, None, scale, 1, 1, L), 3)
bench("PFA 28 heads, dense mask", lambda: P.pfa(q, k, v, dense_mask, scale, H, H, L), 3)


def one_head_full():
    s = P.block_score(q1[0, :, 0, :], k1[0, :, 0, :], L)
    kp = P.keep_from_score(s, 0.5, 4, L)
    m = P.head_mask(kp, L, dense_mask)
    o = P.pfa(q1, k1, v1, m, scale, 1, 1, L)


bench("1 head: score+keep+mask+PFA", one_head_full, 3)


def one_layer():
    for h in range(H):
        s = P.block_score(q[0, :, h, :], k[0, :, h, :], L)
        kp = P.keep_from_score(s, 0.5, 4, L)
        m = P.head_mask(kp, L, dense_mask)
        P.pfa(q1, k1, v1, m, scale, 1, 1, L)


bench("28 heads full layer (est)", one_layer, 1)
