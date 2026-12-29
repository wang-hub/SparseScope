#!/usr/bin/env python3
"""BlockRerankSelect 在 python(ctypes) 调用路径下的耗时，判定端到端计时口径是否可信。

对比三种：
  A) 逐次 perf_counter + torch.npu.synchronize()
  B) 逐次 perf_counter + aclrtSynchronizeStream(当前流)  （torch.npu.synchronize 的等价语义）
  C) 连发 5 次后一次同步（吞吐口径）
"""
import sys
import time

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
from p3_brs import BlockRerankSelect  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
HQ, HKV, D = 28, 4, 128
NB = L // 128

torch.npu.set_device(0)
# 板上 StatelessRandomNormalV2（aicpu）已失效，随机数在 CPU 生成再拷上去
q = torch.randn(HQ, L, D, dtype=torch.float16).npu()
k = torch.randn(HKV, L, D, dtype=torch.float16).npu()
cand = torch.ones(HQ, NB, NB, dtype=torch.float16).npu()
cfg = torch.tensor([4, 2000], dtype=torch.int32).npu()

op = BlockRerankSelect()
keep, score = op(q, k, cand, cfg)
torch.npu.synchronize()
print("warm keep sum", float(keep.sum()), "score max", float(score.max()))

for i in range(3):
    t = time.perf_counter()
    op(q, k, cand, cfg)
    torch.npu.synchronize()
    print(f"A sync-call   {i}: {(time.perf_counter() - t) * 1000:.3f} ms")

for i in range(3):
    t = time.perf_counter()
    op(q, k, cand, cfg)
    torch.npu.current_stream().synchronize()
    print(f"B stream-sync {i}: {(time.perf_counter() - t) * 1000:.3f} ms")

for n in (5, 10):
    op(q, k, cand, cfg)
    torch.npu.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        op(q, k, cand, cfg)
    torch.npu.synchronize()
    print(f"C batch{n} avg: {(time.perf_counter() - t) * 1000 / n:.3f} ms")

t = time.perf_counter()
keep2, score2 = op(q, k, cand, cfg)
keep2.cpu()
print(f"D call+d2h   : {(time.perf_counter() - t) * 1000:.3f} ms")
