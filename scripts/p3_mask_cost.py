#!/usr/bin/env python3
"""掩码构建方式对比：repeat_interleave 在 16K 上要 37s，找等价但快的实现。"""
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
BQ, BLK = P.BQ, P.BLK
nqb, nb = math.ceil(L / BQ), math.ceil(L / BLK)


def bench(name, fn, reps=3):
    out = fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    print(f"{name:40s} {min(ts):9.2f} ms  sum={int(r.sum())}", flush=True)
    return out


rng = np.random.default_rng(0)
keep = rng.random((nqb, nb)) < 0.3
tok = torch.triu(torch.ones((L, L), dtype=torch.bool, device=P.DEV), diagonal=1)
t = torch.from_numpy(~keep).to(P.DEV)


def v_repeat():
    m = t.repeat_interleave(BQ, 0).repeat_interleave(BLK, 1)[:L, :L]
    m |= tok
    return m


def v_expand_reshape():
    m = t[:, None, :, None].expand(nqb, BQ, nb, BLK).reshape(L, L).clone()
    m |= tok
    return m


def v_expand_reshape_only():
    return t[:, None, :, None].expand(nqb, BQ, nb, BLK).reshape(L, L)


def v_numpy():
    a = np.repeat(np.repeat(~keep, BQ, 0), BLK, 1)[:L, :L]
    m = torch.from_numpy(a).to(P.DEV)
    m |= tok
    return m


def v_rowrep():
    # 先按行展开（小），再按列展开
    r = t.repeat_interleave(BQ, 0)                 # (L, nb) 2MB
    m = r[:, None, :, None].expand(L, BLK, nb, BLK).reshape(L, L).clone()
    m |= tok
    return m


ref = v_repeat().cpu().numpy()
print(f"L={L} keep_rate={keep.mean():.3f}", flush=True)
bench("repeat_interleave (current)", v_repeat, 2)
for name, fn in (("expand+reshape", v_expand_reshape),
                 ("expand+reshape (no OR)", v_expand_reshape_only),
                 ("numpy repeat + H2D", v_numpy),
                 ("row-repeat + expand", v_rowrep)):
    r = fn()
    ok = np.array_equal(r.cpu().numpy(), ref)
    bench(f"{name} [match={ok}]", fn, 3)
