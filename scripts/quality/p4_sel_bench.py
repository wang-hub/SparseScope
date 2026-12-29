#!/usr/bin/env python3
"""选择器微基准与对拍：逐层耗时 + 批量实现 vs 逐 head 参考实现的 keep 一致性。

    python3 p4_sel_bench.py --L 2048,16384 --nh 40 --hkv 8

板上注意：随机数必须在 CPU 生成后 .npu()（StatelessRandomNormalV2 在 310P 上不可用）。
"""
import argparse
import time
from types import SimpleNamespace

import numpy as np
import torch

import p3_model_run as P
import p4_selectors as SEL

torch.npu.set_device(0)


def bench(fn, q4, k4, st, mod, iters=3):
    ts = []
    for _ in range(iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        keep = fn(q4, k4, None, 0, mod, st)
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), keep


def ops_probe(L, nh, hkv, D, iters=3):
    """逐原语计时：定位 strided 归约/拷贝在 310P 上的真实开销。"""
    q4 = torch.randn(1, L, nh, D).half().npu()
    k4 = torch.randn(1, L, hkv, D).half().npu()
    nqb = nb = L // P.BLK

    def t(name, fn):
        for _ in range(iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.npu.synchronize()
            print(f"    {name:42s} {(time.perf_counter() - t0) * 1000.0:9.2f} ms", flush=True)
        return out

    qf = t("permute view (nh,L,D)", lambda: q4[0, :L].permute(1, 0, 2))
    qc = t("contiguous fp16 (nh,L,D)", lambda: qf.contiguous())
    t("copy_ into reusable buffer", lambda: torch.empty_like(qc).copy_(qf))
    t("amax(2) contiguous fp16", lambda: qc.view(nh, nqb, P.BQ, D).amax(2))
    t("sum(2,dtype=f32) contiguous fp16", lambda: qc.view(nh, nqb, P.BQ, D).sum(2, dtype=torch.float32))
    t("contiguous f32 + amax", lambda: qf.float().contiguous().view(nh, nqb, P.BQ, D).amax(2))
    s = torch.randn(nh, nqb, nb).npu()
    t("cpu transfer (nh,nqb,nb) f32", lambda: s.cpu().numpy())
    t("argsort (nh,nqb,nb)", lambda: np.argsort(-s.cpu().numpy(), axis=2))
    del q4, k4
    torch.npu.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="2048,16384")
    ap.add_argument("--nh", type=int, default=40)
    ap.add_argument("--hkv", type=int, default=8)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--dens", type=int, default=2000)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--ops", action="store_true", help="只跑逐原语探针")
    ap.add_argument("--only", default="", help="逗号分隔，只跑这些选择器")
    a = ap.parse_args()

    if a.ops:
        for L in [int(x) for x in a.L.split(",")]:
            print(f"\n=== ops probe L={L} nh={a.nh} hkv={a.hkv} ===", flush=True)
            ops_probe(L, a.nh, a.hkv, a.D, a.iters)
        return

    for L in [int(x) for x in a.L.split(",")]:
        print(f"\n=== L={L} nh={a.nh} hkv={a.hkv} dens={a.dens} ===", flush=True)
        q4 = torch.randn(1, L, a.nh, a.D).half().npu()
        k4 = torch.randn(1, L, a.hkv, a.D).half().npu()
        st = SimpleNamespace(L=L, densI=a.dens, densI_layer=None, k_min=4)
        mod = SimpleNamespace(config=SimpleNamespace(num_attention_heads=a.nh,
                                                     num_key_value_heads=a.hkv))
        names = a.only.split(",") if a.only else list(SEL.SELECTORS)
        for name in names:
            fn = SEL.SELECTORS[name]
            ms, keep = bench(fn, q4, k4, st, mod, a.iters)
            dens = keep.sum() / max(1, keep.shape[0] * P.causal_valid(L).sum())
            msg = f"  {name:8s} {ms:9.2f} ms/layer  dens={dens:.3f}  keep={keep.shape}"
            ref = SEL.REFS.get(name)
            if ref is not None:
                _, kref = bench(ref, q4, k4, st, mod, 1)
                eq = bool((keep == kref).all())
                diff = int((keep != kref).sum())
                msg += f"  ref_match={eq}" + ("" if eq else f" (diff={diff})")
            print(msg, flush=True)
        del q4, k4
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
