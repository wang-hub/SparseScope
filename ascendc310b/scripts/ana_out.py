#!/usr/bin/env python3
"""分析 out.bin 与 ref.bin 的偏差分布。"""
import os
import sys

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "/root/sfa/work_cases/case0"
Hq, Hkv, L, D, cfg = [int(x) for x in open(os.path.join(d, "meta.txt")).read().split()]
ref = np.fromfile(os.path.join(d, "ref.bin"), np.float32).reshape(Hq, L, D)
out = np.fromfile(os.path.join(d, "out.bin"), np.float16).reshape(Hq, L, D).astype(np.float32)

bad = np.isnan(out)
rows = np.where(bad.any(axis=-1).any(axis=0))[0]
print("nan elems:", int(bad.sum()), "nan rows:", rows.size)
if rows.size:
    print("nan row range:", rows.min(), rows.max())
    # 连续段
    segs = []
    s = rows[0]
    p = rows[0]
    for r in rows[1:]:
        if r != p + 1:
            segs.append((s, p))
            s = r
        p = r
    segs.append((s, p))
    print("nan row segments:", segs[:20], "..." if len(segs) > 20 else "")
    r0 = rows[0]
    print("row", r0, "out:", out[0, r0, :8])
    print("row", r0, "ref:", ref[0, r0, :8])

good = ~bad.any(axis=-1)
gr = np.where(good[0])[0]
print("good rows:", gr.size, "first:", gr[:5], "last:", gr[-5:] if gr.size else None)
if gr.size:
    for r in [gr[0], gr[gr.size // 2], gr[-1]]:
        dd = np.abs(out[0, r] - ref[0, r])
        print(f"row {r}: maxdiff={dd.max():.4g} maxabs_ref={np.abs(ref[0,r]).max():.4g} out[0,:4]={out[0,r,:4]}")
print("out[0,0,:8] =", out[0, 0, :8])
print("ref[0,0,:8] =", ref[0, 0, :8])
print("out[0,127,:4] =", out[0, 127, :4])
print("out[0,128,:4] =", out[0, 128, :4])
print("ref[0,128,:4] =", ref[0, 128, :4])
print("out[0,2047,:4] =", out[0, 2047, :4])
print("ref[0,2047,:4] =", ref[0, 2047, :4])
