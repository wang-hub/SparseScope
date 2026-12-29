#!/usr/bin/env python3
"""打印指定层/全部层的标定密度，用于确认护栏修复后的分布"""
import json
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "/root/tau_calib/tau_calib.json"
j = json.load(open(p))
for d, v in j["densities"].items():
    gl = v["density_global_calib"]
    rm = v["density_row_mean_calib"]
    fb = v["fallback_dense"]
    nfb = sum(sum(1 for x in row if x) for row in fb)
    print(f"d={d} fallback={nfb}")
    for L in (0, 4, 9, 13, 18, 22, 27):
        g = gl[L]
        print(f"  layer{L:02d} global mean={sum(g)/len(g):.4f} min={min(g):.4f} max={max(g):.4f} "
              f"row_mean={sum(rm[L])/len(rm[L]):.4f}")
