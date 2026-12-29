#!/usr/bin/env python3
"""汇总 layerXX/metrics_dXXX.json 为一张表"""
import glob
import json
import os
import re

rows = []
for p in sorted(glob.glob("/root/p2_e2e/L16384/layer*/metrics_d*.json")):
    d = os.path.basename(os.path.dirname(p))
    layer = int(re.search(r"layer(\d+)", d).group(1))
    m = json.load(open(p))
    rows.append((layer, m["tag"], m))
rows.sort(key=lambda x: (x[0], x[1]))

hdr = ["layer", "tag", "dens", "recall", "cos_mean", "cos_min", "maxrel_vs_dense",
       "meanabs", "rowS_maxrel", "rowD_maxrel", "nan"]
print("|".join(f"{h:>8s}" for h in hdr))
for layer, tag, m in rows:
    print("|".join([
        f"{layer:8d}", f"{tag:>8s}",
        f"{m['density_global']:8.4f}",
        f"{m['recall_mass_rows']:8.4f}",
        f"{m['cos_vs_dense_mean']:8.4f}",
        f"{m['cos_vs_dense_min']:8.4f}",
        f"{m['vs_dense_maxrel']:8.4f}",
        f"{m['vs_dense_meanabs']:8.4e}",
        f"{m['rows_sparse_vs_fp32_maxrel']:8.4f}",
        f"{m['rows_dense_vs_fp32_maxrel']:8.4f}",
        f"{m['nan_sparse']:8d}",
    ]))

print()
for tag in ("d010", "d020", "d030"):
    sub = [m for _, t, m in rows if t == tag]
    if not sub:
        continue
    avg = lambda k: sum(x[k] for x in sub) / len(sub)
    print(f"{tag}: n={len(sub)} dens={avg('density_global'):.4f} "
          f"recall={avg('recall_mass_rows'):.4f} cos={avg('cos_vs_dense_mean'):.4f} "
          f"maxrel={avg('vs_dense_maxrel'):.4f} meanabs={avg('vs_dense_meanabs'):.3e}")
