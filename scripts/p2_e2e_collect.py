#!/usr/bin/env python3
"""汇总 v2 kernel 端到端结果：sparse 计时（sfa_d*.log）+ 精度（metrics_d*.json）

用法（容器内）:
    python3 p2_e2e_collect.py [/root/p2_e2e/L16384]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

SEL_MS = 11.0
DENSE_MS = 521.3


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/root/p2_e2e/L16384"
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "layer*", "metrics_d*.json"))):
        layer = int(re.search(r"layer(\d+)", p).group(1))
        m = json.load(open(p))
        tag = m["tag"]
        lp = os.path.join(os.path.dirname(p), "sfa_%s.log" % tag)
        ms = float("nan")
        if os.path.exists(lp):
            for line in open(lp):
                mm = re.search(r"avg_ms=([\d.]+)", line)
                if mm:
                    ms = float(mm.group(1))
        rows.append((layer, tag, ms, m))
    rows.sort()

    print("| layer | tag | sparse_ms | density | recall | cos_mean | cos_min | maxrel | meanabs |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for layer, tag, ms, m in rows:
        print("| %d | %s | %.2f | %.4f | %.4f | %.4f | %.4f | %.4f | %.2e |" % (
            layer, tag, ms, m["density_global"], m["recall_mass_rows"],
            m["cos_vs_dense_mean"], m["cos_vs_dense_min"],
            m["vs_dense_maxrel"], m["vs_dense_meanabs"]))

    print()
    print("| scope | tag | n | density | recall | cos_mean | sparse_ms | total_ms | speedup |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for scope, keep in (("all", lambda l: True), ("excl27", lambda l: l != 27)):
        for tag in ("d010", "d020", "d030"):
            sub = [r for r in rows if r[1] == tag and keep(r[0])]
            if not sub:
                continue
            n = len(sub)
            avg = sum(r[2] for r in sub) / n
            dens = sum(r[3]["density_global"] for r in sub) / n
            rec = sum(r[3]["recall_mass_rows"] for r in sub) / n
            cs = [r[3]["cos_vs_dense_mean"] for r in sub
                  if r[3]["cos_vs_dense_mean"] == r[3]["cos_vs_dense_mean"]]
            cos = sum(cs) / len(cs) if cs else float("nan")
            tot = avg + SEL_MS
            print("| %s | %s | %d | %.4f | %.4f | %.4f | %.2f | %.2f | %.2fx |" % (
                scope, tag, n, dens, rec, cos, avg, tot, DENSE_MS / tot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
