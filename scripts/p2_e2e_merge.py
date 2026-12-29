#!/usr/bin/env python3
"""把板端各层 metrics_d*.json 与 sfa_d*.log 计时合并成一个 JSON（便于回传归档）

用法（容器内）:
    python3 p2_e2e_merge.py [/root/p2_e2e/L16384] [/tmp/e2e_metrics.json]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/root/p2_e2e/L16384"
    dst = sys.argv[2] if len(sys.argv) > 2 else "/tmp/e2e_metrics.json"
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "layer*", "metrics_d*.json"))):
        layer = re.search(r"layer(\d+)", p).group(1)
        m = json.load(open(p))
        tag = m["tag"]
        e = out.setdefault(layer, {"metrics": {}, "bench_ms": {}})
        e["metrics"][tag] = m
        lp = os.path.join(os.path.dirname(p), "sfa_%s.log" % tag)
        if os.path.exists(lp):
            for line in open(lp):
                mm = re.search(r"avg_ms=([\d.]+)", line)
                if mm:
                    e["bench_ms"][tag] = float(mm.group(1))
    with open(dst, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("wrote %s layers=%d" % (dst, len(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
