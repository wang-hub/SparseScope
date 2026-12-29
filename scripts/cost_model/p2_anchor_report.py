#!/usr/bin/env python3
"""多长度端到端锚点汇总：从 L{8192,16384,32768}/layer*/ 提取耗时与密度

与 p2_e2e_report.py 的区别：不依赖单个 e2e_all.log，直接读每个层目录下的
sfa_dXXX.log（kernel 计时）与 metrics_dXXX.json（密度/质量），因此可跨长度复用。

用法:
    python3 p2_anchor_report.py /root/p2_e2e/L8192 /root/p2_e2e/L16384 --out anchor.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re


def parse_sfa(layer_dir):
    ms = {}
    for p in glob.glob(os.path.join(layer_dir, "sfa_d*.log")):
        m = re.search(r"sfa_(d\d+)\.log$", p)
        if not m:
            continue
        tag = m.group(1)
        for line in open(p, encoding="utf-8", errors="ignore"):
            mm = re.search(r"bench .*avg_ms=([\d.]+)", line)
            if mm:
                ms[tag] = float(mm.group(1))
    return ms


def parse_dense(layer_dir):
    for p in glob.glob(os.path.join(layer_dir, "dense*.log")) + \
             glob.glob(os.path.join(layer_dir, "sfa_*.log")):
        for line in open(p, encoding="utf-8", errors="ignore"):
            m = re.search(r'\{"dense_pfa_ms": ([\d.]+)', line)
            if m:
                return float(m.group(1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    summary = {}
    for root in args.dirs:
        L = int(re.search(r"L(\d+)", os.path.basename(root.rstrip("/"))).group(1))
        rows = []
        for ld in sorted(glob.glob(os.path.join(root, "layer*"))):
            layer = int(re.search(r"layer(\d+)", ld).group(1))
            ms = parse_sfa(ld)
            row = {"layer": layer, "dense_pfa_ms": parse_dense(ld)}
            for tag in ("d010", "d020", "d030"):
                mp = os.path.join(ld, f"metrics_{tag}.json")
                if os.path.exists(mp):
                    m = json.load(open(mp, encoding="utf-8"))
                    row[tag] = {
                        "ms": ms.get(tag),
                        "density": m.get("density_global"),
                        "recall": m.get("recall_mass_rows"),
                        "maxrel": m.get("vs_dense_maxrel"),
                    }
                else:
                    row[tag] = {"ms": ms.get(tag), "density": None, "recall": None, "maxrel": None}
            rows.append(row)

        def avg(key):
            vals = [r[key]["ms"] for r in rows if r[key]["ms"]]
            return round(sum(vals) / len(vals), 2) if vals else None

        def avgf(key, field):
            vals = [r[key][field] for r in rows if r[key][field] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        dens = [r["dense_pfa_ms"] for r in rows if r["dense_pfa_ms"]]
        summary[str(L)] = {
            "layers": [r["layer"] for r in rows],
            "dense_pfa_ms_mean": round(sum(dens) / len(dens), 2) if dens else None,
            "mean": {k: avg(k) for k in ("d010", "d020", "d030")},
            "density": {k: avgf(k, "density") for k in ("d010", "d020", "d030")},
            "recall": {k: avgf(k, "recall") for k in ("d010", "d020", "d030")},
            "rows": rows,
        }

        print(f"\n## L={L}")
        print("| layer | dense PFA | d010 | d020 | d030 | 密度 010/020/030 |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['layer']} | {r['dense_pfa_ms']} | {r['d010']['ms']} | "
                  f"{r['d020']['ms']} | {r['d030']['ms']} | "
                  f"{r['d010']['density']}/{r['d020']['density']}/{r['d030']['density']} |")
        m = summary[str(L)]
        print(f"| **均值** | {m['dense_pfa_ms_mean']} | {m['mean']['d010']} | "
              f"{m['mean']['d020']} | {m['mean']['d030']} | "
              f"{m['density']['d010']}/{m['density']['d020']}/{m['density']['d030']} |")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
