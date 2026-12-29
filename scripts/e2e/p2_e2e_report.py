#!/usr/bin/env python3
"""P2.4 端到端评估汇总：从 e2e_all.log + metrics_*.json 生成表格与 break-even 结论

用法:
    python p2_e2e_report.py <e2e_dir>
其中 <e2e_dir> 含 e2e_all.log 与 L16384/layer*/metrics_dXXX.json
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

DENSE_PFA_FALLBACK = None


def parse_log(path):
    sel, sfa, dense, kdense = {}, {}, {}, {}
    layer = None
    phase = None
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip()
        m = re.match(r"===== (select|fa) layer (\d+) =====", s)
        if m:
            phase, layer = m.group(1), int(m.group(2))
            continue
        m = re.match(r"^(kdense|d\d+): bench .*avg_ms=([\d.]+)", s)
        if m:
            tag, ms = m.group(1), float(m.group(2))
            if tag == "kdense":
                kdense[layer] = ms
            elif phase == "select":
                sel[(layer, tag)] = ms
            else:
                sfa[(layer, tag)] = ms
            continue
        m = re.search(r'\{"dense_pfa_ms": ([\d.]+)', s)
        if m:
            dense[layer] = float(m.group(1))
    return sel, sfa, dense, kdense


def load_metrics(root):
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "L16384", "layer*", "metrics_d*.json"))):
        layer = int(re.search(r"layer(\d+)", p).group(1))
        m = json.load(open(p))
        out[(layer, m["tag"])] = m
    # 厂商 PFA 参考为 NaN 的层（如层 27）改以 kernel 稠密为参考，指标单独落在
    # metrics_vs_kdense.json；字段名不同，这里统一成同一 schema
    for p in sorted(glob.glob(os.path.join(root, "L16384", "layer*", "metrics_vs_kdense.json"))):
        layer = int(re.search(r"layer(\d+)", p).group(1))
        for tag, m in json.load(open(p)).items():
            out[(layer, tag)] = {
                "tag": tag,
                "density_global": m["density_global"],
                "recall_mass_rows": float("nan"),
                "cos_vs_dense_mean": m["cos_mean"],
                "cos_vs_dense_min": m["cos_min"],
                "vs_dense_maxrel": m["maxrel"],
                "vs_dense_meanabs": m["meanabs"],
            }
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    sel, sfa, dense, kdense = parse_log(os.path.join(root, "e2e_all.log"))
    met = load_metrics(root)
    layers = sorted({l for l, _ in met})
    tags = ["d010", "d020", "d030"]

    print("## 1. 逐层计时（ms/层，16K，28 head，B=128）\n")
    print("| layer | dense PFA | kernel dense | " + " | ".join(f"select {t}" for t in tags) +
          " | " + " | ".join(f"sparse {t}" for t in tags) + " |")
    print("|---:|---:|---:|" + "---:|" * (2 * len(tags)))
    for l in layers:
        row = [f"{l}", f"{dense.get(l, float('nan')):.1f}", f"{kdense.get(l, float('nan')):.1f}"]
        row += [f"{sel.get((l, t), float('nan')):.1f}" for t in tags]
        row += [f"{sfa.get((l, t), float('nan')):.1f}" for t in tags]
        print("| " + " | ".join(row) + " |")

    print("\n## 2. 精度（逐层）\n")
    print("| layer | tag | 密度 | 质量召回 | cos(mean) | cos(min) | vs稠密 maxrel | meanabs |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for l in layers:
        for t in tags:
            m = met.get((l, t))
            if not m:
                continue
            print(f"| {l} | {t} | {m['density_global']:.4f} | {m['recall_mass_rows']:.4f} | "
                  f"{m['cos_vs_dense_mean']:.4f} | {m['cos_vs_dense_min']:.4f} | "
                  f"{m['vs_dense_maxrel']:.4f} | {m['vs_dense_meanabs']:.2e} |")

    print("\n## 3. 平均\n")
    d = [v for v in dense.values() if v == v]
    dm = sum(d) / len(d) if d else float("nan")
    kd = [v for v in kdense.values() if v == v]
    print(f"稠密 PFA 基线 = {dm:.1f}ms/层；自研 kernel 稠密口径 = "
          f"{(kd[0] if kd else float('nan')):.1f}ms/层")
    if d and kd:
        print(f"kernel 级 break-even 密度 = ({dm:.1f}-11.0)/{kd[0]:.1f} = {(dm - 11.0) / kd[0]:.3f}\n")

    for scope, ls in (("全部 7 层", layers), ("排除层 27", [l for l in layers if l != 27])):
        print(f"### {scope}\n")
        print("| tag | 密度 | 召回 | cos(mean) | select(ms) | sparse(ms) | 合计(ms) | 加速比 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for t in tags:
            ms = [met[(l, t)] for l in ls if (l, t) in met]
            if not ms:
                continue
            n = len(ms)
            dens = sum(x["density_global"] for x in ms) / n
            rec = sum(x["recall_mass_rows"] for x in ms) / n
            cos = sum(x["cos_vs_dense_mean"] for x in ms if x["cos_vs_dense_mean"] == x["cos_vs_dense_mean"])
            nc = len([x for x in ms if x["cos_vs_dense_mean"] == x["cos_vs_dense_mean"]])
            cos = cos / nc if nc else float("nan")
            sfa_ms = sum(sfa.get((l, t), float("nan")) for l in ls if (l, t) in met) / n
            sel_ms = sum(sel.get((l, t), float("nan")) for l in ls if (l, t) in met) / n
            tot = sfa_ms + sel_ms
            print(f"| {t} | {dens:.4f} | {rec:.4f} | {cos:.4f} | {sel_ms:.1f} | "
                  f"{sfa_ms:.1f} | {tot:.1f} | {dm / tot:.2f}x |")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
