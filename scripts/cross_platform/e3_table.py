#!/usr/bin/env python3
"""E3 跨平台对照表：合并 310B E5-c 结果（e5c_results.csv）与 310P 侧 e3_310p.json。

判据：
  - 同 keep/输入 maxrel 同量级（两平台均 < 5e-3）
  - 真实/随机 keep 收益比同向（310P 侧真实 keep 的 relL2 ≤ 随机 keep）

输入：
  --b310  e5c_results.csv，列 layer,L,mode,maxrel,relL2,ms,pass
          （由 310B E5-c 各用例的 e5c_check.py JSON 与 sfa_test 的 avg_ms 汇总）
  --p310  e3_p310_run.py --out-dir 的输出目录（含 */e3_310p.json）

用法：
    python e3_table.py --b310 e5c_results.csv --p310 <e3out 目录> [--out e3_cross.csv]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re


def parse_case(name):
    m = re.match(r"case_l(\d+)_L(\d+)_(real|rand)", name)
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else None


def load_b310(path):
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[(int(r["layer"]), int(r["L"]), r["mode"])] = r
    return d


def load_p310(root):
    d = {}
    for p in glob.glob(os.path.join(root, "*", "e3_310p.json")):
        j = json.load(open(p, encoding="utf-8"))
        k = parse_case(j["case_dir"])
        if k:
            d[k] = j
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b310", required=True)
    ap.add_argument("--p310", required=True)
    ap.add_argument("--out", default="e3_cross.csv")
    a = ap.parse_args()

    b = load_b310(a.b310)
    p = load_p310(a.p310)
    keys = sorted(set(b) & set(p))
    rows = []
    for k in keys:
        rb, rp = b[k], p[k]
        num = rp.get("numeric", {})
        rows.append({
            "layer": k[0], "L": k[1], "mode": k[2],
            "maxrel_310B": float(rb["maxrel"]),
            "maxrel_310P": round(num.get("maxrel", float("nan")), 6),
            "relL2_310B": float(rb["relL2"]),
            "relL2_310P": round(num.get("relL2", float("nan")), 6),
            "ms_310B": float(rb["ms"]),
            "ms_310P": rp.get("ms_median", float("nan")),
            "pass_310B": rb["pass"].lower() == "true",
            "pass_310P": bool(num.get("maxrel", 9e9) < 5e-3 and rp.get("nan", 0) == 0 and rp.get("inf", 0) == 0),
        })

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            w.writeheader()
            w.writerows(rows)

    # 控制台 markdown 表
    print("| layer | L | mode | maxrel 310B | maxrel 310P | relL2 310B | relL2 310P | pass |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['layer']} | {r['L']} | {r['mode']} | {r['maxrel_310B']:.3e} | "
              f"{r['maxrel_310P']:.3e} | {r['relL2_310B']:.3e} | {r['relL2_310P']:.3e} | "
              f"{'OK' if (r['pass_310B'] and r['pass_310P']) else 'CHECK'} |")

    # 同层真实/随机收益比是否同向
    print("\n真实/随机 keep 的 relL2 比值（同层同平台）：")
    for k in sorted({(r["layer"], r["L"]) for r in rows}):
        real = next((r for r in rows if (r["layer"], r["L"], r["mode"]) == (*k, "real")), None)
        rand = next((r for r in rows if (r["layer"], r["L"], r["mode"]) == (*k, "rand")), None)
        if real and rand:
            print(f"  L{k[0]}: 310B real/rand={real['relL2_310B']/rand['relL2_310B']:.3f}  "
                  f"310P real/rand={real['relL2_310P']/rand['relL2_310P']:.3f}")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
