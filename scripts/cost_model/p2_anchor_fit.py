#!/usr/bin/env python3
"""跨长度锚点拟合：T_kernel(L, s) = A*(L/16384) + B*(L/16384)^2 * s

输入 anchor_report.json（p2_anchor_report.py 产物）。输出：
  1) 三点均值表（dense / select / sparse / 加速比）
  2) 以 16K 为唯一锚点的纯二次外推误差
  3) 21 点统一拟合的 MAPE / 最大误差
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "results", "p2", "anchor_report.json")

DENSE = {8192: 131.11, 16384: 522.3, 32768: 2123.37}
SELECT = {8192: 3.93, 16384: 11.0, 32768: 34.39}
TAGS = ("d010", "d020", "d030")


def main(path):
    rep = json.load(open(path, encoding="utf-8"))

    print("## 1. 三点端到端锚点（ms/层，7 层均值）\n")
    print("| L | dense PFA | 档 | 密度 s | select | SFA | select+SFA | 加速比 |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|")
    for L in (8192, 16384, 32768):
        b = rep[str(L)]
        for t in TAGS:
            tot = SELECT[L] + b["mean"][t]
            print(f"| {L} | {DENSE[L]:.1f} | {t} | {b['density'][t]:.4f} | "
                  f"{SELECT[L]:.2f} | {b['mean'][t]:.2f} | {tot:.2f} | "
                  f"{DENSE[L]/tot:.2f}× |")

    # ---- 2. 以 16K 单点锚定的纯二次外推 ----
    # 16K: T = A + B*s  (A=12.8, B=851.2 来自论文拟合)
    A16, B16 = 12.8, 851.2
    print("\n## 2. 以 16K 为唯一锚点的纯二次外推\n")
    print("| L | 档 | 实测 SFA | 外推预测 | 误差 |")
    print("|---:|---|---:|---:|---:|")
    errs = []
    for L in (8192, 16384, 32768):
        f = L / 16384
        for t in TAGS:
            s = rep[str(L)]["density"][t]
            pred = A16 * f + B16 * f * f * s
            meas = rep[str(L)]["mean"][t]
            e = (pred - meas) / meas * 100
            errs.append(abs(e))
            print(f"| {L} | {t} | {meas:.2f} | {pred:.2f} | {e:+.1f}% |")
    print(f"\nMAPE={np.mean(errs):.1f}%  max={np.max(errs):.1f}%")

    # ---- 3. 21 点统一拟合 ----
    rows = []
    for L in (8192, 16384, 32768):
        f = L / 16384
        for r in rep[str(L)]["rows"]:
            for t in TAGS:
                v = r[t]
                if v["ms"] is None or v["density"] is None:
                    continue
                rows.append((f, f * f * v["density"], v["ms"]))
    X = np.array([[a, b] for a, b, _ in rows])
    y = np.array([c for _, _, c in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rel = np.abs(pred - y) / y * 100
    print("\n## 3. 三层 21 点统一拟合\n")
    print(f"A={coef[0]:.2f} ms（每 16K 一层固定项）  B={coef[1]:.2f} ms（每单位 s 的二次项）")
    print(f"n={len(y)}  MAPE={rel.mean():.1f}%  max={rel.max():.1f}%  "
          f"p90={np.percentile(rel, 90):.1f}%")
    for L in (8192, 16384, 32768):
        f = L / 16384
        sel = [i for i, r in enumerate(rows) if abs(r[0] - f) < 1e-9]
        print(f"  L={L}: MAPE={rel[sel].mean():.1f}%  max={rel[sel].max():.1f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
