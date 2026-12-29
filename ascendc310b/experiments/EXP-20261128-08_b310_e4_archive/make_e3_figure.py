#!/usr/bin/env python3
"""E4 归档图：E3 speedup–L 双平台对照（(a) 310P 16 核 / (b) 310B 单核）。

输入：e3_trend.csv（本目录，E3 趋势网格）
输出：e3_speedup_vs_L.png / .svg

口径（PLAN §0）：310B 单核，绝对时间不作对等；本图只表达「speedup 随 L↑、s↓ 单调放大」
且两平台拐点一致的趋势证据。两子图共用 y 轴与配色，便于直接对照。
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "e3_trend.csv")

S_ORDER = [1.0, 0.5, 0.3, 0.2, 0.1]
COLORS = {1.0: "#8a8a8a", 0.5: "#4c72b0", 0.3: "#55a868", 0.2: "#dd8452", 0.1: "#c44e52"}
MARKERS = {1.0: "o", 0.5: "o", 0.3: "s", 0.2: "^", 0.1: "D"}


def load():
    rows = []
    with open(SRC, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(dict(L=int(r["L"]), s=float(r["s_target"]),
                             p=float(r["speedup_310p"]), b=float(r["speedup_310b"])))
    return rows


def series(rows, key):
    d = {}
    for r in rows:
        d.setdefault(r["s"], []).append((r["L"], r[key]))
    out = {}
    for s, pts in d.items():
        pts.sort()
        out[s] = (np.array([x for x, _ in pts]), np.array([y for _, y in pts]))
    return out


def main():
    rows = load()
    sp, sb = series(rows, "p"), series(rows, "b")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=160, sharey=True)
    panels = [("(a) 310P · 16 AI Cores", sp), ("(b) 310B · 1 AI Core", sb)]
    for ax, (title, ser) in zip(axes, panels):
        for s in S_ORDER:
            x, y = ser[s]
            ax.plot(x, y, color=COLORS[s], marker=MARKERS[s], ms=5.5, lw=1.8,
                    label=f"s={s:g}", zorder=3)
        ax.axhline(1.0, color="#bbbbbb", ls=":", lw=1, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2048, 4096, 8192, 16384])
        ax.set_xticklabels(["2K", "4K", "8K", "16K"])
        ax.set_xlim(1800, 19000)
        ax.set_ylim(0.8, 9.2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("sequence length L")
        ax.grid(True, which="major", alpha=0.30)
        ax.grid(True, which="minor", alpha=0.12)

    axes[0].set_ylabel("speedup vs dense (cfg=1)")
    axes[1].legend(title="density s", fontsize=8, loc="upper left", framealpha=0.9)
    fig.suptitle("Block-sparse attention speedup vs L: cross-platform trend (E3)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(HERE, f"e3_speedup_vs_L.{ext}"))
    print("written e3_speedup_vs_L.png/.svg")


if __name__ == "__main__":
    main()
