#!/usr/bin/env python3
"""E4 归档图：E5-b 真实 vs 随机 keep 的 relL2–ρ 曲线（3 层平均）。

输入：../EXP-20261127-05_b310_e5_qwen25/e5b_curve.csv
输出：e5b_relL2_vs_rho.png / .svg
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "EXP-20261127-05_b310_e5_qwen25", "e5b_curve.csv")


def load():
    rows = []
    with open(SRC, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "L": int(r["L"]), "rho": float(r["rho"]),
                "real": float(r["real_relL2"]), "rand": float(r["rand_relL2"]),
            })
    return rows


def curve(rows, L, key):
    d = {}
    for r in rows:
        if r["L"] == L:
            d.setdefault(r["rho"], []).append(r[key])
    xs = sorted(d)
    return np.array(xs), np.array([np.mean(d[x]) for x in xs])


def main():
    rows = load()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=160)
    style = {4096: "-", 2048: "--"}
    for L in (4096, 2048):
        x, y = curve(rows, L, "real")
        ax.plot(x, y, style[L], color="#1f6feb", marker="o", ms=3.5,
                label=f"real keep, L={L}")
        x, y = curve(rows, L, "rand")
        ax.plot(x, y, style[L], color="#d1495b", marker="s", ms=3.2,
                label=f"random keep, L={L}")
    ax.set_xlabel(r"keep ratio $\rho$ (off-diagonal blocks kept)")
    ax.set_ylabel("relL2 (mean over 3 layers)")
    ax.set_yscale("log")
    ax.set_title("Qwen2.5-1.5B real tensors: block-sparse compressibility (E5-b)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(HERE, f"e5b_relL2_vs_rho.{ext}"))
    print("written e5b_relL2_vs_rho.png/.svg")


if __name__ == "__main__":
    main()
