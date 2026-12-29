"""per-head 密度分配：均匀 vs 多选背包最优（含留出检验）

输入：p2_budget_alloc.py 导出的 curves（28 head × 密度网格上的实际密度与召回；
      召回按行拆成 A/B 两半，A 拟合分配、B 留出评估）
"""
import json
import sys

import numpy as np

UNIT = 0.0025  # 密度离散粒度


def dp_alloc(dens, rec, budget):
    """多选背包：每个 head 选一个网格点，总密度 ≤ budget，最大化 Σ 召回。"""
    H, G = dens.shape
    B = int(budget / UNIT) + 1
    NEG = -1e9
    dp = np.full((H + 1, B + 1), NEG)
    dp[0, :] = 0.0
    choice = np.zeros((H + 1, B + 1), dtype=np.int16)
    for h in range(H):
        for b in range(B + 1):
            cur = dp[h, b]
            if cur <= NEG:
                continue
            for g in range(G):
                cost = int(round(dens[h, g] / UNIT))
                if b + cost > B:
                    continue
                val = cur + rec[h, g]
                if val > dp[h + 1, b + cost]:
                    dp[h + 1, b + cost] = val
                    choice[h + 1, b + cost] = g
    b = int(np.argmax(dp[H]))
    idx = np.zeros(H, dtype=int)
    for h in range(H, 0, -1):
        idx[h - 1] = choice[h, b]
        b = max(b - int(round(dens[h - 1, idx[h - 1]] / UNIT)), 0)
    return idx


def main(path, targets=(0.1, 0.2, 0.3), out=""):
    z = json.load(open(path, encoding="utf-8"))
    rows = []
    table = {}          # {target: {layer: [{head, density, tau}]}}
    for c in z["curves"]:
        dens = np.array(c["dens"], dtype=float)
        taus = np.array(c["tau"], dtype=float)
        recA = np.maximum.accumulate(np.array(c["rec_A"], dtype=float), axis=1)
        recB = np.maximum.accumulate(np.array(c["rec_B"], dtype=float), axis=1)
        recAll = np.maximum.accumulate(np.array(c["rec"], dtype=float), axis=1)
        H = dens.shape[0]
        for t in targets:
            ug = int(np.argmin(np.abs(dens.mean(0) - t)))
            budget = float(dens[:, ug].sum())
            idx = dp_alloc(dens, recA, budget)
            uniB = float(recB[:, ug].mean())
            dpB = float(recB[np.arange(H), idx].mean())
            uniA = float(recA[:, ug].mean())
            dpA = float(recA[np.arange(H), idx].mean())
            uniAll = float(recAll[:, ug].mean())
            dpAll = float(recAll[np.arange(H), idx].mean())
            dsig = float(np.std(dens[np.arange(H), idx]))
            used = float(dens[np.arange(H), idx].sum())
            print(f"layer {c['layer']:2d} t={t}: 均匀(B) {uniB:.4f}@{dens[:, ug].mean():.3f} | "
                  f"DP(B) {dpB:.4f}@{used/H:.3f} | 留出增益 {(dpB - uniB) * 100:+.2f}pp "
                  f"(拟合集 {(dpA - uniA) * 100:+.2f}pp, 全体 {(dpAll - uniAll) * 100:+.2f}pp) "
                  f"σ_d={dsig:.3f}")
            rows.append((c["layer"], t, uniB, dpB, dpA - uniA, dsig))
            table.setdefault(f"{t:.2f}", []).append({
                "layer": c["layer"],
                "uniform_tau": round(float(taus[:, ug].mean()), 5),
                "per_head": [{"head": h, "density": round(float(dens[h, idx[h]]), 4),
                              "tau": round(float(taus[h, idx[h]]), 5)} for h in range(H)],
            })

    print("\n| 目标密度 | 均匀召回(B) | 分配召回(B) | 留出增益 | 拟合增益 | 分配 σ_d |")
    print("|---|---:|---:|---:|---:|---:|")
    for t in targets:
        r = [x for x in rows if x[1] == t]
        print(f"| {t} | {np.mean([x[2] for x in r]):.4f} | {np.mean([x[3] for x in r]):.4f} | "
              f"{np.mean([x[3] - x[2] for x in r]) * 100:+.2f}pp | "
              f"{np.mean([x[4] for x in r]) * 100:+.2f}pp | "
              f"{np.mean([x[5] for x in r]):.3f} |")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(table, f, ensure_ascii=False, indent=1)
        print(f"\n[tau table] {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "results/budget_curves.json",
         out=sys.argv[2] if len(sys.argv) > 2 else "")
