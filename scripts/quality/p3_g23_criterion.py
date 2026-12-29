#!/usr/bin/env python3
"""G2-3 判据的可分辨性分析：用现有 36 任务数据估计各指标的不确定度。

问题：现行判据「平均降幅 <2pp 且无单任务 >5pp」在 546 token 口径下不可分辨
（1 token = 0.74pp）。本脚本回答两件事：
  1. 若改用连续指标（Δlp、Δtop1），36 任务能否给出足够窄的置信区间；
  2. 若坚持 tok_acc 判据，需要多少任务才能把半宽压到 ±2pp。

用法：
    python p3_g23_criterion.py <sparse.json> <dense.json>
"""
import json
import sys

import numpy as np

RNG = np.random.default_rng(20261119)
NB = 20000


def load(p):
    with open(p, encoding="utf-8-sig") as f:
        return json.load(f)


def key(r):
    return (r["seed"], r["kind"], r["depth"])


def paired_ci(v, nb=NB):
    v = np.asarray(v, dtype=float)
    bs = RNG.choice(v, size=(nb, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return v.mean(), lo, hi


def main():
    sp, de = load(sys.argv[1]), load(sys.argv[2])
    sk = {key(r): r for r in sp["rows"]}
    dk = {key(r): r for r in de["rows"]}
    ks = sorted(set(sk) & set(dk))
    print(f"任务数={len(ks)}，token 总数={sum(dk[k]['n'] for k in ks)}")

    for field, scale, unit in (("tok_acc", 100.0, "pp"), ("lp", 1.0, ""), ("top1", 100.0, "pp")):
        d = np.array([sk[k][field] - dk[k][field] for k in ks], dtype=float) * scale
        m, lo, hi = paired_ci(d)
        print(f"Δ{field:8s}: mean={m:+.4f}{unit}, 95%CI=[{lo:+.4f}, {hi:+.4f}]，半宽={(hi - lo) / 2:.4f}{unit}")

    # 用 token 数加权的 pooled 口径（等价于把所有 token 摊平）
    n_tok = np.array([dk[k]["n"] for k in ks], dtype=float)
    ok_s = np.array([sk[k]["n_ok"] for k in ks], dtype=float)
    ok_d = np.array([dk[k]["n_ok"] for k in ks], dtype=float)
    d_tok = (ok_s - ok_d) / n_tok
    m, lo, hi = paired_ci(d_tok * 100)
    print(f"Δtok_acc(pooled per-task ratio): mean={m:+.4f}pp, CI=[{lo:+.4f}, {hi:+.4f}]")

    # 需要多少任务才能把 tok_acc 半宽压到 ±2pp（按当前任务间方差反推）
    d = np.array([sk[k]["tok_acc"] - dk[k]["tok_acc"] for k in ks], dtype=float)
    sd = d.std(ddof=1)
    n_req = (1.96 * sd / 0.02) ** 2
    print(f"\n任务间 Δtok_acc 标准差={sd * 100:.2f}pp；要把 95%CI 半宽压到 ±2pp 需 n≈{n_req:.0f} 任务"
          f"（当前 {len(ks)}）")

    # 按 depth / kind 拆分 Δlp，找残余风险区间
    print("\n按 depth 拆 Δlp（sparse-dense）：")
    for dep in sorted({k[2] for k in ks}):
        v = [sk[k]["lp"] - dk[k]["lp"] for k in ks if k[2] == dep]
        m, lo, hi = paired_ci(v)
        print(f"  depth={dep:.2f}: mean={m:+.4f}, CI=[{lo:+.4f}, {hi:+.4f}], n={len(v)}")
    print("\n按 kind 拆 Δlp：")
    for kd in sorted({k[1] for k in ks}):
        v = [sk[k]["lp"] - dk[k]["lp"] for k in ks if k[1] == kd]
        m, lo, hi = paired_ci(v)
        print(f"  {kd:6s}: mean={m:+.4f}, CI=[{lo:+.4f}, {hi:+.4f}], n={len(v)}")

    print("\n按 kind×depth 拆 Δlp（稀疏-稠密）：")
    for kd in sorted({k[1] for k in ks}):
        cells = []
        for dep in sorted({k[2] for k in ks}):
            v = [sk[k]["lp"] - dk[k]["lp"] for k in ks if k[1] == kd and k[2] == dep]
            cells.append(f"d{dep:.2f}={np.mean(v):+.3f}")
        print(f"  {kd:6s}: " + "  ".join(cells))

    # 逐 depth / kind 的 Δtok_acc，用来看局部短板是否可分辨
    print("\n按 depth 拆 Δtok_acc（pp）：")
    for dep in sorted({k[2] for k in ks}):
        v = [(sk[k]["tok_acc"] - dk[k]["tok_acc"]) * 100 for k in ks if k[2] == dep]
        m, lo, hi = paired_ci(v)
        print(f"  depth={dep:.2f}: mean={m:+.2f}pp, CI=[{lo:+.2f}, {hi:+.2f}], n={len(v)}")
    print("\n按 kind 拆 Δtok_acc（pp）：")
    for kd in sorted({k[1] for k in ks}):
        v = [(sk[k]["tok_acc"] - dk[k]["tok_acc"]) * 100 for k in ks if k[1] == kd]
        m, lo, hi = paired_ci(v)
        print(f"  {kd:6s}: mean={m:+.2f}pp, CI=[{lo:+.2f}, {hi:+.2f}], n={len(v)}")

    # Δlp 等价性检验所需样本量：单侧 95% 上界 < margin
    dlp = np.array([sk[k]["lp"] - dk[k]["lp"] for k in ks], dtype=float)
    sd_lp = dlp.std(ddof=1)
    ub = dlp.mean() + 1.645 * sd_lp / np.sqrt(len(dlp))
    print(f"\n任务间 Δlp 标准差={sd_lp:.3f}；单侧 95% 上界={ub:+.4f}"
          f"（当前 n={len(dlp)}，均值 {dlp.mean():+.3f}）")
    print("单侧 95% 上界要达到给定 margin 所需 n：")
    for mg in (0.05, 0.10, 0.20, 0.30):
        # 上界 = mean + 1.645*sd/sqrt(n) < mg
        need = ((1.645 * sd_lp) / max(mg - dlp.mean(), 1e-6)) ** 2
        print(f"  margin={mg:.2f}: n≈{need:.0f}")

    # 任务级崩溃护栏：稠密本身能做（tok_acc>=0.5）而稀疏崩掉（<0.15）
    # 不用相对降幅：number/word 只有 6-7 个 token，1 token 就是 14-17pp，相对降幅全是噪声
    print("\n任务级崩溃（dense>=0.50 且 sparse<0.15）：")
    bad = []
    for k in ks:
        a, b = sk[k]["tok_acc"], dk[k]["tok_acc"]
        if b >= 0.50 and a < 0.15:
            bad.append((k, a, b))
    print(f"  崩溃数={len(bad)}")
    for k, a, b in bad:
        print(f"  seed={k[0]} {k[1]:6s} d={k[2]:.2f} n={dk[k]['n']}: "
              f"sparse={a:.3f} dense={b:.3f}")
    print("  参考：稠密本身 <0.50 的任务（不可用于崩溃判定）")
    for k in ks:
        if dk[k]["tok_acc"] < 0.50:
            print(f"  seed={k[0]} {k[1]:6s} d={k[2]:.2f} n={dk[k]['n']:2d}: "
                  f"sparse={sk[k]['tok_acc']:.3f} dense={dk[k]['tok_acc']:.3f}")

    # 逐任务 Δtok_acc / Δlp 排序，定位最差样本
    print("\nΔtok_acc 最差 8 个任务：")
    order = sorted(ks, key=lambda k: sk[k]["tok_acc"] - dk[k]["tok_acc"])
    for k in order[:8]:
        print(f"  seed={k[0]} {k[1]:6s} d={k[2]:.2f} n={dk[k]['n']:2d} "
              f"tok_acc {sk[k]['tok_acc']:.3f} vs {dk[k]['tok_acc']:.3f} "
              f"({(sk[k]['tok_acc'] - dk[k]['tok_acc']) * 100:+.1f}pp) "
              f"lp {sk[k]['lp']:+.3f} vs {dk[k]['lp']:+.3f}")


if __name__ == "__main__":
    main()
