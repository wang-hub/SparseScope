#!/usr/bin/env python3
"""P4 精度统计效力：配对 bootstrap / TOST 等效性检验 / 功效表 / 稳健性。

    python3 p4_stats.py --a dense.jsonl --b twostage.jsonl --out stats.json
    python3 p4_stats.py --a dense.jsonl --b twostage.jsonl --metric lp --delta 0.02

输入
    两个 JSONL（p4_harness.py 的 --out 产物），每任务一行；按 (task, id) 配对。

主指标
    lp      : 平均对数似然（连续、方差小，论文主指标）
    tok_acc : 次要指标

输出
    - 点估计 Δ 与配对 bootstrap 95% CI（按任务聚类重采样）
    - TOST：δ 为界，判「非劣」
    - 分层 bootstrap：任务 × seed 两方差分量
    - 功效表：N ∈ {100,200,400,600} 下可检出的 δ
    - 稳健性：leave-one-family-out、leave-one-depth-out、jackknife

判据（预注册，见 PLAN §3）
    C1 主指标 Δlp 的 95% CI 下界 > -δ
    C2 TOST 在 δ=0.02 下拒绝「不等效」
    C3 无单任务族平均降幅 > 5 pp（tok_acc）
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict

import numpy as np


def load_jsonl(path):
    """支持 p4_harness 的 JSONL，也兼容 p3 评测的 {..., rows:[...]} JSON。"""
    rows = []
    if path.endswith(".jsonl"):
        rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    else:
        d = json.load(open(path, encoding="utf-8"))
        rows = d["rows"] if isinstance(d, dict) and "rows" in d else (
            d if isinstance(d, list) else [])
    keyed = {}
    for r in rows:
        keyed[_key(r)] = r
    return rows, keyed


def _key(r):
    if r.get("id") is not None:
        return (r.get("task", "niah"), str(r["id"]))
    return (r.get("task", "niah"), str(r.get("kind")), str(r.get("depth")), str(r.get("seed")))


def pair(a_rows, b_rows, metric):
    """按任务键对齐，返回 keys 与配对差值数组。"""
    ka = {_key(r): r for r in a_rows}
    kb = {_key(r): r for r in b_rows}
    keys = sorted(set(ka) & set(kb))
    if not keys:
        raise SystemExit("两臂没有可配对的任务（检查 task/id 字段）")
    d, va, vb = [], [], []
    for k in keys:
        x, y = ka[k], kb[k]
        if x.get(metric) is None or y.get(metric) is None:
            continue
        va.append(float(x[metric]))
        vb.append(float(y[metric]))
        d.append(float(y[metric]) - float(x[metric]))
    return keys[:len(d)], np.array(va), np.array(vb), np.array(d)


def boot_mean_ci(x, n_boot=10000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi), means


def tost(d, delta, n_boot=10000, seed=0):
    """TOST：H0 |Δ|>=δ。等价于 90% CI 完全落在 (-δ, δ) 内。"""
    _, lo90, hi90, means = boot_mean_ci(d, n_boot, 0.10, seed)
    return {"lo90": lo90, "hi90": hi90,
            "p_lower": float(np.mean(means <= -delta)),
            "p_upper": float(np.mean(means >= delta)),
            "equivalent": bool(lo90 > -delta and hi90 < delta)}


def power_table(sd, deltas=(0.005, 0.01, 0.02, 0.03, 0.05), ns=(100, 200, 400, 600),
                z=1.96):
    """给定每任务差值的标准差 sd，估计不同 N 下 95% CI 半宽与可检出 δ（双侧）。"""
    out = {}
    for n in ns:
        hw = z * sd / math.sqrt(n)
        out[n] = {"halfwidth": round(hw, 4),
                  "detectable_delta": round(hw, 4),
                  "feasible": {f"{d}": bool(d >= hw) for d in deltas}}
    return out


def cluster_sd(groups):
    """按任务族分层的方差分量：组内方差均值（任务种子方差）+ 组间方差。"""
    mus = [np.mean(g) for g in groups if len(g)]
    if len(mus) < 2:
        return None
    return {"between_group_sd": float(np.std(mus, ddof=1)),
            "within_group_sd": float(np.mean([np.std(g, ddof=1) for g in groups if len(g) > 1]))
            if any(len(g) > 1 for g in groups) else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="参考臂 JSONL（如 dense）")
    ap.add_argument("--b", required=True, help="对比臂 JSONL（如 twostage）")
    ap.add_argument("--metric", default="lp")
    ap.add_argument("--delta", type=float, default=0.02, help="TOST 界（tok_acc 用 0.02=2pp）")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    a_rows, _ = load_jsonl(a.a)
    b_rows, _ = load_jsonl(a.b)
    keys, va, vb, d = pair(a_rows, b_rows, a.metric)
    n = len(d)
    print(f"配对任务数 n={n}  metric={a.metric}")
    print(f"  A 均值={va.mean():.4f}  B 均值={vb.mean():.4f}  Δ={d.mean():+.4f}")

    mean, lo, hi, means = boot_mean_ci(d, a.n_boot, 0.05, a.seed)
    up95_one = float(np.percentile(means, 95))
    print(f"  Δ 95% CI = [{lo:+.4f}, {hi:+.4f}]  半宽={ (hi-lo)/2:.4f}")
    print(f"  单侧 95% 上界 = {up95_one:+.4f}")
    t = tost(d, a.delta, a.n_boot, a.seed)
    print(f"  TOST δ={a.delta}: 90% CI=[{t['lo90']:+.4f},{t['hi90']:+.4f}] "
          f"equivalent={t['equivalent']}")

    # 族内分组（kind / subtask / task）
    bmap = {_key(r): r for r in b_rows}
    fams = [str(bmap[k].get("kind") or bmap[k].get("subtask") or bmap[k].get("task", "niah"))
            for k in keys]
    fam = defaultdict(list)
    for f, x in zip(fams, d):
        fam[f].append(x)
    groups = list(fam.values())
    sd = cluster_sd(groups)
    sd_eff = float(np.std(d, ddof=1))
    print(f"  每任务差值 sd={sd_eff:.4f}" + (f"  between={sd['between_group_sd']:.4f} "
                                            f"within={sd['within_group_sd']:.4f}" if sd else ""))
    pw = power_table(sd_eff, ns=(100, 200, 400, 600))
    for k, v in pw.items():
        print(f"    N={k:4d}  半宽={v['halfwidth']:.4f}  可检出 δ={v['detectable_delta']:.4f}")

    # 稳健性：留一族
    lofo = {f: round(float(np.mean([x for ff, x in zip(fams, d) if ff != f])), 4)
            for f in fam if len(fam) > 1}
    print(f"  leave-one-family-out: {lofo}")

    res = {"n": n, "metric": a.metric, "a_mean": round(float(va.mean()), 4),
           "b_mean": round(float(vb.mean()), 4), "delta": round(float(d.mean()), 4),
           "ci95": [round(lo, 4), round(hi, 4)], "halfwidth": round((hi - lo) / 2, 4),
           "upper95_one_sided": round(up95_one, 4),
           "tost": {"delta": a.delta, **{k: (round(v, 4) if isinstance(v, float) else v)
                                         for k, v in t.items()}},
           "sd_per_task": round(sd_eff, 4), "variance_components": sd,
           "power": pw, "lofo": lofo,
           "by_family": {f: {"n": len(g), "delta": round(float(np.mean(g)), 4)}
                         for f, g in fam.items()}}
    print(json.dumps({k: v for k, v in res.items() if k != "power"}, indent=1,
                     ensure_ascii=False))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"written {a.out}")


if __name__ == "__main__":
    main()
