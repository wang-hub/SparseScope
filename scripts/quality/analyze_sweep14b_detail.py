#!/usr/bin/env python3
"""14B 六档密度扫描的逐档分布诊断：解释 C1 单侧上界为何非单调。"""
import glob
import json
import os

import numpy as np

DIR = os.environ.get("SWEEP14B_DIR", "results/sweep14b")
DENSE = os.path.join(DIR, "gate14b_dense_16k.json")


def key(r):
    return (str(r["kind"]), str(r["depth"]), str(r["seed"]))


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 95), np.percentile(m, 97.5)


d = json.load(open(DENSE, encoding="utf-8-sig"))
dk = {key(r): r for r in d["rows"]}

print(f"dense lp={d['lp']:.4f} tok_acc={d['tok_acc']:.4f} n={len(dk)}")
print(f"{'tier':>5} {'n':>3} {'mean':>8} {'sd':>7} {'SE':>6} {'med':>7} "
      f"{'up95':>7} {'CI95':>17} {'#>0.05':>7} {'#<-0.10':>7} {'max':>7} {'min':>7}")
for f in sorted(glob.glob(os.path.join(DIR, "s2s0*_x36_16384.json"))):
    tier = os.path.basename(f)[3:6]
    s = json.load(open(f, encoding="utf-8-sig"))
    sk = {key(r): r for r in s["rows"]}
    ks = sorted(set(dk) & set(sk))
    dl = np.array([sk[k]["lp"] - dk[k]["lp"] for k in ks])
    lo, up, hi = boot(dl)
    maxk = max(ks, key=lambda k: sk[k]["lp"] - dk[k]["lp"])
    mink = min(ks, key=lambda k: sk[k]["lp"] - dk[k]["lp"])
    print(f"{tier:>5} {len(dl):>3} {dl.mean():>+8.4f} {dl.std(ddof=1):>7.4f} "
          f"{dl.std(ddof=1)/np.sqrt(len(dl)):>6.4f} {np.median(dl):>+7.4f} "
          f"{up:>+7.4f} [{lo:>+7.4f},{hi:>+7.4f}] "
          f"{int((dl>0.05).sum()):>7} {int((dl<-0.10).sum()):>7} "
          f"{dl.max():>+7.3f} {dl.min():>+7.3f}")
    print(f"      worst={mink} d={sk[mink]['lp']-dk[mink]['lp']:+.3f} | "
          f"best={maxk} d={sk[maxk]['lp']-dk[maxk]['lp']:+.3f}")
