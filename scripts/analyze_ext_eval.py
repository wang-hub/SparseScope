#!/usr/bin/env python3
"""配对分析：稠密 vs 稀疏，同一任务集逐行配对，给 Δlp / Δtok_acc 的 bootstrap 95% CI。

用法:
  python3 analyze_ext_eval.py --dense dense_32k.json --sparse s020_32k.json \
      --pair kind,depth --label 32K
"""
import argparse
import json

import numpy as np


def load(p):
    d = json.load(open(p, encoding="utf-8"))
    return d


def key_of(row, keys):
    return tuple(row.get(k) for k in keys)


def boot_ci(x, n=20000, seed=12345):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--sparse", required=True)
    ap.add_argument("--pair", default="kind,depth", help="配对键，逗号分隔")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    D, S = load(a.dense), load(a.sparse)
    keys = [k for k in a.pair.split(",") if k]
    dmap = {key_of(r, keys): r for r in D["rows"]}
    smap = {key_of(r, keys): r for r in S["rows"]}
    common = [k for k in dmap if k in smap]
    common.sort()

    dlp = [smap[k]["lp"] - dmap[k]["lp"] for k in common]
    dtok = [smap[k]["tok_acc"] - dmap[k]["tok_acc"] for k in common]
    lo, hi = boot_ci(dlp)
    tlo, thi = boot_ci(dtok)

    print(f"=== {a.label}  n_pairs={len(common)} ===")
    print(f"dense : tok_acc={D['tok_acc']:.4f} lp={D['lp']:.4f} top1={D['top1']:.4f}")
    print(f"sparse: tok_acc={S['tok_acc']:.4f} lp={S['lp']:.4f} top1={S['top1']:.4f}"
          f" dens_global={S.get('dens_global')}")
    print(f"Δlp  point={np.mean(dlp):+.4f}  95%CI=[{lo:+.4f},{hi:+.4f}]")
    print(f"Δtok point={np.mean(dtok):+.4f}  95%CI=[{tlo:+.4f},{thi:+.4f}]")
    print("--- per-pair ---")
    for k in common:
        print(f"  {k}: dense lp={dmap[k]['lp']:+.3f} tok={dmap[k]['tok_acc']:.3f} | "
              f"sparse lp={smap[k]['lp']:+.3f} tok={smap[k]['tok_acc']:.3f}")


if __name__ == "__main__":
    main()
