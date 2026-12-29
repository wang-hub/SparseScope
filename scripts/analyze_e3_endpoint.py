#!/usr/bin/env python3
"""E3 端点抽检结果对照：36 任务 NIAH，16K，kseg8 两段式。

输出
  1) 主表：model × dens 的 tok_acc / tok_acc_pool / lp / dens_global / top1
  2) 门控：与既有 2s020fix 基线逐项对照（Δlp、Δtok_acc）
  3) C1/C2/C3：以稠密 36 任务为配对基线，任务级配对 bootstrap
"""
import json
import os
import sys

import numpy as np

N_BOOT = 10000
SEED = 20261127

D = "/root/p3"
BASE = {
    ("llama", "dense"): f"{D}/bacc_llama_dense_16384.json",
    ("qwen", "dense"): f"{D}/bacc_qwen_dense_16384.json",
    ("llama", "2s020fix"): f"{D}/bacc_llama_2s020fix_16384.json",
    ("qwen", "2s020fix"): f"{D}/bacc_qwen_2s020fix_16384.json",
}
NEW = {(m, s): f"{D}/bb_{m}_{s}_x36_16384.json"
       for m in ("llama", "qwen") for s in ("016", "020", "026")}


def load(p):
    with open(p) as f:
        return json.load(f)


def rows(d):
    r = d.get("rows") or d.get("tasks") or []
    out = []
    for x in r:
        if isinstance(x, dict) and "lp" in x and "tok_acc" in x:
            out.append(x)
    return out


def key(r):
    return (r.get("kind"), r.get("depth"), r.get("seed"))


def boot_upper(delta, alpha=0.05):
    rng = np.random.default_rng(SEED)
    n = len(delta)
    means = np.array([delta[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    return float(np.percentile(means, 100 * (1 - alpha)))


def pair(dense_rows, sparse_rows):
    a = {key(r): r for r in dense_rows}
    b = {key(r): r for r in sparse_rows}
    ks = sorted(set(a) & set(b), key=str)
    dlp = np.array([float(b[k]["lp"]) - float(a[k]["lp"]) for k in ks])
    dacc = np.array([float(b[k]["tok_acc"]) - float(a[k]["tok_acc"]) for k in ks]) * 100
    dacc_abs = np.array([float(a[k]["tok_acc"]) for k in ks])
    sacc = np.array([float(b[k]["tok_acc"]) for k in ks])
    return ks, dlp, dacc, dacc_abs, sacc


def fmt(x, w=8, p=4):
    return str(round(x, p)).rjust(w)


def main():
    print("== 主表（36 任务，L=16384）==")
    hdr = f"{'model':6}{'dens':>6}{'n':>4}{'tok_acc':>9}{'tok_pool':>10}{'lp':>9}{'dens_g':>8}{'top1':>7}{'tf_em':>7}"
    print(hdr)
    cache = {}
    for m in ("llama", "qwen"):
        for s in ("016", "020", "026"):
            p = NEW[(m, s)]
            if not os.path.exists(p):
                print(f"{m:6}{s:>6}  MISSING")
                continue
            d = load(p)
            cache[(m, s)] = d
            print(f"{m:6}{s:>6}{d.get('n', 0):>4}"
                  f"{d.get('tok_acc', 0):>9.4f}{d.get('tok_acc_pool', 0):>10.4f}"
                  f"{d.get('lp', 0):>9.4f}{d.get('dens_global', 0):>8.3f}"
                  f"{d.get('top1', 0):>7.3f}{d.get('tf_em', 0):>7.3f}")
        b = BASE.get((m, "dense"))
        if b and os.path.exists(b):
            d = load(b)
            cache[(m, "dense")] = d
            print(f"{m:6}{'dense':>6}{d.get('n', 0):>4}"
                  f"{d.get('tok_acc', 0):>9.4f}{d.get('tok_acc_pool', 0):>10.4f}"
                  f"{d.get('lp', 0):>9.4f}{d.get('dens_global', 0):>8.3f}"
                  f"{d.get('top1', 0):>7.3f}{d.get('tf_em', 0):>7.3f}")

    print("\n== 门控：与既有 2s020fix 基线对照 ==")
    for m in ("llama", "qwen"):
        p = BASE.get((m, "2s020fix"))
        d = cache.get((m, "020"))
        if not (p and os.path.exists(p) and d):
            continue
        b = load(p)
        print(f"  {m}: 2s020fix tok_acc={b.get('tok_acc'):.4f} lp={b.get('lp'):.4f} dens={b.get('dens_global'):.3f}"
              f" | new d020 tok_acc={d.get('tok_acc'):.4f} lp={d.get('lp'):.4f} dens={d.get('dens_global'):.3f}"
              f" | Δtok={100*(d.get('tok_acc')-b.get('tok_acc')):+.2f}pp Δlp={d.get('lp')-b.get('lp'):+.4f}")

    print("\n== C1/C2/C3（配对基线=稠密）==")
    for m in ("llama", "qwen"):
        dp = BASE.get((m, "dense"))
        if not (dp and os.path.exists(dp)):
            continue
        drow = rows(load(dp))
        for s in ("016", "020", "026"):
            d = cache.get((m, s))
            if not d:
                continue
            srow = rows(d)
            if not srow:
                print(f"  {m} {s}: rows 缺失，跳过")
                continue
            ks, dlp, dacc, dacc_abs, sacc = pair(drow, srow)
            if len(ks) == 0:
                print(f"  {m} {s}: 无可配对任务")
                continue
            up = boot_upper(dlp)
            c3 = int(np.sum((dacc_abs >= 0.50) & (sacc < 0.15)))
            print(f"  {m:5} s={s}: n={len(ks):3d} dlp_mean={dlp.mean():+.4f} "
                  f"upper95={up:+.4f} dtok={dacc.mean():+.2f}pp "
                  f"C1={'PASS' if up <= 0.20 else 'FAIL'} "
                  f"C2={'PASS' if dlp.mean() >= -0.10 else 'FAIL'} "
                  f"C3={c3} {'PASS' if c3 == 0 else 'FAIL'}")


if __name__ == "__main__":
    main()
