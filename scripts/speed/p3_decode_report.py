#!/usr/bin/env python3
"""P3 decode 静态 keep 复用：批量结果汇总。

读 p3_decode_reuse.py 产出的若干 json，输出 markdown 表格与关键派生量：
  static      : prefill 块表在 decode 第 t 步覆盖的真实注意力质量（含新块，随步数衰减）
  static_pre  : 只统计 prefill 段的覆盖（不受新生成 token 影响）
  win         : static + 最近 win 个块的滑动窗口兜底
  oracle      : 同预算按真实质量 top-k 的天花板
  gap         : oracle − win，滑动窗口之后还剩多少可争取空间
  decay       : static 对步数的线性斜率（每步掉多少）

用法：
    python scripts/speed/p3_decode_report.py <dir> [more.json ...]
"""
import glob
import json
import os
import sys

import numpy as np


def fit_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def one(path):
    with open(path, encoding="utf-8-sig") as f:
        r = json.load(f)
    ps = r["per_step"]
    t = [p["t"] for p in ps]
    out = {
        "file": os.path.basename(path),
        "dens": r["dens"],
        "kind": r["kind"],
        "win_cfg": r.get("win"),
        "depth": r.get("depth"),
        "steps": r["steps"],
        "static_t0": ps[0]["static"],
        "static_tN": ps[-1]["static"],
        "decay": round(fit_slope(t, [p["static"] for p in ps]), 5),
        "static_pre": round(float(np.mean([p["static_pre"] for p in ps])), 4),
        "win": round(float(np.mean([p["win"] for p in ps])), 4),
        "oracle": round(float(np.mean([p["oracle"] for p in ps])), 4),
        "jacc": round(float(np.mean([p["jacc"] for p in ps])), 4),
    }
    out["gap"] = round(out["oracle"] - out["win"], 4)
    for k in ("agg_first8", "agg_last8"):
        if k in r:
            out[k] = {f: r[k][f] for f in ("static", "static_pre", "win", "oracle") if f in r[k]}
    if "needle_hit" in ps[0]:
        out["needle_hit"] = round(float(np.mean([p["needle_hit"] for p in ps])), 4)
        out["needle_rank"] = int(np.median([p["needle_rank_med"] for p in ps]))
    lay = r.get("per_layer", [])
    if lay:
        worst = min(lay, key=lambda z: z["static"])
        out["layer_worst"] = worst["layer"]
        out["layer_worst_static"] = worst["static"]
        out["layer_static"] = [z["static"] for z in lay]
        out["layer_win"] = [z["win"] for z in lay]
    return out


def main():
    args = sys.argv[1:]
    paths = []
    for a in args:
        paths += sorted(glob.glob(os.path.join(a, "decode_reuse_*.json"))) if os.path.isdir(a) else [a]
    if not paths:
        print("no input")
        return
    rows = [one(p) for p in paths]

    hdr = ("| 配置 | 窗口 | 步数 | static@t0 | static@tN | 每步衰减 | static_pre | +窗口 | oracle | gap | jacc | needle_hit |")
    print(hdr)
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['kind']} d{int(r['dens'] * 100):03d} | {r.get('win_cfg')} | {r['steps']} | "
              f"{r['static_t0']:.3f} | {r['static_tN']:.3f} | {r['decay']:+.4f} | "
              f"{r['static_pre']:.3f} | {r['win']:.3f} | {r['oracle']:.3f} | "
              f"{r['gap']:.3f} | {r['jacc']:.3f} | {r.get('needle_hit', float('nan')):.3f} |")
    print()
    for r in rows:
        if "agg_first8" in r:
            f8, l8 = r["agg_first8"], r["agg_last8"]
            print(f"{r['file']}: 前8步 static={f8['static']:.3f} win={f8['win']:.3f} "
                  f"oracle={f8['oracle']:.3f}；后8步 static={l8['static']:.3f} "
                  f"win={l8['win']:.3f} oracle={l8['oracle']:.3f}")
        if "layer_static" in r:
            print("  逐层 static: " + " ".join(f"L{i}:{v:.2f}" for i, v in
                                              enumerate(r["layer_static"])))
            print("  逐层 win   : " + " ".join(f"L{i}:{v:.2f}" for i, v in
                                              enumerate(r["layer_win"])))
        if "layer_worst" in r:
            print(f"  最差层 L{r['layer_worst']} static={r['layer_worst_static']:.3f}, "
                  f"needle_rank_med={r.get('needle_rank')}")


if __name__ == "__main__":
    main()
