#!/usr/bin/env python3
"""E5-c 汇总：把本地对拍与板端计时日志合并为 e5c_results.csv。

每行输入一个用例，字段以逗号分隔：
    layer,L,mode,case_dir,ref_bin,out_bin,bench_log

用法：
    python e5c_collect.py --out e5c_results.csv \
        --spec "13,4096,real,./case_l13_L4096_real,./ref_l13_L4096_real/ref.bin,./out.l13.L4096.real.bin,./e5c_l13_L4096_real.log" \
        --spec "13,4096,rand,./case_l13_L4096_rand,./ref_l13_L4096_rand/ref.bin,./out.l13.L4096.rand.bin,./e5c_l13_L4096_rand.log"

bench_log 是板端 e5c_run.sh / sfa_test 的运行日志，取其中最后一个 avg_ms。
输出列：layer,L,mode,maxrel,relL2,ms,pass（e3_table.py 直接读取）。
"""
from __future__ import annotations

import argparse
import csv
import os
import re

import numpy as np

BLK = 128


def parse_spec(spec):
    parts = [x.strip() for x in spec.split(",")]
    if len(parts) != 7:
        raise ValueError("spec 需要 7 个字段: layer,L,mode,case_dir,ref_bin,out_bin,bench_log")
    layer, L, mode, case_dir, ref_bin, out_bin, log = parts
    return {"layer": int(layer), "L": int(L), "mode": mode, "case_dir": case_dir,
            "ref": ref_bin, "out": out_bin, "log": log}


def check_case(layer, L, mode, case_dir, ref_bin, out_bin, log, tol):
    with open(os.path.join(case_dir, "meta.txt")) as f:
        Hq, Hkv, Lc, D, cfg = [int(x) for x in f.read().split()]
    if Lc != L:
        raise ValueError("meta L=%d != spec L=%d (%s)" % (Lc, L, case_dir))
    ref = np.fromfile(ref_bin, np.float32).reshape(Hq, L, D)
    out = np.fromfile(out_bin, np.float16).reshape(Hq, L, D).astype(np.float32)
    diff = np.abs(out - ref)
    denom = max(float(np.abs(ref).max()), 1e-9)
    maxrel = float(diff.max() / denom)
    relL2 = float(np.sqrt((diff.astype(np.float64) ** 2).sum()) /
                  max(np.sqrt((ref.astype(np.float64) ** 2).sum()), 1e-9))
    ms = None
    with open(log, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"avg_ms=([\d.]+)", line)
            if m:
                ms = float(m.group(1))
    if ms is None:
        raise ValueError("no avg_ms in %s" % log)
    passed = bool(maxrel < tol and not np.isnan(out).any() and not np.isinf(out).any())
    return {"layer": layer, "L": L, "mode": mode,
            "maxrel": "%.6e" % maxrel, "relL2": "%.6e" % relL2,
            "ms": "%.3f" % ms, "pass": passed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="e5c_results.csv")
    ap.add_argument("--spec", action="append", default=[],
                    help="layer,L,mode,case_dir,ref_bin,out_bin,bench_log")
    ap.add_argument("--tol", type=float, default=5e-3)
    a = ap.parse_args()
    if not a.spec:
        ap.error("at least one --spec is required")
    rows = []
    for s in a.spec:
        c = parse_spec(s)
        rows.append(check_case(c["layer"], c["L"], c["mode"], c["case_dir"],
                               c["ref"], c["out"], c["log"], a.tol))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "L", "mode", "maxrel",
                                          "relL2", "ms", "pass"])
        w.writeheader()
        w.writerows(rows)
    print("written %s rows=%d" % (a.out, len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
