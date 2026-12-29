#!/usr/bin/env python3
"""E3 speedup 趋势对照：310P 网格（/root/e3_trend）vs 310B E1（e1_results.csv）。

310P 侧网格与 310B E1 完全同口径（L∈{2048,4096,8192,16384}，Hq=Hkv=8，cfg=1 dense 基线，
cfg=0 s∈{1.0,0.5,0.3,0.2,0.1}），因此可直接比 speedup = t_dense / t_sparse 的随 L、s 趋势。

注意口径差异：310B E1 取 3 次平均；310P 取 5 次中位数（warmup 1）。绝对时间不作对等结论。

用法（310P 容器内或本地均可，只要路径可达）：
    python e3_trend_table.py --trend-dir /root/e3_trend --manifest /root/e3_trend_manifest.txt \
        --e1 <path>/e1_results.csv --out-prefix e3_trend
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

S_LIST = [1.0, 0.5, 0.3, 0.2, 0.1]
GEN_RE = re.compile(
    r"^\[(L\d+_cfg\d+_s\d+)\] gen .*dens_target=([\d.]+) dens_real=([\d.]+)")


def tag_of(L: int, cfg: int, s: float) -> str:
    return f"L{L}_cfg{cfg}_s{int(round(s * 100)):02d}"


def parse_manifest(path: str) -> dict[str, float]:
    dens = {}
    if not os.path.isfile(path):
        return dens
    with open(path, encoding="utf-8", errors="ignore") as f:
        first = f.readline()
    if first.strip().startswith("case,"):
        with open(path, encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                cas = r["case"]
                tag = cas[5:] if cas.startswith("case_") else cas
                dens[tag] = float(r["dens_real"])
        return dens
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = GEN_RE.match(line.strip())
        if m:
            dens[m.group(1)] = float(m.group(3))
    return dens


def load_310p(trend_dir: str) -> dict[str, float]:
    ms = {}
    for p in glob.glob(os.path.join(trend_dir, "*", "e3_310p.json")):
        j = json.load(open(p, encoding="utf-8"))
        ms[j["case_dir"]] = float(j["ms_median"])
    return ms


def load_310b(csv_path: str) -> dict[tuple[int, int, float], tuple[float, float]]:
    rows = {}
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        if r["Hq"] == "8" and r["Hkv"] == "8":
            rows[(int(r["L"]), int(r["cfg"]), float(r["dens_target"]))] = (
                float(r["dens_real"]), float(r["avg_ms"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trend-dir", default="/root/e3_trend")
    ap.add_argument("--manifest", default="/root/e3_trend/manifest.csv")
    ap.add_argument("--e1", required=True)
    ap.add_argument("--out-prefix", default="e3_trend")
    a = ap.parse_args()

    dens_p = parse_manifest(a.manifest)
    ms_p = load_310p(a.trend_dir)
    b = load_310b(a.e1)

    out_rows = []
    for L in (2048, 4096, 8192, 16384):
        dtag = tag_of(L, 1, 1.0)
        dense_p = ms_p.get(dtag)
        dense_b = b.get((L, 1, 1.0), (1.0, None))[1]
        for s in S_LIST:
            tag = tag_of(L, 0, s)
            if tag not in ms_p:
                continue
            dr_p = dens_p.get(tag, s)
            t_p = ms_p[tag]
            sp_p = dense_p / t_p if dense_p else None
            eb = b.get((L, 0, s))
            t_b = eb[1] if eb else None
            dr_b = eb[0] if eb else None
            sp_b = dense_b / t_b if (dense_b and t_b) else None
            out_rows.append({
                "L": L, "s_target": s,
                "dens_real_310p": round(dr_p, 4),
                "dens_real_310b": round(dr_b, 4) if dr_b is not None else "",
                "t_ms_310p": round(t_p, 3),
                "t_ms_310b": round(t_b, 3) if t_b is not None else "",
                "dense_ms_310p": round(dense_p, 3) if dense_p else "",
                "dense_ms_310b": round(dense_b, 3) if dense_b else "",
                "speedup_310p": round(sp_p, 3) if sp_p else "",
                "speedup_310b": round(sp_b, 3) if sp_b else "",
                "eff_310p": f"{sp_p * dr_p * 100:.0f}%" if sp_p else "",
                "eff_310b": f"{sp_b * dr_b * 100:.0f}%" if (sp_b and dr_b) else "",
            })

    fields = list(out_rows[0].keys()) if out_rows else []
    with open(f"{a.out_prefix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)

    lines = [
        "| L | s_target | dens_real(310P) | t 310P (ms) | speedup 310P | t 310B (ms) | speedup 310B | eff 310P | eff 310B |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in out_rows:
        lines.append(
            f"| {r['L']} | {r['s_target']:.1f} | {r['dens_real_310p']:.3f} | {r['t_ms_310p']:.2f} | "
            f"{r['speedup_310p']:.2f}× | {r['t_ms_310b']} | {r['speedup_310b']}× | {r['eff_310p']} | {r['eff_310b']} |")
    md = "\n".join(lines)
    with open(f"{a.out_prefix}.md", "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    print(f"\nwritten {a.out_prefix}.csv / {a.out_prefix}.md ({len(out_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
