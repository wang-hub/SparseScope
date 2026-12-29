#!/usr/bin/env python3
"""W2 结果汇总：同类选择器矩阵 + 任务集扩展，产出论文主表/附录表。

    python3 p4_w2_report.py --dir results/p4_w2_xxx/merged \
        --dense results/p4_reg_full16k/reg_p4_dense.jsonl --out results/p4/w2_report.md

输入：`<selector>__<task>.jsonl`（p4_harness.py --out 产物，可多块拼接），
      dense 基线单独给（同名约定也可直接放在 --dir 里）。
输出：
  1) 每个任务集一张表：tok_acc / lp / needle_hit / mass_recall / 密度 / 选择耗时；
  2) 相对 dense 的配对 Δ（lp 与 tok_acc）及配对 bootstrap 95% CI；
  3) 选择器开销与密度的对齐检查（同预算可比性）。
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

import p4_stats as S

TASKS = ("niah", "ruler", "longbench2", "ppl")
SEL_ORDER = ("dense", "twostage", "single", "quest", "infllm", "moba", "xattn",
             "static", "random", "oracle")
# 每个任务集的主指标（ppl 用负对数似然 lp，越大越好，与 niah 同向）
METRICS = {
    "niah": ("tok_acc", "lp"),
    "ruler": ("tok_acc", "lp"),
    "longbench2": ("tok_acc", "lp"),
    "ppl": ("lp",),
}


def load(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    return rows


def mean_of(rows, key):
    v = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def collect(d, dense_path):
    """返回 {task: {sel: rows}}；dense 可从 --dense 补进来。"""
    out = {t: {} for t in TASKS}
    for n in sorted(os.listdir(d)):
        if not n.endswith(".jsonl"):
            continue
        stem = n[:-6]
        if "__" not in stem:
            continue
        sel, task = stem.split("__", 1)
        if task not in out:
            continue
        out[task][sel] = load(os.path.join(d, n))
    if dense_path and os.path.exists(dense_path):
        rows = load(dense_path)
        task = rows[0].get("task", "niah") if rows else "niah"
        if task in out:
            out[task].setdefault("dense", rows)
    return out


def matrix_table(path, twostage_rows):
    """选择质量矩阵（p4_sel_matrix.py 产物）：同一次 dense 前向的 Q/K 上套各选择器。

    两段式不在此矩阵内（其 keep 由端到端臂产出），若给了 twostage 的 niah 行，
    作为参考行附在表末，便于同口径（needle_hit/mass_recall/dens）横向对照。
    """
    if not path or not os.path.exists(path):
        return []
    rows = load(path)
    if not rows:
        return []
    lines = ["## 选择质量矩阵（同 Q/K，@ d020）", ""]
    lines.append("| selector | n | needle_hit | mass_recall | dens | sel_ms/层 |")
    lines.append("|---|---|---|---|---|---|")
    order = [s for s in SEL_ORDER if s not in ("dense", "twostage")] + ["twostage"]
    for s in order:
        if s == "twostage":
            rr = twostage_rows
        else:
            rr = [r for r in rows if r["selector"] == s]
        if not rr:
            continue
        lines.append(f"| {s} | {len(rr)} | {fmt(mean_of(rr, 'needle_hit'))} | "
                     f"{fmt(mean_of(rr, 'mass_recall'))} | {fmt(mean_of(rr, 'dens_global'))} | "
                     f"{fmt(mean_of(rr, 'sel_ms'), 2)} |")
    lines.append("")
    lines.append("注：`sel_ms/层` 是 Python 参考实现的选择耗时，仅用于横向排序，"
                 "不可当作部署成本（部署侧为 BlockScoreSelect/BlockRerankSelect kernel）。")
    lines.append("")
    # 分族（kind × depth）针命中，用来看选择器在哪个深度区间掉队
    kinds = sorted({str(r["kind"]) for r in rows if r.get("kind")})
    if kinds:
        lines.append("### 矩阵 needle_hit 分族（kind × depth）")
        lines.append("")
        for kind in kinds:
            depths = sorted({float(r["depth"]) for r in rows
                             if r.get("kind") == kind and r.get("depth") is not None})
            lines.append(f"| {kind} | " + " | ".join(f"d{d}" for d in depths) + " |")
            lines.append("|" + "|".join(["---"] * (len(depths) + 1)) + "|")
            for s in order:
                if s == "twostage":
                    continue
                g = defaultdict(dict)
                for r in rows:
                    if r["selector"] == s and r.get("kind") == kind and r.get("needle_hit") is not None:
                        g[float(r["depth"])][r["seed"]] = float(r["needle_hit"])
                cells = []
                for d in depths:
                    v = list(g[d].values())
                    cells.append(fmt(float(np.mean(v)) if v else None, 3))
                lines.append(f"| {s} | " + " | ".join(cells) + " |")
            lines.append("")
    return lines


def pair_delta(a_rows, b_rows, metric):
    """配对 Δ = b - a，返回 (n, delta, lo, hi)。"""
    ka = {S._key(r): r for r in a_rows}
    kb = {S._key(r): r for r in b_rows}
    keys = sorted(set(ka) & set(kb))
    d = [float(kb[k][metric]) - float(ka[k][metric]) for k in keys
         if ka[k].get(metric) is not None and kb[k].get(metric) is not None]
    if len(d) < 3:
        return len(d), None, None, None
    arr = np.array(d)
    _, lo, hi, _ = S.boot_mean_ci(arr, n_boot=10000, alpha=0.05, seed=0)
    return len(d), float(arr.mean()), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="merged 目录（<sel>__<task>.jsonl）")
    ap.add_argument("--dense", default="", help="dense 基线 JSONL（可选）")
    ap.add_argument("--out", default="", help="输出 markdown")
    ap.add_argument("--only", default="", help="只跑这些任务集，逗号分隔")
    ap.add_argument("--matrix", default="", help="选择质量矩阵 JSONL（默认取 --dir/sel_matrix.jsonl）")
    a = ap.parse_args()

    data = collect(a.dir, a.dense)
    tasks = [t for t in TASKS if (not a.only or t in a.only.split(","))]
    lines = ["# W2 汇总：同类方法对比与任务集扩展", ""]
    lines.append(f"数据目录：`{a.dir}`")
    lines.append("")
    mpath = a.matrix or os.path.join(a.dir, "sel_matrix.jsonl")
    lines += matrix_table(mpath, data.get("niah", {}).get("twostage", []))

    for task in tasks:
        sel_rows = data.get(task, {})
        if not sel_rows:
            continue
        sels = [s for s in SEL_ORDER if s in sel_rows] + \
               [s for s in sorted(sel_rows) if s not in SEL_ORDER]
        lines.append(f"## {task}")
        lines.append("")
        hdr = ["selector", "n"]
        for m in METRICS[task]:
            hdr += [m, f"Δ{m}", f"Δ{m} 95%CI"]
        if task == "ppl":
            hdr.append("ppl")
        hdr += ["needle_hit", "mass_recall", "dens", "sel_ms/层", "e2e_ms"]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|" + "|".join(["---"] * len(hdr)) + "|")
        base = sel_rows.get("dense")
        for s in sels:
            rows = sel_rows[s]
            cell = [s, str(len(rows))]
            for m in METRICS[task]:
                mu = mean_of(rows, m)
                cell.append(fmt(mu))
                if base is not None and s != "dense":
                    n, d, lo, hi = pair_delta(base, rows, m)
                    cell += [fmt(d, 4), f"[{fmt(lo,4)}, {fmt(hi,4)}]" if lo is not None else "—"]
                else:
                    cell += ["—", "—"]
            if task == "ppl":
                cell.append(fmt(mean_of(rows, "ppl"), 2))
            cell += [fmt(mean_of(rows, "needle_hit")), fmt(mean_of(rows, "mass_recall")),
                     fmt(mean_of(rows, "dens_global")), fmt(mean_of(rows, "sel_ms_per_layer"), 2),
                     fmt(mean_of(rows, "e2e_ms"), 0)]
            lines.append("| " + " | ".join(cell) + " |")
        lines.append("")

        # 逐子任务（ruler 的 subtask / niah 的 kind）
        fam_key = "kind" if task == "niah" else "subtask"
        if base is not None and any(r.get(fam_key) for r in base):
            fams = sorted({str(r[fam_key]) for r in base if r.get(fam_key)})
            if fams:
                lines.append(f"### {task} 分族 tok_acc")
                lines.append("")
                lines.append("| selector | " + " | ".join(fams) + " |")
                lines.append("|" + "|".join(["---"] * (len(fams) + 1)) + "|")
                for s in sels:
                    g = defaultdict(list)
                    for r in sel_rows[s]:
                        if r.get("tok_acc") is not None:
                            g[str(r.get(fam_key))].append(float(r["tok_acc"]))
                    lines.append("| " + s + " | " + " | ".join(
                        fmt(float(np.mean(g[f])) if g.get(f) else None, 3) for f in fams) + " |")
                lines.append("")

    # 预算对齐检查：同任务集内各选择器的实际密度
    lines.append("## 预算对齐检查（实际密度）")
    lines.append("")
    lines.append("| task | " + " | ".join(SEL_ORDER) + " |")
    lines.append("|" + "|".join(["---"] * (len(SEL_ORDER) + 1)) + "|")
    for task in tasks:
        sel_rows = data.get(task, {})
        if not sel_rows:
            continue
        lines.append("| " + task + " | " + " | ".join(
            fmt(mean_of(sel_rows[s], "dens_global"), 3) if s in sel_rows else "—"
            for s in SEL_ORDER) + " |")
    lines.append("")

    txt = "\n".join(lines)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write(txt + "\n")
        print(f"written {a.out}")


if __name__ == "__main__":
    main()
