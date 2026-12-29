#!/usr/bin/env python3
"""W3 端到端基线臂汇总：dense / twostage / quest / infllm 同任务集横向对比。

    python3 p4_w3_report.py --dir results/p4_arm_e2e --out results/p4/w3_report.md

输入：`--dir` 下形如 `arm_e2e_<arm>.jsonl` 的 p4_harness 产物（同一批 36 个 NIAH 任务）。
输出：
  1) 主表：top1 / tok_acc / lp / 实测密度 / needle_hit / Python 选择耗时；
  2) 相对 dense 的配对 Δ 与配对 bootstrap 95% CI（tok_acc 用 pp，lp 用绝对值）；
  3) 分族（number/word/uuid）与分深度（depth）tok_acc；
  4) 密度对齐检查：各臂实测 dens_global 是否落在同一预算内。

口径说明
  - 所有臂共用同一条「逐 head 块掩码 + vendor PFA」计算路径，只换选择器；
  - `sel_ms/层` 是评估链路里的 Python 参考实现耗时，不是部署成本
    （部署侧为 BlockScoreSelect / BlockRerankSelect kernel）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

import p4_stats as S

ARM_ORDER = ("dense", "twostage", "oracle", "quest", "infllm", "moba", "xattn",
             "static", "random")
LABEL = {"dense": "稠密（无选择）", "twostage": "两段式（本文）", "oracle": "Oracle 上界",
         "quest": "Quest", "infllm": "InfLLM", "moba": "MoBA", "xattn": "XAttention",
         "static": "Static 滑窗", "random": "Random"}


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def mean_of(rows, key):
    v = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def fmt(x, nd=4, pct=False, sign=False):
    if x is None:
        return "—"
    if pct:
        return f"{x * 100:+.{nd - 2}f}pp" if sign else f"{x * 100:.{nd - 2}f}"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def collect(d):
    arms = {}
    for p in sorted(glob.glob(os.path.join(d, "arm_*.jsonl"))):
        rows = load(p)
        if not rows:
            continue
        sel = rows[0].get("selector") or os.path.basename(p)[4:-6]
        if sel not in arms or len(rows) > len(arms[sel]):
            arms[sel] = rows
    return arms


def paired(rows_a, rows_b, metric):
    """返回 (n, mean_b - mean_a, ci_lo, ci_hi)。"""
    _, va, vb, dd = S.pair(rows_a, rows_b, metric)
    m, lo, hi, _ = S.boot_mean_ci(dd)
    return len(dd), m, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    arms = collect(a.dir)
    if "dense" not in arms:
        raise SystemExit("缺少 dense 臂（arm_e2e_dense.jsonl）")
    dense = arms["dense"]
    order = [s for s in ARM_ORDER if s in arms] + [s for s in arms if s not in ARM_ORDER]

    L = []
    L.append("# W3 端到端基线臂（Qwen2.5-14B / 16K / d020 / 36 任务）")
    L.append("")
    L.append("同一批 36 个 NIAH 任务，全部走「逐 head 块掩码 + vendor PFA」计算路径，"
             "只替换选择器；dense 为不掩码的参考臂。")
    L.append("")

    # ---- 主表
    L.append("## 主表")
    L.append("")
    L.append("| arm | n | top1 | tok_acc | Δtok_acc vs dense | lp | Δlp vs dense | 密度 | needle_hit | Python 选择 ms/层 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in order:
        rr = arms[s]
        n = len(rr)
        if s == "dense":
            dt = "—"
            dl = "—"
        else:
            nt, mt, lt, ht = paired(dense, rr, "tok_acc")
            nl, ml, ll, hl = paired(dense, rr, "lp")
            dt = f"{mt * 100:+.2f}pp [{lt * 100:+.2f}, {ht * 100:+.2f}]"
            dl = f"{ml:+.4f} [{ll:+.4f}, {hl:+.4f}]"
        L.append(f"| {s} | {n} | {fmt(mean_of(rr, 'top1'))} | {fmt(mean_of(rr, 'tok_acc'))} | {dt} | "
                 f"{fmt(mean_of(rr, 'lp'))} | {dl} | {fmt(mean_of(rr, 'dens_global'))} | "
                 f"{fmt(mean_of(rr, 'needle_hit'))} | {fmt(mean_of(rr, 'sel_ms_per_layer'), 1)} |")
    L.append("")
    L.append("Δ 的方括号为配对 bootstrap 95% CI（按任务重采样，10000 次）；"
             "tok_acc 以百分点计，lp 为平均对数似然（越大越好）。")
    L.append("")

    # ---- 分族
    kinds = sorted({str(r.get("kind")) for r in dense if r.get("kind")})
    L.append("## 分族 tok_acc")
    L.append("")
    L.append("| arm | " + " | ".join(kinds) + " |")
    L.append("|" + "|".join(["---"] * (len(kinds) + 1)) + "|")
    for s in order:
        cells = []
        for k in kinds:
            sub = [r for r in arms[s] if str(r.get("kind")) == k]
            cells.append(fmt(mean_of(sub, "tok_acc")))
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- 分深度
    depths = sorted({float(r["depth"]) for r in dense if r.get("depth") is not None})
    L.append("## 分深度 tok_acc")
    L.append("")
    L.append("| arm | " + " | ".join(f"d{d}" for d in depths) + " |")
    L.append("|" + "|".join(["---"] * (len(depths) + 1)) + "|")
    for s in order:
        cells = []
        for dd in depths:
            sub = [r for r in arms[s] if r.get("depth") is not None and abs(float(r["depth"]) - dd) < 1e-9]
            cells.append(fmt(mean_of(sub, "tok_acc")))
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- 密度对齐
    L.append("## 密度对齐检查")
    L.append("")
    L.append("| arm | dens_global 均值 | 最小 | 最大 |")
    L.append("|---|---|---|---|")
    for s in order:
        v = [float(r["dens_global"]) for r in arms[s] if r.get("dens_global") is not None]
        if not v:
            L.append(f"| {s} | — | — | — |")
        else:
            L.append(f"| {s} | {np.mean(v):.4f} | {min(v):.4f} | {max(v):.4f} |")
    L.append("")
    L.append("注：`sel_ms/层` 为评估链路里的 Python 参考实现耗时，"
             "仅用于横向排序；部署侧为 BlockScoreSelect（打分）+ BlockRerankSelect（重排）kernel。")
    L.append("")

    txt = "\n".join(L)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "w", encoding="utf-8").write(txt)
        print(f"written {a.out}")


if __name__ == "__main__":
    main()
