#!/usr/bin/env python3
"""W5 汇总：跨模型 × 跨任务的真实速度表（dense PFA vs 本文 SFA）。

    python p5_report.py --json ttft_all.json --out p5_speed.md

口径
  - dense 臂按 (模型, L) 测一次（形状决定耗时，与文本无关），作为该模型所有任务的公共分母；
  - 稀疏臂逐样本测，任务内取中位；
  - 加速比给两列：`仅换 attention 核`（不含选择）与`含选择`（叠加 kernel 实测
    11.0 + 19.76 = 30.76 ms/层）。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

TASKS = ("ruler", "longbench2", "ppl")
LBL = {"ruler": "RULER", "longbench2": "LongBench2", "ppl": "PPL"}


def load(p):
    return json.load(open(p, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="可逗号分隔多个 json（逐模型分进程产出）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    recs = []
    for p in a.json.split(","):
        if p.strip():
            recs.extend(load(p.strip()))
    dense = {r["model"]: r for r in recs if r["arm"] == "dense"}
    sparse = defaultdict(list)
    for r in recs:
        if r["arm"] == "sfa":
            sparse[(r["model"], r["task"])].append(r)

    lines = ["# W5 跨模型 × 跨任务真实速度（16K，d020）", ""]
    lines.append("| 模型 | 任务 | n | 密度 | dense TTFT (ms) | 稀疏 TTFT (ms) | 仅换核 | 含选择 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in dense:
        d = dense[m]
        for t in TASKS:
            rows = sparse.get((m, t), [])
            if not rows:
                continue
            n = len(rows)
            s = sum(r["ttft_ms"] for r in rows) / n
            dens = sum(r["dens"] for r in rows) / n
            plus = s + sum(r["ttft_plus_sel_ms"] - r["ttft_ms"] for r in rows) / n
            lines.append(f"| {m} | {LBL[t]} | {n} | {dens:.4f} | {d['ttft_ms']:.0f} | "
                         f"{s:.0f} | {d['ttft_ms']/s:.2f}× | {d['ttft_ms']/plus:.2f}× |")
    lines.append("")
    lines.append("## 分解（每模型，取该模型第一个样本）")
    lines.append("")
    lines.append("| 模型 | 层数 | dense attention (ms) | 占比 | 稀疏 attention (ms) | 占比 | attention 加速 |")
    lines.append("|---|---|---|---|---|---|---|")
    for m, d in dense.items():
        r0 = next((r for r in recs if r["arm"] == "sfa" and r["model"] == m and "attn_ms_total" in r), None)
        if not r0:
            continue
        lines.append(f"| {m} | {d['n_layers']} | {d['attn_ms_total']:.0f} | "
                     f"{d['attn_ms_total']/d['ttft_ms']*100:.1f}% | {r0['attn_ms_total']:.0f} | "
                     f"{r0['attn_ms_total']/r0['ttft_ms']*100:.1f}% | "
                     f"{d['attn_ms_total']/r0['attn_ms_total']:.2f}× |")
    lines.append("")
    lines.append("注：dense TTFT 按 (模型, 16K) 只测一次，同模型各任务共用该分母；"
                 "稀疏 TTFT 逐样本测量后按任务取中位。含选择列 = 稀疏 TTFT + 30.76 ms/层 × 层数。")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt + "\n")
        print(f"written {a.out}")


if __name__ == "__main__":
    main()
