#!/usr/bin/env python3
"""阶段 1：同一次 dense 前向抓 Q/K，离线套所有块选择器，产出选择质量矩阵。

    python3 p4_sel_matrix.py --model <path> --L 16384 --dens 020 \
        --selectors quest infllm moba xattn static random oracle \
        --out /root/p3/sel_matrix.jsonl

为什么这样做
    同类方法对比只需要「同一份 Q/K 上的选块结果」，不需要每个方法各跑一遍稀疏前向。
    一次 dense 前向 + 逐层选择，36 个 16K 任务约 30 min；逐方法端到端要 9 倍。

指标
    needle_hit  : 最后一个真实 query 行的 keep 是否覆盖 needle 块（与 p4_harness 同口径）
    mass_recall : 该行真实注意力质量落在 keep 块内的比例
    cand_hit    : 两段式的候选集是否覆盖 needle 块（其余方法无候选集，记 null）
    dens_global : 选中块 / 合法块（全局口径）
    sel_ms      : 选择阶段每层耗时（含回传，NPU 同步后计时）

注意
    两段式（本文方案）的 keep 由 p4_harness --selector twostage 的端到端臂产出，
    不在此矩阵内重复计算；本矩阵只覆盖「同类方法」的选块质量与选择开销。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, "/root/p3_src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p3_model_run as P  # noqa: E402
import p3_niah_tf as T  # noqa: E402
import p4_harness as H  # noqa: E402
import p4_selectors as SEL  # noqa: E402
import torch_npu  # noqa: E402

torch.npu.set_device(0)
ANS_PREFIX = T.ANS_PREFIX


class Cfg:
    def __init__(self, L, densI, densI_layer, k_min):
        self.L, self.densI, self.densI_layer = L, densI, densI_layer
        self.k_min = k_min


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--dens", default="020")
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--kinds", default="number,word,uuid")
    ap.add_argument("--depths", default="0.1,0.25,0.5,0.65,0.8,0.9")
    ap.add_argument("--seeds", default="20261111,20261112")
    ap.add_argument("--selectors", default="quest infllm moba xattn static random oracle")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    P.MODEL = a.model

    model, cfg = P.load_model(a.model)
    tok = P.AutoTokenizer.from_pretrained(a.model)
    densI = int(a.dens) * 100
    P.install(model, "dense", None, a.L, a.k_min, False, qpool="kseg8")
    st = Cfg(a.L, densI, None, a.k_min)
    nh, hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    g = nh // hkv
    sels = [x for x in a.selectors.replace(",", " ").split() if x]
    bad = [s for s in sels if s not in SEL.SELECTORS]
    if bad:
        raise SystemExit(f"unknown selector {bad}; choose from {sorted(SEL.SELECTORS)}")
    recs = {s: H.KeepRec() for s in sels}
    times = {s: [] for s in sels}

    def hook(li, q4, k4):
        for s in sels:
            rec = recs[s]
            rec.on_qkv(li, q4, k4)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            keep = SEL.SELECTORS[s](q4, k4, None, li, model, st)
            torch.npu.synchronize()
            times[s].append((time.perf_counter() - t0) * 1000.0)
            for h in range(nh):
                rec.on_keep(keep[h])

    P.AttnState.keep_hook = hook
    valid = P.causal_valid(a.L)
    rows = []
    for seed in [int(x) for x in a.seeds.split(",")]:
        for kind in a.kinds.split(","):
            for d in [float(x) for x in a.depths.split(",")]:
                ids, needle = H.sample_niah(tok, a.L, kind, d, seed=seed)
                blk = H.needle_blocks(tok, ids, P.NEEDLE_TPL[kind].format(v=needle))
                pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
                _, last = H.lf_last(ids, pre_ids, needle, tok)
                for s in sels:
                    recs[s].start(nh, g, blk, last)
                T.eval_one(model, tok, ids, needle, pre_ids)
                sid = f"{kind}_d{d}_s{seed}"
                for s in sels:
                    rec = recs[s]
                    dens = float(np.mean([rec.keeps[h][valid].sum() / valid.sum()
                                          for h in range(len(rec.keeps))])) if rec.keeps else None
                    rows.append({
                        "task": "niah", "selector": s, "id": sid, "kind": kind,
                        "depth": d, "seed": seed, "L": a.L, "dens": a.dens,
                        "needle_hit": round(float(np.mean(rec.hits)), 4) if rec.hits else None,
                        "cand_hit": round(float(np.mean(rec.cand_hits)), 4) if rec.cand_hits else None,
                        "mass_recall": round(float(np.mean(rec.masses)), 4) if rec.masses else None,
                        "dens_global": round(dens, 4) if dens is not None else None,
                        "sel_ms": round(float(np.mean(times[s])), 3) if times[s] else None,
                    })
                    rec.stop()
                    times[s] = []
                print(f"  [{kind} d{d} s{seed}] " + " ".join(
                    f"{s}:hit={rows[-len(sels) + i]['needle_hit']},"
                    f"mass={rows[-len(sels) + i]['mass_recall']},"
                    f"sel={rows[-len(sels) + i]['sel_ms']}ms"
                    for i, s in enumerate(sels)), flush=True)

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"written {a.out} rows={len(rows)}", flush=True)

    print("\n== 汇总（36 任务均值）")
    for s in sels:
        rr = [r for r in rows if r["selector"] == s]
        m = {k: round(float(np.mean([x[k] for x in rr if x[k] is not None])), 4)
             for k in ("needle_hit", "mass_recall", "dens_global", "sel_ms")
             if any(x[k] is not None for x in rr)}
        print(f"{s:9s} {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
