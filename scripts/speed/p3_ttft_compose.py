#!/usr/bin/env python3
"""③ TTFT 合成：把「模型级 dense 基线」与「kernel 级实测稀疏耗时」拼成端到端加速比

输入
    dense16k_ttft.json   —— 干净 TTFT（无逐层同步）
    dense16k_bench.json  —— 逐层隔离计时的稠密 attention
输出
    TTFT_sparse = (TTFT_dense - Σt_dense_attn) + Σ(t_select + t_sparse)

kernel 常数来自 EXP-20261110-05（v2，16K，7 层均值）：
    t_select = 11.0 ms/层；t_sparse = 96.32 / 173.93 / 250.43 ms/层（d=0.10/0.20/0.30）
"""
import argparse
import json

SEL_MS = 11.0
SPARSE_MS = {"010": 96.32, "020": 173.93, "030": 250.43}
DENS_TAG = {"010": "0.10", "020": "0.20", "030": "0.30"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttft", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ttft = json.load(open(a.ttft, encoding="utf-8"))
    bench = json.load(open(a.bench, encoding="utf-8"))
    t_ttft = float(ttft["ttft_ms_med"])
    per_layer = float(sum(bench["attn_ms_per_layer"]) / len(bench["attn_ms_per_layer"]))
    attn_total = per_layer * a.layers
    rest = t_ttft - attn_total

    rows = []
    for tag, t_s in SPARSE_MS.items():
        sp_total = (SEL_MS + t_s) * a.layers
        ttft_sp = rest + sp_total
        rows.append({
            "dens": DENS_TAG[tag],
            "select_ms": round(SEL_MS * a.layers, 1),
            "sparse_ms": round(t_s * a.layers, 1),
            "attn_sparse_total": round(sp_total, 1),
            "ttft_ms": round(ttft_sp, 1),
            "speedup": round(t_ttft / ttft_sp, 2),
        })

    res = {
        "L": ttft["L"],
        "ttft_dense_ms": round(t_ttft, 1),
        "attn_dense_per_layer_ms": round(per_layer, 2),
        "attn_dense_total_ms": round(attn_total, 1),
        "attn_share": round(attn_total / t_ttft, 4),
        "rest_ms": round(rest, 1),
        "rows": rows,
    }
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
