#!/usr/bin/env python3
"""W5 阶段 A（BlockRerankSelect 安装态）：按任务真实 prompt 生成块表与 ids。

与 p3_ttft_sfa.py --stage keep 的差别
  - ids 不再是 build_ids 随机 token，而是各任务数据集前 n 条样本的真实文本（按该模型
    tokenizer 编码、截断/循环填充到 L）；
  - 一个进程内跑完「全部模型 × 全部任务 × n 条样本」，模型只加载一次，避免逐样本重载；
  - 输出目录 <out-root>/<model_tag>/<task>_<k>/ 下是 ids.bin + keep_layerXX.bin。

速度只取决于形状与块密度，换真实文本的意义是让「任务内平均密度」是真实值，而不是
合成分布上的假设值。

用法（容器内，BRS 安装态，已 source set_env.sh）
  python3 p5_keep.py --models /models/Qwen2.5-14B-Instruct,/models/Qwen2.5-7B-Instruct \
      --L 16384 --dens 020 --n 3 --out-root /root/p5_speed
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402

DEV = P.DEV
BLK = 128
TASKS = ("ruler", "longbench2", "ppl")


def mark(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def tag_of(model_path):
    return os.path.basename(model_path.rstrip("/"))


def read_texts(task, data, n):
    """该任务前 n 条样本的输入文本（context + question [+ options]）。"""
    if task == "ppl":
        fs = sorted(glob.glob(os.path.join(data, "ppl", "*.txt")))[:n]
        return [open(f, encoding="utf-8").read() for f in fs]
    out = []
    with open(os.path.join(data, f"{task}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if task == "ruler":
                t = r["context"] + "\n" + r["question"]
            else:
                opts = r.get("options") or []
                t = r["context"] + "\n" + r["question"] + "\n" + "\n".join(str(o) for o in opts)
            out.append(t)
            if len(out) >= n:
                break
    return out


def to_ids(tok, text, L):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise RuntimeError("空文本")
    if len(ids) >= L:
        return np.array(ids[:L], np.int64)
    rep = (L + len(ids) - 1) // len(ids)
    return np.array((ids * rep)[:L], np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="逗号分隔的模型目录")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--dens", default="020", help="两段式目标密度（×100 作为 densI）")
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--qpool", default="kseg8")
    ap.add_argument("--n", type=int, default=3, help="每个任务取几条样本")
    ap.add_argument("--data", default="/root/p4_data")
    ap.add_argument("--out-root", default="/root/p5_speed")
    a = ap.parse_args()

    from p3_brs import BlockRerankSelect
    from transformers import AutoTokenizer

    dI = int(a.dens) * 100
    nb = (a.L + BLK - 1) // BLK
    all_res = []

    for mp in [x.strip() for x in a.models.split(",") if x.strip()]:
        tag = tag_of(mp)
        mark(f"=== model {tag}")
        P.MODEL = mp
        model, cfg = P.load_model(mp)
        tok = AutoTokenizer.from_pretrained(mp)
        nl = len(model.model.layers)
        nh, hkv = cfg.num_attention_heads, cfg.num_key_value_heads
        g = nh // hkv

        P.install(model, "dense", None, a.L, a.k_min, False)
        valid = P.causal_valid(a.L)
        brs = BlockRerankSelect()
        cur = {"dir": None, "rows": []}

        def hook(li, q4, k4):
            t0 = time.perf_counter()
            qT = q4[0].transpose(0, 1).contiguous()
            kT = k4[0].transpose(0, 1).contiguous()
            s_all = np.empty((nh, nb, nb), np.float32)
            for h in range(nh):
                s_all[h] = P.block_scores(qT[h], kT[h // g], a.L, (a.qpool,))[a.qpool]
            cand = P.cand_from_scores(s_all, dI, a.k_min, a.mult, g)
            cfg_t = torch.tensor([a.k_min, dI], dtype=torch.int32, device=DEV)
            keep, _ = brs(qT, kT, torch.from_numpy(cand).npu(), cfg_t)
            torch.npu.synchronize()
            keep_np = keep.cpu().numpy().astype(np.float16)
            keep_np.tofile(os.path.join(cur["dir"], f"keep_layer{li:02d}.bin"))
            den = float((keep_np > 0.5)[:, valid].sum()) / float(valid.sum() * nh)
            cur["rows"].append({"layer": li, "dens": round(den, 4),
                                "ms": round((time.perf_counter() - t0) * 1000.0, 1)})
            del qT, kT, cand, keep, keep_np

        P.AttnState.keep_hook = hook
        for task in TASKS:
            texts = read_texts(task, a.data, a.n)
            for k, text in enumerate(texts):
                ids = to_ids(tok, text, a.L)
                d = os.path.join(a.out_root, tag, f"{task}_{k}")
                os.makedirs(d, exist_ok=True)
                ids.tofile(os.path.join(d, "ids.bin"))
                cur["dir"] = d
                cur["rows"] = []
                x = torch.tensor([ids], dtype=torch.long, device=DEV)
                with torch.no_grad():
                    model(input_ids=x, use_cache=False, logits_to_keep=1)
                dm = float(np.mean([r["dens"] for r in cur["rows"]]))
                km = float(np.mean([r["ms"] for r in cur["rows"]]))
                mark(f"{tag} {task}_{k} layers={len(cur['rows'])} dens={dm:.4f} keep={km:.0f}ms/层")
                all_res.append({"model": tag, "task": task, "k": k, "L": a.L,
                                "n_layers": len(cur["rows"]), "dens": round(dm, 4),
                                "keep_ms_per_layer": round(km, 1), "dir": d})
                torch.npu.empty_cache()
        P.AttnState.keep_hook = None
        del model
        torch.npu.empty_cache()

    out = os.path.join(a.out_root, "keep_summary.json")
    json.dump(all_res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(all_res, indent=1), flush=True)
    mark(f"written {out}")


if __name__ == "__main__":
    main()
