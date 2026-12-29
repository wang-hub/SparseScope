#!/usr/bin/env python3
"""in-model 稠密 TTFT 探针：只跑 dense 臂，打印 TTFT 与逐层 attention 耗时。

用于核对 W5 与归档（EXP-20261122-02）的 dense 基线是否同一口径。

用法：python3 p5_probe_model.py --model /models/Qwen2.5-14B-Instruct --L 16384
"""
import argparse
import sys

import numpy as np
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import p3_ttft_sfa as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--bench", type=int, default=0, help="额外跑一轮带逐层计时的前向（显存紧张时会极慢）")
    a = ap.parse_args()

    P.MODEL = a.model
    model, cfg = P.load_model(a.model)
    nl = len(model.model.layers)
    free, total = torch.npu.mem_get_info()
    print(f"[probe] after load: free={free/2**30:.1f}GiB total={total/2**30:.1f}GiB", flush=True)
    ids = np.random.RandomState(0).randint(1, 100000, size=a.L).astype(np.int64)
    P.install(model, "dense", None, a.L, 4, False, reuse_qkv_buf=True)
    free, total = torch.npu.mem_get_info()
    print(f"[probe] after install: free={free/2**30:.1f}GiB", flush=True)
    ts, _ = T.run_ttft(model, ids, 1, a.iters)
    attn = []
    if a.bench:
        P.AttnState.attn_bench = True
        T.run_ttft(model, ids, 0, 1)
        attn = [float(v) for v in P.AttnState.t_attn]
    share = f"share={sum(attn)/np.median(ts):.3f}" if attn else "share=NA"
    print(f"[probe] {a.model} L={a.L} layers={nl} ttft={ts} attn_total={sum(attn):.0f}ms "
          f"attn/layer={np.mean(attn) if attn else float('nan'):.1f}ms {share}", flush=True)


if __name__ == "__main__":
    main()
