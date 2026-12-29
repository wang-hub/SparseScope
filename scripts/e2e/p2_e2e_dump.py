#!/usr/bin/env python3
"""P2.4 端到端评估：用真实 Qwen2.5-7B-Instruct 导出 16K 的 Q/K/V（RoPE 后）

一次 forward，把指定层的 q/k/v 落成 kernel 可直接消费的裸 bin：
    layerXX/q.bin  fp16 (Hq,  L, D)
    layerXX/k.bin  fp16 (Hkv, L, D)
    layerXX/v.bin  fp16 (Hkv, L, D)
    layerXX/meta.json

与 EXP-10 的 tau 标定共用同一份语料与 attention 补丁，保证 Q/K 分布一致。

用法（容器内）:
    python3 p2_e2e_dump.py --layers 0,4,9,13,18,22,27 --L 16384 \
        --corpus docs --offset 0 --out /root/p2_e2e/L16384
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2_tau_calib import build_text, encode_window, load_model_manual, log  # noqa: E402


def patch_attention_dump(model, L, layers_sel, store):
    """投影 -> RoPE -> 存 q/k/v -> PFA 稠密算输出（保持模型数值不变）。"""
    import torch
    import torch_npu

    cfg = model.config
    if cfg.model_type == "llama":
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    else:
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    dev = next(model.parameters()).device
    causal = torch.from_numpy(np.triu(np.ones((L, L), dtype=bool), 1)).to(dev)

    def make(layer_idx):
        def forward(self, hidden_states, position_embeddings, attention_mask,
                    past_key_value=None, cache_position=None, **kwargs):
            bsz, q_len, _ = hidden_states.shape
            Hq = getattr(self, "num_heads", cfg.num_attention_heads)
            Hkv = getattr(self, "num_key_value_heads", cfg.num_key_value_heads)
            hd = getattr(self, "head_dim", cfg.hidden_size // Hq)
            q = self.q_proj(hidden_states).view(bsz, q_len, Hq, hd).transpose(1, 2)
            k = self.k_proj(hidden_states).view(bsz, q_len, Hkv, hd).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, q_len, Hkv, hd).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            if layer_idx in layers_sel:
                # (1,H,L,D) -> (H,L,D) 连续 fp16，与 kernel 的 (H,L,D) 布局一致
                store[layer_idx] = (
                    q[0].detach().to("cpu", torch.float16).numpy().copy(),
                    k[0].detach().to("cpu", torch.float16).numpy().copy(),
                    v[0].detach().to("cpu", torch.float16).numpy().copy(),
                )

            q4 = q.transpose(1, 2).contiguous()
            k4 = k.transpose(1, 2).contiguous()
            v4 = v.transpose(1, 2).contiguous()
            o = torch_npu.npu_prompt_flash_attention(
                q4, k4, v4, atten_mask=causal,
                num_heads=Hq, num_key_value_heads=Hkv,
                input_layout="BSND",
                scale_value=getattr(self, "scaling", hd ** -0.5),
                pre_tokens=q_len, sparse_mode=1)
            o = o.reshape(bsz, q_len, -1)
            return self.o_proj(o), None
        return forward

    for i, layer in enumerate(model.model.layers):
        layer.self_attn.forward = types.MethodType(make(i), layer.self_attn)
    return len(model.model.layers)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--layers", default="0,4,9,13,18,22,27")
    ap.add_argument("--corpus", choices=["docs", "code"], default="docs")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="/root/p2_e2e/L16384")
    args = ap.parse_args(argv)

    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoTokenizer

    dev = torch.device(args.device)
    torch.npu.set_device(dev)
    layers_sel = [int(x) for x in args.layers.split(",") if x.strip()]
    log(f"dump L={args.L} layers={layers_sel} corpus={args.corpus} offset={args.offset}")

    tok = AutoTokenizer.from_pretrained(args.model)
    text, _ = build_text(args.corpus, args.seed)
    ids = encode_window(tok, text, args.offset, args.L)

    t0 = time.perf_counter()
    model = load_model_manual(args.model, dev).to(dev).eval()
    log(f"model loaded in {time.perf_counter() - t0:.1f}s "
        f"npu_alloc={torch.npu.memory_allocated(dev) / 2**30:.1f}GiB")

    store = {}
    patch_attention_dump(model, args.L, set(layers_sel), store)
    t0 = time.perf_counter()
    with torch.no_grad():
        model.model(input_ids=ids.to(dev), use_cache=False, return_dict=True)
    torch.npu.synchronize()
    log(f"forward done in {time.perf_counter() - t0:.1f}s captured={sorted(store)}")

    os.makedirs(args.out, exist_ok=True)
    meta = {
        "model": args.model, "corpus": args.corpus, "offset": args.offset,
        "L": args.L, "layers": layers_sel, "seed": args.seed,
        "token_head": ids[0, :16].tolist(),
        "Hq": None, "Hkv": None, "D": None,
    }
    for l in layers_sel:
        q, k, v = store[l]
        d = os.path.join(args.out, f"layer{l:02d}")
        os.makedirs(d, exist_ok=True)
        q.tofile(os.path.join(d, "q.bin"))
        k.tofile(os.path.join(d, "k.bin"))
        v.tofile(os.path.join(d, "v.bin"))
        meta["Hq"], meta["Hkv"], meta["D"] = int(q.shape[0]), int(k.shape[0]), int(q.shape[2])
        log(f"  layer {l}: q{q.shape} k{k.shape} v{v.shape} -> {d}")
        del q, k, v
        store[l] = None

    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log(f"saved meta -> {args.out}/meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
