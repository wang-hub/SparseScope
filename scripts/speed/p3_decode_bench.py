#!/usr/bin/env python3
"""P3 decode 实测：单步解码时延（batch 1/4/8），昇腾 FA 算子 + 静态 KV cache

目的
    论文里 decode 侧结论（权重访存占 ~94%、attention ~6%、batch-1 上限 1.06×）
    目前是解析模型值。本脚本用真实 Qwen2.5-7B 在 310P 上实测单步解码时延，
    供 msprof 逐算子分解做交叉验证。

做法
    1. 把每层 attention 换成昇腾 FA 算子（--attn pfa，默认）：prefill 走
       npu_prompt_flash_attention（因果掩码），decode 走 npu_incre_flash_attention（BNSD）。
       不打补丁时模型走 SDPA 数学回退，16K prefill 会撑到 88 GB 并触发 aicore 超时。
    2. KV cache 用预分配静态缓冲（StaticKVCache）：DynamicCache 每步 torch.cat 在 310P 上
       会因重新分配而退化到 ~2.2 s/步（实测），静态切片写只要 ~9 ms/步。
    3. batch=1 预填充（预热一次吸收首次算子编译，再正式计时一次，均不计入 decode）
    4. 把 KV cache 按 batch 广播复制（expand + 切片写，避免 repeat_interleave 的 gather 慢路径）
    5. 每个 batch 连续解码 STEPS 步，前 WARMUP 步不计时
    6. 输出 JSON：prefill_s、每步时延的均值/中位/最小、npu 峰值内存

用法（容器内）
    python3 p3_decode_bench.py --L 16384 --batch 1,4,8 --steps 16 --out /root/p3/decode_bench.json
    # msprof 包裹（逐算子分解，输出用 p3_msprof_parse.py 解析）
    msprof --output=/root/prof --application="python3 p3_decode_bench.py --batch 1 --steps 4"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers.cache_utils import Cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2_tau_calib import build_text, encode_window, load_model_manual, log  # noqa: E402

# 说明：torch_npu 的 Event.elapsed_time 在本板实测单位/数值不稳定
# （B=4 反而大于 B=8，且 16K 下换算出的带宽超过 204.8 GB/s 峰值），
# 故不再用事件累加 attention 段；改为记录 CPU 时间占比判断是否 host-bound，
# 逐算子耗时交给 msprof（p3_msprof_parse.py）。


class StaticKVCache(Cache):
    """预分配 KV cache，原地写切片。

    必须继承 Cache：Qwen2Model.forward 对非 Cache 的 past_key_values 会走
    DynamicCache.from_legacy_cache 转换，直接吃掉静态缓存。
    """

    def __init__(self, n_layers, bsz, hkv, hd, max_len, dtype, device):
        super().__init__()
        self.k = [torch.zeros(bsz, hkv, max_len, hd, dtype=dtype, device=device)
                  for _ in range(n_layers)]
        self.v = [torch.zeros(bsz, hkv, max_len, hd, dtype=dtype, device=device)
                  for _ in range(n_layers)]
        self.seen = 0
        self.n = n_layers
        self._seen_tokens = 0

    def update(self, k, v, layer_idx, cache_kwargs=None):
        s = k.shape[-2]
        # 同一轮 forward 内所有层必须用同一个 end，整轮跑完再推进 seen
        if layer_idx == 0:
            self._cur_end = self.seen + s
        end = self._cur_end
        self.k[layer_idx][:, :, self.seen:end] = k
        self.v[layer_idx][:, :, self.seen:end] = v
        if layer_idx == self.n - 1:
            self.seen = end
            self._seen_tokens = end
        return self.k[layer_idx][:, :, :end], self.v[layer_idx][:, :, :end]

    def get_seq_length(self, layer_idx=0):
        return self.seen

    def get_max_cache_shape(self):
        return self.k[0].shape[2]

    def get_max_length(self):
        return self.k[0].shape[2]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.k[i], self.v[i]

    def __iter__(self):
        return iter((self.k[i], self.v[i]) for i in range(self.n))


def patch_attn(model):
    """把每层 attention 换成昇腾 FA 算子。

    prefill：npu_prompt_flash_attention，sparse_mode=1 + (L,L) 上三角 bool 掩码
    （True=屏蔽），必须显式传 num_key_value_heads（P2.2 实测）。
    decode ：npu_incre_flash_attention（BNSD），无需掩码、不按 kv_len 逐形状重编译。
        PFA 对 q_len=1 也能算，但每步 kv_len 变一次就要重编译（实测 3 步约 14 min），
        会把编译时间混进单步时延。
    """
    import torch
    import torch_npu  # noqa: F401
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    masks = {}

    def mask_for(q_len):
        m = masks.get(q_len)
        if m is None:
            m = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool,
                                      device=model.device), diagonal=1)
            masks[q_len] = m
        return m

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False,
                cache_position=None, position_embeddings=None, **kw):
        bsz, q_len, _ = hidden_states.shape
        hd = self.head_dim
        nh = self.config.num_attention_heads
        hkv = self.config.num_key_value_heads

        q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx)      # (B, hkv, S, D)

        if q_len > 1:
            q4 = q.transpose(1, 2).contiguous()
            k4 = k.transpose(1, 2).contiguous()
            v4 = v.transpose(1, 2).contiguous()
            o = torch_npu.npu_prompt_flash_attention(
                q4, k4, v4, atten_mask=mask_for(q_len),
                num_heads=nh, num_key_value_heads=hkv, input_layout="BSND",
                scale_value=self.scaling, pre_tokens=k4.shape[1], sparse_mode=1)
            o = o.reshape(bsz, q_len, -1)
        else:
            o = torch_npu.npu_incre_flash_attention(
                q.contiguous(), k, v, num_heads=nh, num_key_value_heads=hkv,
                input_layout="BNSD", scale_value=self.scaling)
            o = o.transpose(1, 2).reshape(bsz, 1, -1)
        o = self.o_proj(o)
        return o, None

    # Qwen2Model 会为 sdpa 构造 (B,1,q_len,kv_len) 浮点因果掩码，16K 下约 1 GB；
    # 本补丁自带掩码，这里直接旁路掉
    if hasattr(model.model, "_update_causal_mask"):
        model.model._update_causal_mask = lambda *a, **k: None
    for layer in model.model.layers:
        layer.self_attn.forward = forward.__get__(layer.self_attn)


def new_cache(model, B, max_len, dev):
    cfg = model.config
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    return StaticKVCache(len(model.model.layers), B, cfg.num_key_value_heads, hd,
                         max_len, torch.float16, dev)


def clone_for_batch(base, B, L, dev):
    """把 batch=1 的 KV 广播复制成 batch=B；expand+切片写，避免 gather 慢路径。"""
    cache = StaticKVCache(base.n, B, base.k[0].shape[1], base.k[0].shape[3],
                          base.k[0].shape[2], torch.float16, dev)
    for i in range(base.n):
        cache.k[i][:, :, :L] = base.k[i][:, :, :L].expand(B, -1, -1, -1)
        cache.v[i][:, :, :L] = base.v[i][:, :, :L].expand(B, -1, -1, -1)
    cache.seen = L
    cache._seen_tokens = L
    return cache


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--batch", default="1,4,8")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--attn", choices=["pfa", "sdpa"], default="pfa",
                    help="pfa=替换为 PFA 算子（默认）；sdpa=保留回退路径（仅用于对照）")
    ap.add_argument("--out", default="/root/p3/decode_bench.json")
    args = ap.parse_args(argv)

    import torch_npu  # noqa: F401
    from transformers import AutoTokenizer

    dev = torch.device(args.device)
    torch.npu.set_device(dev)
    batches = [int(x) for x in args.batch.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(args.model)
    text, _ = build_text("docs", 1234)
    ids = encode_window(tok, text, 0, args.L)

    model = load_model_manual(args.model, dev).to(dev).eval()
    if args.attn == "pfa":
        patch_attn(model)
    log(f"model loaded npu_alloc={torch.npu.memory_allocated(dev) / 2**30:.1f}GiB "
        f"attn={args.attn}")

    out = {"L": args.L, "steps": args.steps, "warmup": args.warmup,
           "attn_impl": args.attn, "cache": "static" if args.attn == "pfa" else "dynamic",
           "results": []}
    max_len = args.L + args.warmup + args.steps + 8

    with torch.no_grad():
        if args.attn == "pfa":
            cache = new_cache(model, 1, max_len, dev)
            # 16K 的 PFA 形状首次编译约 400 s（磁盘缓存命中约 72 s），预热一次挡在计时之外
            t0 = time.perf_counter()
            model.model(input_ids=ids.to(dev), past_key_values=cache, use_cache=True,
                        return_dict=True)
            torch.npu.synchronize()
            log(f"prefill warmup {time.perf_counter() - t0:.2f}s")
            cache.seen = cache._seen_tokens = 0
            t0 = time.perf_counter()
            model.model(input_ids=ids.to(dev), past_key_values=cache, use_cache=True,
                        return_dict=True)
            torch.npu.synchronize()
        else:
            from transformers.cache_utils import DynamicCache
            cache = DynamicCache()
            t0 = time.perf_counter()
            o = model.model(input_ids=ids.to(dev), use_cache=True, return_dict=True)
            torch.npu.synchronize()
            log(f"prefill warmup {time.perf_counter() - t0:.2f}s")
            t0 = time.perf_counter()
            o = model.model(input_ids=ids.to(dev), use_cache=True, return_dict=True)
            torch.npu.synchronize()
            cache = o.past_key_values
        prefill_s = time.perf_counter() - t0
        log(f"prefill L={args.L} took {prefill_s:.2f}s "
            f"peak={torch.npu.max_memory_allocated(dev) / 2**30:.1f}GiB")
        last = ids[:, -1:].to(dev)

        for B in batches:
            cur = last.expand(B, -1).contiguous()
            pos = torch.tensor([args.L], device=dev)
            ts, cpu_ts = [], []
            if args.attn == "pfa":
                run = clone_for_batch(cache, B, args.L, dev)
            else:
                from transformers.cache_utils import DynamicCache
                run = DynamicCache()
                for i, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
                    run.update(k.expand(B, -1, -1, -1).contiguous(),
                               v.expand(B, -1, -1, -1).contiguous(), i)
            for s in range(args.warmup + args.steps):
                if s == args.warmup:
                    torch.npu.synchronize()
                t = time.perf_counter()
                c0 = time.process_time()
                o = model.model(input_ids=cur, past_key_values=run,
                                cache_position=pos, use_cache=True, return_dict=True)
                torch.npu.synchronize()
                dt = time.perf_counter() - t
                cpu_dt = time.process_time() - c0
                run = o.past_key_values
                pos = pos + 1
                if s >= args.warmup:
                    ts.append(dt)
                    cpu_ts.append(cpu_dt)
            arr = np.array(ts) * 1000.0
            cpu_arr = np.array(cpu_ts) * 1000.0
            rec = {
                "batch": B,
                "ms_mean": round(float(arr.mean()), 3),
                "ms_median": round(float(np.median(arr)), 3),
                "ms_min": round(float(arr.min()), 3),
                "ms_max": round(float(arr.max()), 3),
                "cpu_ms_mean": round(float(cpu_arr.mean()), 3),
                "cpu_share": round(float(cpu_arr.mean()) / float(arr.mean()), 4),
                "per_step_ms": [round(float(x), 3) for x in arr],
            }
            log(f"batch={B} mean={rec['ms_mean']:.2f}ms median={rec['ms_median']:.2f}ms "
                f"cpu={rec['cpu_ms_mean']:.2f}ms ({rec['cpu_share']:.1%})")
            out["results"].append(rec)
            del run, o
            torch.npu.empty_cache()

    out["prefill_s"] = round(prefill_s, 2)
    out["npu_peak_gib"] = round(torch.npu.max_memory_allocated(dev) / 2**30, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    log(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
