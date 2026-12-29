#!/usr/bin/env python3
"""按打分变体重标定 per-head tau 表（默认 kmean8）。

为什么需要重标
    tau_dXXX.npy 是「行内归一化分数 r 的 1-density 分位」，它绑定具体打分变体。
    换成 kmeanN 后 r 的分布整体变了，沿用 pool 的 tau 会让实际密度严重偏离目标。

口径
    与 p2_tau_calib 完全一致：r = s/rowmax（rowmax>0）或 (s-rowmin)/(rowmax-rowmin)，
    tau[l,h] = quantile_{1-density}(r over 该 head 全部 valid 元素)，
    退化 head（rowmax<=0 且 rowmin==rowmax）置 tau=0 并记录 fallback。
    语料用 Ascend 官方 markdown 的前 L 个 token（与既有 tau 同一窗口）。

用法（容器内，已 source set_env.sh）
    VARIANT=kmean8 L=16384 OUT_DIR=/root/tau_k8 python3 p3_tau_kmean.py
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import torch_npu  # noqa: F401

VARIANT = os.environ.get("VARIANT", "kmean8")
P.MODEL = os.environ.get("MODEL", P.MODEL)
L = int(os.environ.get("L", 16384))
OUT_DIR = os.environ.get("OUT_DIR", "/root/tau_k8")
DENS = [float(x) for x in os.environ.get("DENS", "0.10,0.20,0.30").split(",")]
B = P.BLK
BQ = P.BQ

torch.npu.set_device(0)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def main():
    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    nl, nh = len(model.model.layers), cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    g = nh // hkv
    nqb, nb = math.ceil(L / BQ), math.ceil(L / B)

    pool = P.real_pool(tok, 2 * L)
    ids = pool[:L]
    x = torch.tensor([ids], dtype=torch.long, device=P.DEV)
    scores = np.zeros((nl, nh, nqb, nb), np.float32)
    mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=P.DEV), diagonal=1)

    def attn_rec(self, hidden_states, attention_mask=None, position_ids=None,
                 past_key_value=None, output_attentions=False, use_cache=False,
                 cache_position=None, position_embeddings=None, **kw):
        bsz, q_len, _ = hidden_states.size()
        hd = self.head_dim
        q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = P._apply_rope(q, k, cos, sin)
        q4 = q.transpose(1, 2).contiguous()
        k4 = k.transpose(1, 2).contiguous()
        v4 = v.transpose(1, 2).contiguous()
        li = self._p3_idx
        for h in range(nh):
            kvh = h // g
            scores[li, h] = P.block_scores(q4[0, :, h, :], k4[0, :, kvh, :],
                                           q_len, (VARIANT,))[VARIANT]
        if li % 7 == 6:
            log(f"  layer {li} done")
        o = P.pfa(q4, k4, v4, mask, 1.0 / math.sqrt(hd), nh, hkv, q_len)
        return self.o_proj(o.reshape(bsz, q_len, -1)), None

    for i, layer in enumerate(model.model.layers):
        layer.self_attn._p3_idx = i
        layer.self_attn.forward = attn_rec.__get__(layer.self_attn)

    with torch.no_grad():
        model(input_ids=x, use_cache=False, logits_to_keep=1)
    log("scores collected")

    valid = P.causal_valid(L)
    os.makedirs(OUT_DIR, exist_ok=True)
    tau = {d: np.zeros((nl, nh), np.float16) for d in DENS}
    fallback = np.zeros((nl, nh), bool)
    dens_meas = {d: np.zeros((nl, nh), np.float32) for d in DENS}
    for l in range(nl):
        for h in range(nh):
            r = P.norm_r(scores[l, h], valid)
            v = r[valid]
            v = v[np.isfinite(v)]
            if v.size == 0:
                fallback[l, h] = True
                for d in DENS:
                    tau[d][l, h] = 0.0
                    dens_meas[d][l, h] = 1.0
                continue
            for d in DENS:
                tv = float(np.quantile(v, 1.0 - d))
                tau[d][l, h] = tv
                kp = P.keep_from_score(scores[l, h], tv, 4, L)
                dens_meas[d][l, h] = kp[valid].sum() / valid.sum()
        if l % 7 == 6:
            log(f"  tau layer {l} done")

    meta = {"variant": VARIANT, "L": L, "dens": DENS,
            "tau_def": "tau[l,h]=quantile_{1-density}(r), r=s/rowmax (max>0) or (s-rowmin)/range",
            "corpus": "Ascend docs first L tokens", "fallback_heads": int(fallback.sum())}
    for d in DENS:
        key = f"{int(round(d * 100)):03d}"
        np.save(os.path.join(OUT_DIR, f"tau_d{key}.npy"), tau[d])
        log(f"  d={d:.2f} tau range [{tau[d].min():.4f}, {tau[d].max():.4f}] "
            f"mean dens {dens_meas[d].mean():.4f}")
    json.dump({**meta,
               "mean_density": {f"{d:.2f}": round(float(dens_meas[d].mean()), 4) for d in DENS},
               "per_head_density": {f"{d:.2f}": dens_meas[d].tolist() for d in DENS}},
              open(os.path.join(OUT_DIR, "tau_meta.json"), "w", encoding="utf-8"), indent=1)
    log(f"written {OUT_DIR}")


if __name__ == "__main__":
    main()
