#!/usr/bin/env python3
"""P3 decode 稀疏 in-model 实测：静态块表 + prefill 末尾压缩 KV + IFA

为什么必须这样测
    decode 单步的稠密 attention 就是「把 KV 读一遍」，每步重新选块不可能更快；
    唯一路径是 prefill 选一次块、decode 静态复用。但 310P 的 IFA 是 BNSD、组内共享 KV
    （Qwen2.5-7B：nh=28、hkv=4、g=7），而块表是按 query head 选的，所以工程上只有两条：

      S4  : 每个 kv-head 固定预算 kbud 块（组内 7 个 head 的归一化分数取 max 再 top-k），
            压缩成 (B,4,kbud*128,D) 调一次 IFA。KV 读量 = kbud/nb × 稠密。
      S28 : 每个 query head 各自压缩，复制成 28 个 kv-head 再调 IFA。
            KV 读量 = nh×kbud/(hkv×nb) × 稠密 = 1.4×（d020 下）。

    两条路都只在 prefill 结束时做一次 gather（静态压缩），decode 步内没有 gather、
    没有索引、没有块表查表，所以单步时延就是纯 IFA 的时延。

口径
    dense : IFA over (B,4,L+t,D)
    S4    : IFA over (B,4,kbud*128+t,D)
    S28   : IFA over (B,28,kbud*128+t,D)
    三条臂的 KV cache 都按 warmup+steps 预分配 slack，调用时传整块 + actual_seq_lengths
    声明有效长度。不能传 [:, :, :p+1] 切片：非连续输入会让 IFA 内部先做一次 contiguous
    拷贝，16K/B=8 实测 5.03 vs 1.82 ms/层，会把稠密基线放大 2.76×（EXP-20261122-03）。
    同一进程、同一 teacher-forcing token 序列、同一 warmup/steps；压缩耗时单列
    （一次性、可摊到整个 decode 生命周期），不计入单步时延。
    质量：decode 第 0 步的 dense fp32 注意力质量落在选中块内的比例（离线 numpy，
    与 EXP-20261119-03 的 static_pre 同口径）。

用法（容器内，已 source set_env.sh）
    python3 p3_decode_sparse.py --L 16384 --batches 1,4,8 --steps 8 --warmup 2 \
        --dens 020 --kmin 4 --out /root/p3/decode_sparse_16k.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import torch_npu  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb  # noqa: E402

DEV = P.DEV
BLK = P.BLK


class DS:
    """decode 稀疏实测的全局状态（forward 里逐层读写）。"""

    mode = "dense"          # dense | s4 | s28
    t = -1                  # 当前 decode 步号（prefill 为 -1）
    L = 0
    nb = 0
    kbud = 0
    nsel = 0
    nh = 0
    nkv = 0
    g = 0
    nl = 0
    hd = 0
    mask = None
    hmap = None             # (nh,) -> kv-head 索引
    kv = []                 # 每层 prefill (k,v) (1,nkv,L,D) fp16
    qtail = []              # 每层 (nh,8,D) fp32（prefill 末 8 行）
    sel4 = []               # 每层 list[nkv] LongTensor(kbud,)
    sel28 = []              # 每层 list[nh] LongTensor(kbud,)
    comp4 = []              # 每层 (1,nkv,nsel,D) 压缩后的 K/V 基座
    comp28 = []             # 每层 (1,nh,nsel,D)
    full_k = []
    full_v = []
    c4_k = []
    c4_v = []
    c28_k = []
    c28_v = []
    cap_q = []              # 每层 (nh,D) fp32 cpu（dense 臂 t=0 的 q）


def mark(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pick_top(s, kbud):
    """top-kbud 且强制包含首块(0, sink)与末块(nb-1, 近邻)，返回升序索引（numpy）。"""
    nb = s.size
    order = np.argsort(-s)
    sel = [int(b) for b in order if b not in (0, nb - 1)][:kbud - 2]
    sel += [0, nb - 1]
    return np.array(sorted(sel), dtype=np.int64)


def gen_keep_tables():
    """kseg8 打分（prefill 末 8 行）→ per-head top-kbud 与组内 max → top-kbud。

    全部在 CPU numpy 上做：逐 head 的设备归约 + 同步在 310P 上约 1.8 s/层，
    而 16K 的单层 K 只有 16 MB，搬下来算反而更快。
    """
    t0 = time.perf_counter()
    for li in range(DS.nl):
        k4 = DS.kv[li][0][0].cpu().numpy()                   # (nkv,L,D) fp16
        q4 = DS.qtail[li]                                    # (nh,8,D) fp32 numpy
        s_head = []
        for j in range(DS.nkv):
            kb = k4[j].reshape(DS.nb, BLK, DS.hd).astype(np.float32)
            cen = kb.reshape(DS.nb, 8, BLK // 8, DS.hd).mean(2).reshape(DS.nb * 8, DS.hd)
            for h in range(j * DS.g, (j + 1) * DS.g):
                s_head.append((q4[h] @ cen.T).reshape(8, DS.nb, 8).max(0).max(-1))
        DS.sel28.append([pick_top(s_head[h], DS.kbud) for h in range(DS.nh)])
        sel4 = []
        for j in range(DS.nkv):
            sn = None
            for h in range(j * DS.g, (j + 1) * DS.g):
                s = s_head[h]
                v = (s - s.min()) / (s.max() - s.min() + 1e-6)
                sn = v if sn is None else np.maximum(sn, v)
            sel4.append(pick_top(sn, DS.kbud))
        DS.sel4.append(sel4)
    mark(f"keep tables built in {time.perf_counter() - t0:.2f}s")


def compact_kv():
    """把选中块连续搬出来，得到 decode 直接读的压缩 KV（一次性，CPU gather）。"""
    t0 = time.perf_counter()
    ar = np.arange(BLK)
    for li in range(DS.nl):
        kk = DS.kv[li][0][0].cpu().numpy()                   # (nkv,L,D) fp16
        vv = DS.kv[li][1][0].cpu().numpy()
        ck4 = np.empty((DS.nkv, DS.nsel, DS.hd), np.float16)
        cv4 = np.empty_like(ck4)
        ck28 = np.empty((DS.nh, DS.nsel, DS.hd), np.float16)
        cv28 = np.empty_like(ck28)
        for j in range(DS.nkv):
            flat = (DS.sel4[li][j][:, None] * BLK + ar[None, :]).reshape(-1)
            ck4[j] = kk[j][flat]
            cv4[j] = vv[j][flat]
        for h in range(DS.nh):
            flat = (DS.sel28[li][h][:, None] * BLK + ar[None, :]).reshape(-1)
            ck28[h] = kk[h // DS.g][flat]
            cv28[h] = vv[h // DS.g][flat]
        DS.comp4.append((torch.from_numpy(ck4).unsqueeze(0).npu(),
                         torch.from_numpy(cv4).unsqueeze(0).npu()))
        DS.comp28.append((torch.from_numpy(ck28).unsqueeze(0).npu(),
                          torch.from_numpy(cv28).unsqueeze(0).npu()))
        del ck4, cv4, ck28, cv28
    torch.npu.synchronize()
    mark(f"compact KV done in {time.perf_counter() - t0:.2f}s")


def attn_fwd(self, hidden_states, attention_mask=None, position_ids=None,
             past_key_value=None, output_attentions=False, use_cache=False,
             cache_position=None, position_embeddings=None, **kw):
    bsz, q_len, _ = hidden_states.shape
    hd = DS.hd
    nh, nkv, g = DS.nh, DS.nkv, DS.g
    q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, nkv, hd).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, nkv, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    li = self._p3_idx
    sc = self.scaling

    if q_len > 1:
        DS.kv[li] = (k, v)
        DS.qtail[li] = q[0, :, DS.L - 8:DS.L, :].float().cpu().numpy()
        o = torch_npu.npu_prompt_flash_attention(
            q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(), atten_mask=DS.mask, num_heads=nh,
            num_key_value_heads=nkv, input_layout="BSND", scale_value=sc,
            pre_tokens=q_len, sparse_mode=1)
        return self.o_proj(o.reshape(bsz, q_len, -1)), None

    # KV cache 预分配带 slack，[:, :, :p+1] 这类切片是非连续的：IFA 内部会先做一次
    # contiguous 拷贝（16K/B=8 实测 5.03 vs 1.82 ms/层，2.76×）。改用整块 KV + actual_seq_lengths
    # 声明有效长度，结果逐位一致且免掉这次拷贝，两臂口径才对等。
    if DS.mode == "dense":
        p = DS.L + DS.t
        DS.full_k[li][:, :, p:p + 1] = k
        DS.full_v[li][:, :, p:p + 1] = v
        o = torch_npu.npu_incre_flash_attention(
            q.contiguous(), DS.full_k[li], DS.full_v[li], actual_seq_lengths=[p + 1],
            num_heads=nh, num_key_value_heads=nkv, input_layout="BNSD", scale_value=sc)
    elif DS.mode == "s4":
        p = DS.nsel + DS.t
        DS.c4_k[li][:, :, p:p + 1] = k
        DS.c4_v[li][:, :, p:p + 1] = v
        o = torch_npu.npu_incre_flash_attention(
            q.contiguous(), DS.c4_k[li], DS.c4_v[li], actual_seq_lengths=[p + 1],
            num_heads=nh, num_key_value_heads=nkv, input_layout="BNSD", scale_value=sc)
    else:
        p = DS.nsel + DS.t
        DS.c28_k[li][:, :, p:p + 1] = k[:, DS.hmap]
        DS.c28_v[li][:, :, p:p + 1] = v[:, DS.hmap]
        o = torch_npu.npu_incre_flash_attention(
            q.contiguous(), DS.c28_k[li], DS.c28_v[li], actual_seq_lengths=[p + 1],
            num_heads=nh, num_key_value_heads=nh, input_layout="BNSD", scale_value=sc)

    if DS.mode == "dense" and DS.t == 0 and DS.cap_q[li] is None:
        DS.cap_q[li] = q[0, :, 0, :].float().cpu()
    return self.o_proj(o.transpose(1, 2).reshape(bsz, 1, -1)), None


def make_caches(B, slack):
    """按臂分配运行期 KV：dense 全量、s4/s28 压缩基座按 batch 广播。"""
    L, nsel, hd = DS.L, DS.nsel, DS.hd
    if DS.mode == "dense":
        DS.full_k = [torch.zeros(B, DS.nkv, L + slack, hd, dtype=torch.float16,
                                 device=DEV) for _ in range(DS.nl)]
        DS.full_v = [torch.zeros_like(x) for x in DS.full_k]
        for li in range(DS.nl):
            DS.full_k[li][:, :, :L] = DS.kv[li][0].expand(B, -1, -1, -1)
            DS.full_v[li][:, :, :L] = DS.kv[li][1].expand(B, -1, -1, -1)
    elif DS.mode == "s4":
        DS.c4_k = [torch.zeros(B, DS.nkv, nsel + slack, hd, dtype=torch.float16,
                               device=DEV) for _ in range(DS.nl)]
        DS.c4_v = [torch.zeros_like(x) for x in DS.c4_k]
        for li in range(DS.nl):
            DS.c4_k[li][:, :, :nsel] = DS.comp4[li][0].expand(B, -1, -1, -1)
            DS.c4_v[li][:, :, :nsel] = DS.comp4[li][1].expand(B, -1, -1, -1)
    else:
        DS.c28_k = [torch.zeros(B, DS.nh, nsel + slack, hd, dtype=torch.float16,
                                device=DEV) for _ in range(DS.nl)]
        DS.c28_v = [torch.zeros_like(x) for x in DS.c28_k]
        for li in range(DS.nl):
            DS.c28_k[li][:, :, :nsel] = DS.comp28[li][0].expand(B, -1, -1, -1)
            DS.c28_v[li][:, :, :nsel] = DS.comp28[li][1].expand(B, -1, -1, -1)


def drop_caches():
    DS.full_k = DS.full_v = DS.c4_k = DS.c4_v = DS.c28_k = DS.c28_v = []


def recall_at_t0(scale):
    """decode 第 0 步的 dense fp32 注意力质量 → 选中块内的比例（每 head）。"""
    rec4 = np.zeros((DS.nl, DS.nh), np.float32)
    rec28 = np.zeros((DS.nl, DS.nh), np.float32)
    for li in range(DS.nl):
        if DS.cap_q[li] is None:
            continue
        kk = DS.kv[li][0][0].float().cpu().numpy()       # (nkv,L,D)
        qh_all = DS.cap_q[li].numpy()                     # (nh,D)
        for h in range(DS.nh):
            s = (kk[h // DS.g] @ qh_all[h]) * scale
            s -= s.max()
            e = np.exp(s)
            p = (e / e.sum()).reshape(DS.nb, BLK).sum(1)
            rec28[li, h] = p[DS.sel28[li][h]].sum()
            rec4[li, h] = p[DS.sel4[li][h // DS.g]].sum()
    return rec4, rec28


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--dens", default="020", help="目标密度 ×1e4，如 010/020/030")
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--arms", default="dense,s4,s28")
    ap.add_argument("--recall", type=int, default=1)
    ap.add_argument("--prof-arm", default="", help="只跑单臂（msprof 用，跳过 token 固定）")
    ap.add_argument("--prof-batch", type=int, default=0, help="单臂模式的 batch")
    ap.add_argument("--prefill-warmup", type=int, default=1, help="msprof 时可设 0 只跑一次 prefill")
    ap.add_argument("--out", default="/root/p3/decode_sparse.json")
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer
    from p2_tau_calib import build_text, encode_window

    torch.npu.set_device(DEV)
    batches = [int(x) for x in a.batches.split(",") if x.strip()]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(a.model)
    text, _ = build_text("docs", 1234)
    ids = encode_window(tok, text, 0, a.L)

    model, cfg = P.load_model(a.model)
    nl = len(model.model.layers)
    DS.nl = nl
    DS.nh = cfg.num_attention_heads
    DS.nkv = cfg.num_key_value_heads
    DS.g = DS.nh // DS.nkv
    DS.hd = getattr(cfg, "head_dim", cfg.hidden_size // DS.nh)
    DS.L = a.L
    DS.nb = a.L // BLK
    densI = int(a.dens) * 100          # 与 p3_model_run 同口径：020 -> 2000 (0.20)
    DS.kbud = max(a.kmin, (densI * DS.nb + 5000) // 10000)
    DS.nsel = DS.kbud * BLK
    DS.mask = torch.triu(torch.ones((a.L, a.L), dtype=torch.bool, device=DEV), diagonal=1)
    DS.hmap = torch.tensor([h // DS.g for h in range(DS.nh)], dtype=torch.long, device=DEV)
    DS.kv = [None] * nl
    DS.qtail = [None] * nl
    DS.cap_q = [None] * nl
    for i, layer in enumerate(model.model.layers):
        layer.self_attn._p3_idx = i
        layer.self_attn.forward = attn_fwd.__get__(layer.self_attn)
    if hasattr(model.model, "_update_causal_mask"):
        model.model._update_causal_mask = lambda *x, **k: None

    mark(f"model ready L={a.L} nb={DS.nb} dens={densI / 1e4:.2f} kbud={DS.kbud} "
         f"nsel={DS.nsel} nh={DS.nh} hkv={DS.nkv} g={DS.g}")

    x = ids.to(DEV)
    out = {"L": a.L, "dens": densI / 1e4, "kbud": DS.kbud, "nsel": DS.nsel,
           "steps": a.steps, "warmup": a.warmup, "arms": arms, "results": [],
           "ifa_seqlens": True}

    with torch.no_grad():
        if a.prefill_warmup:
            t0 = time.perf_counter()
            model.model(input_ids=x, use_cache=False, return_dict=True)
            torch.npu.synchronize()
            mark(f"prefill warmup {time.perf_counter() - t0:.2f}s")
        DS.t = -1
        t0 = time.perf_counter()
        hs = model.model(input_ids=x, use_cache=False, return_dict=True).last_hidden_state
        torch.npu.synchronize()
        prefill_s = time.perf_counter() - t0
        logits = model.lm_head(hs[:, -1:]).float()
        del hs
        nxt = int(logits[0, -1].argmax())
        del logits
        mark(f"prefill {prefill_s:.2f}s peak={torch.npu.max_memory_allocated(DEV) / 2**30:.1f}GiB "
             f"first_token={tok.decode([nxt])!r}")

        gen_keep_tables()
        tcmp = time.perf_counter()
        compact_kv()
        compact_s = time.perf_counter() - tcmp
        out["compact_s"] = round(compact_s, 2)
        mark(f"static compaction {compact_s:.2f}s "
             f"({compact_s * 1000.0 / nl:.1f} ms/layer, one-time)")

        # 先固定一条 teacher-forcing token 序列（dense 臂 batch=1 贪心），
        # 后续所有臂/所有 batch 都喂同一条，保证时延可比；顺便在 t=0 抓到 dense 的 q
        if a.prof_arm:
            # msprof 单臂模式：跳过 token 固定，省掉多出来的 decode 步污染 profile
            tokens = [nxt] * (a.warmup + a.steps)
            batches = [a.prof_batch or 1]
            arms = [a.prof_arm]
            mark(f"prof mode arm={a.prof_arm} batch={batches[0]}")
        else:
            DS.mode = "dense"
            drop_caches()
            make_caches(1, a.warmup + a.steps + 8)
            tokens = []
            for s in range(a.warmup + a.steps):
                feed = nxt
                tokens.append(feed)
                DS.t = s
                h = model.model(input_ids=torch.tensor([[feed]], dtype=torch.long, device=DEV),
                                cache_position=torch.tensor([a.L + s], dtype=torch.long,
                                                            device=DEV),
                                use_cache=False, return_dict=True).last_hidden_state
                nxt = int(model.lm_head(h[:, -1:]).float()[0, -1].argmax())
                del h
            torch.npu.synchronize()
            drop_caches()
            torch.npu.empty_cache()
            mark(f"token seq fixed: {tokens[:8]} ...")

        for B in batches:
            for arm in arms:
                DS.mode = arm
                drop_caches()
                torch.npu.empty_cache()
                make_caches(B, a.warmup + a.steps + 8)
                ts, cpu_ts = [], []
                for s in range(a.warmup + a.steps):
                    cur = torch.tensor([[tokens[s]]], dtype=torch.long,
                                       device=DEV).expand(B, -1)
                    pos = torch.tensor([a.L + s], dtype=torch.long, device=DEV)
                    DS.t = s
                    if s == a.warmup:
                        torch.npu.synchronize()
                    tt = time.perf_counter()
                    c0 = time.process_time()
                    h = model.model(input_ids=cur.contiguous(), cache_position=pos,
                                    use_cache=False, return_dict=True).last_hidden_state
                    torch.npu.synchronize()
                    dt = time.perf_counter() - tt
                    cpu_dt = time.process_time() - c0
                    del h
                    if s >= a.warmup:
                        ts.append(dt)
                        cpu_ts.append(cpu_dt)
                arr = np.array(ts) * 1000.0
                cpu_arr = np.array(cpu_ts) * 1000.0
                rec = {"batch": B, "arm": arm, "ms_mean": round(float(arr.mean()), 3),
                       "ms_median": round(float(np.median(arr)), 3),
                       "ms_min": round(float(arr.min()), 3),
                       "ms_max": round(float(arr.max()), 3),
                       "cpu_ms_mean": round(float(cpu_arr.mean()), 3),
                       "per_step_ms": [round(float(v), 3) for v in arr]}
                out["results"].append(rec)
                mark(f"B={B} arm={arm:5s} mean={rec['ms_mean']:.2f}ms "
                     f"median={rec['ms_median']:.2f}ms cpu={rec['cpu_ms_mean']:.2f}ms")
                drop_caches()
                torch.npu.empty_cache()

        if a.recall:
            rec4, rec28 = recall_at_t0(1.0 / math.sqrt(DS.hd))
            out["recall"] = {
                "s4_mean": round(float(rec4.mean()), 4),
                "s28_mean": round(float(rec28.mean()), 4),
                "s4_per_layer": [round(float(v), 4) for v in rec4.mean(1)],
                "s28_per_layer": [round(float(v), 4) for v in rec28.mean(1)],
            }
            mark(f"recall s4={rec4.mean():.4f} s28={rec28.mean():.4f} "
                 f"(decode step0, dense fp32 mass in selected blocks)")

    out["prefill_s"] = round(prefill_s, 2)
    out["npu_peak_gib"] = round(torch.npu.max_memory_allocated(DEV) / 2**30, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    mark(f"saved -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
