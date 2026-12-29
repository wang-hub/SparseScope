#!/usr/bin/env python3
"""③ 模型级评估：Qwen2 / Llama 家族在 310P 上的 prefill TTFT 与块稀疏精度

模型由 --model 指定，按 config.model_type 分派（qwen2 / llama）；rope_scaling
（如 Llama-3.x 的 llama3 缩放）由各家族的 RotaryEmbedding 正确应用。

两个后端（同一套 attention 替换逻辑）
    dense  : npu_prompt_flash_attention 因果（sparse_mode=1 + 上三角 bool 掩码）
    sparse : 逐 head 的块稀疏掩码（块表来自 pool_minmax + per-head tau），
             掩码只影响 prefill；decode 走稠密 PFA（P2 范围只含 prefill 稀疏）

两种任务
    ttft : 单次 prefill 计时（warmup + iters），输出 TTFT 中位数与逐层 attention 耗时
    niah : 自包含 NIAH 类长上下文检索（3 种 needle × 3 个深度 × 多长度），贪心解码判 EM

说明
    稀疏后端用「掩码」实现，PFA 不会因此少算 FLOPs，所以它只用于**精度**评估。
    TTFT 的稀疏加速比由「逐层实测 attention 耗时 + kernel 级实测（EXP-20261110-05）」合成，
    见 --compose 参数。

用法（容器内，已 source set_env.sh）
    python3 p3_model_run.py --mode dense  --task ttft --len 16384 --iters 3 --time-attn 1
    python3 p3_model_run.py --mode sparse --task niah --dens 010 --lens 4096,8192,16384
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
import zlib

import numpy as np
import torch
import torch_npu  # noqa: F401
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.models.llama.modeling_llama import LlamaForCausalLM

BLK = 128
BQ = 128
MODEL = "/models/Qwen2.5-7B-Instruct"
DEV = "npu:0"
NEG = -3.0e38

# 家族 → CausalLM 类。rope 的 apply 函数在 4.51 里两家族语义一致，但 Llama-3.x
# 的 rope_scaling（llama3 缩放）由各自 RotaryEmbedding 处理，故按家族分派。
_MODEL_CLS = {"qwen2": Qwen2ForCausalLM, "llama": LlamaForCausalLM}
_apply_rope = None   # 由 load_model 按家族设置


def set_block(b):
    """离线实验用：把 query/KV 块粒度同时改成 b（默认 128 与部署 kernel 一致）。

    只有 python 评估链路可改；BlockRerankSelect 的 shape 固定为 128，b != 128 时必须
    换用 PyRerank。
    """
    global BLK, BQ
    BLK = BQ = int(b)

T0 = time.time()


def mark(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 权重加载
def load_model(path):
    """meta 上建图 + assign 装载。磁盘权重是 bf16/fp16，310P 的 PFA 走 fp16。

    直接 _from_config 会对大模型做随机初始化，单线程要十几分钟，故绕开。
    支持 Qwen2 与 Llama 两个家族（由 cfg.model_type 分派）。
    """
    global _apply_rope
    cfg = AutoConfig.from_pretrained(path)
    cls = _MODEL_CLS.get(cfg.model_type)
    if cls is None:
        raise RuntimeError(f"unsupported model_type={cfg.model_type} (path={path})")
    if cfg.model_type == "llama":
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as _rope
    else:
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as _rope
    _apply_rope = _rope
    with torch.device("meta"):
        model = cls(cfg)
    index = json.load(open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8"))
    sd = {}
    for s in sorted(set(index["weight_map"].values())):
        sd.update(load_file(os.path.join(path, s), device="cpu"))
    r = model.load_state_dict(sd, strict=False, assign=True)
    del sd
    if r.missing_keys or r.unexpected_keys:
        raise RuntimeError(f"missing={r.missing_keys[:5]} unexpected={r.unexpected_keys[:5]}")
    model = model.half()
    # meta 建图时 rotary 的 inv_freq 是空壳。用同类 RotaryEmbedding 在 CPU 上重建，
    # 以正确应用 rope_scaling（Llama-3.x 的 llama3 缩放无法用裸 rope_theta 公式表达）。
    # inv_freq 必须留 fp32，否则长位置 fp16 下溢。
    rot = model.model.rotary_emb
    fresh = type(rot)(cfg)
    rot.inv_freq = fresh.inv_freq
    if hasattr(fresh, "attention_scaling"):
        rot.attention_scaling = fresh.attention_scaling
    if hasattr(fresh, "original_inv_freq"):
        rot.original_inv_freq = fresh.original_inv_freq
    left = [n for n, b in model.named_buffers() if b.is_meta]
    if left:
        raise RuntimeError(f"meta buffers left: {left}")
    model = model.npu().eval()
    mark(f"model ready ({cfg.model_type}), alloc={torch.npu.memory_allocated(0) / 2**30:.1f} GiB")
    return model, cfg


# ---------------------------------------------------------------- 块选择
def causal_valid(L):
    nqb, nb = math.ceil(L / BQ), math.ceil(L / BLK)
    last_row = np.minimum((np.arange(nqb) + 1) * BQ, L) - 1
    return (np.arange(nb)[None, :] * BLK) <= last_row[:, None]


def diag_ids(L):
    return [list(range((i * BQ) // BLK, (min((i + 1) * BQ, L) - 1) // BLK + 1))
            for i in range(math.ceil(L / BQ))]


def _block_stats(q_h, k_kv, L):
    """query 块统计与 KV 块逐通道 lo/hi（fp32），供各打分变体复用。"""
    nqb, nb = math.ceil(L / BQ), math.ceil(L / BLK)
    qf = q_h[:L].float()
    kf = k_kv[:L].float()
    pq, pk = nqb * BQ - L, nb * BLK - L
    if pq:
        qf = torch.cat([qf, qf.new_zeros(pq, qf.shape[-1])])
    if pk:
        kf = torch.cat([kf, kf.new_zeros(pk, kf.shape[-1])])
    kb = kf.view(nb, BLK, -1)
    return qf.view(nqb, BQ, -1), kb, kb.amin(1), kb.amax(1), kb.mean(1), nqb, nb


def sub_centroids(kb, n, iters=3):
    """kb:(nb,BLK,D) fp32 → (nb,n,D) 子质心。

    初值取连续分段均值，再做 iters 轮 k-means。iters=0 即分段质心（无自适应）。
    """
    nb, blk, d = kb.shape
    c = kb.view(nb, n, blk // n, d).mean(2)
    if iters <= 0:
        return c
    for _ in range(iters):
        dist = ((kb * kb).sum(-1, keepdim=True) + (c * c).sum(-1)[:, None, :]
                - 2.0 * (kb @ c.transpose(1, 2)))
        # 310P 的 ArgMin 在 3D 上触发 aicpu 异常（507018），改用 ReduceMin + 相等比较；
        # 并列时多簇同时认领，cnt 已做保护。
        oh = (dist <= dist.min(-1, keepdim=True)[0]).to(kb.dtype)
        cnt = oh.sum(1).clamp(min=1e-6)
        c = (oh.transpose(1, 2) @ kb) / cnt[..., None]
    return c


def block_scores(q_h, k_kv, L, variants=("pool",)):
    """块分数 s[variant]:(nqb,nb) fp32 numpy。q_h:(L,D) k_kv:(L,D) fp16 on npu。

    pool    : Σ_c max(qbar·lo, qbar·hi)           query 块均值池化（kernel 现状）
    qmax    : Σ_c max(qmx·lo,  qmx·hi)            query 块逐通道 max
    hybrid  : 逐通道取 pool 与 qmax 的较大者
    qcorner : query 块 [qmin,qmax] × KV 块 [lo,hi] 的四角上界
    lastq   : 只用 query 块最后一个 token 的上界（块内其余 query 不参与，抗 padding 稀释）
    token16 : query 块最后 16 个 token 的上界再取 max
    token   : max_t Σ_c max(q_t·lo, q_t·hi)       query 块内逐 token 上界再取 max
    kmeanN  : max_t q_t · mean(K_block)           K 块质心点积（不做 min/max 展开，紧得多）
    ksegN   : max_c max_t q_t · mean(K 的第 c 个连续分段)   N 个分段质心
    ksubN   : max_c max_t q_t · c_c                 N 个 k-means 子质心
    """
    qb, kb, lo, hi, kbar, nqb, nb = _block_stats(q_h, k_kv, L)
    cache = {}

    def mm(name, v):
        if name not in cache:
            cache[name] = torch.maximum(v[:, None, :] * lo[None],
                                        v[:, None, :] * hi[None]).sum(-1)
        return cache[name]

    qbar = qb.mean(1)
    out = {}
    if "pool" in variants:
        out["pool"] = mm("pool", qbar)
    if "qmax" in variants:
        out["qmax"] = mm("qmax", qb.amax(1))
    if "hybrid" in variants:
        out["hybrid"] = torch.maximum(mm("pool", qbar), mm("qmax", qb.amax(1)))
    if "qcorner" in variants:
        out["qcorner"] = torch.maximum(torch.maximum(mm("qmax", qb.amax(1)),
                                                     mm("qmin", qb.amin(1))),
                                       mm("pool", qbar))
    if "lastq" in variants:
        out["lastq"] = mm("lastq", qb[:, -1, :])
    # tokN：query 块最后 N 个 token 的逐 token 上界再取 max（N=BQ 即整块，等价 token 变体）。
    # max(q*lo, q*hi) 逐通道等于 q>0 ? q*hi : q*lo，故可拆成两次矩阵乘。
    # kmeanN：同样取最后 N 个 token，但用 K 块质心代替逐通道 min/max 上界（紧很多、成本同量级）。
    for name in variants:
        kind = ""
        if name == "token":
            n, kind = BQ, "tok"
        elif name.startswith("tok") and name[3:].isdigit():
            n, kind = min(int(name[3:]), BQ), "tok"
        elif name.startswith("kmean") and name[5:].isdigit():
            n, kind = min(int(name[5:]), BQ), "kmean"
        elif name.startswith("kseg") and name[4:].isdigit():
            n, kind = min(int(name[4:]), BLK), "kseg"
        elif name.startswith("ksub") and name[4:].isdigit():
            n, kind = min(int(name[4:]), BLK), "ksub"
        if not kind:
            continue
        if kind in ("kseg", "ksub"):
            nq = min(BQ, 8)
            qf = qb[:, -nq:, :].reshape(nqb * nq, -1)
            cen = sub_centroids(kb, n, 0 if kind == "kseg" else 3)   # (nb,n,D)
            s = qf @ cen.reshape(nb * n, -1).T
            out[name] = s.view(nqb, nq, nb, n).amax(1).amax(-1)
            continue
        qf = qb[:, -n:, :].reshape(nqb * n, -1)
        if kind == "tok":
            s = torch.clamp(qf, min=0) @ hi.T + torch.clamp(qf, max=0) @ lo.T
        else:
            s = qf @ kbar.T
        out[name] = s.view(nqb, n, nb).amax(1)
    return {k: v.cpu().numpy() for k, v in out.items()}


def block_score(q_h, k_kv, L):
    """pool_minmax 上界（kernel / tau 标定口径）。

    与 p2_tau_calib / BlockScoreSelect 一致：逐通道取 max 再求和（Σ_c max(q·lo, q·hi)）。
    早期写成 max(Σq·lo, Σq·hi) 会让分数整体偏小，同样的 tau 选出更多块（密度 0.10→0.20）。
    """
    return block_scores(q_h, k_kv, L, ("pool",))["pool"]


def norm_r(s, valid):
    """与 keep_from_score 同口径的行内归一化分数（正行 s/rowmax，负行动态范围）。"""
    sm = np.where(valid, s, -np.inf)
    rowmax = sm.max(-1, keepdims=True)
    rowmin = np.where(valid, s, np.inf).min(-1, keepdims=True)
    pos, neg = rowmax > 0, rowmax < 0
    rng = rowmax - rowmin
    ok = pos | (neg & (rng > 0))
    scale = np.where(pos, rowmax, np.where(neg, rng, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(pos, sm / scale, (sm - rowmin) / scale)
    return np.where(ok & np.isfinite(sm), r, -np.inf)


def keep_from_score(s, tau, k_min=4, L=16384, k_remote=0, near_win=4):
    """与 BlockScoreSelect 同口径：行内归一化 + 离线 tau 绝对阈值 + 对角/sink 恒保 + k_min 兜底。

    tau 表由 p2_tau_calib 标定，本身就是 r 的分位阈值（r∈[-1,1]，可为负），
    直接当阈值用：正行 thr=tau*rowmax，负行 thr=rowmin+tau*(rowmax-rowmin)。

    k_remote>0 时叠加「远端配额」：每行在距对角 >near_win 块的候选里强制按分数取前
    k_remote 个，再从可裁剪块（非配额/非对角/非 sink）里剔掉分数最低的同等数量，
    使总密度保持不变（密度是性能口径，不能被配额悄悄抬高）。
    """
    valid = causal_valid(L)
    sm = np.where(valid, s, -np.inf)
    rowmax = sm.max(-1, keepdims=True)
    rowmin = np.where(valid, s, np.inf).min(-1, keepdims=True)
    pos, neg = rowmax > 0, rowmax < 0
    rng = rowmax - rowmin
    ok = pos | (neg & (rng > 0))
    thr_score = np.where(pos, tau * rowmax,
                         np.where(neg, rowmin + tau * rng, -np.inf))
    keep = np.where(np.isfinite(sm), sm >= thr_score, False) & valid
    keep |= (~ok).squeeze(-1)[:, None] & valid
    diag = diag_ids(L)
    for i, js in enumerate(diag):
        for j in js:
            if j < keep.shape[1]:
                keep[i, j] = True
    keep[:, 0] = True
    cnt = keep.sum(-1)
    need = cnt < np.minimum(k_min, valid.sum(-1))
    if need.any():
        topk = np.argsort(-np.where(valid, s, -np.inf), axis=-1)[..., :k_min]
        add = np.zeros_like(keep)
        np.put_along_axis(add, topk, True, axis=-1)
        keep |= add & need[..., None] & valid
    if k_remote > 0:
        nrow, nb = keep.shape
        rows = np.arange(nrow)[:, None]
        remote = valid & (np.arange(nb)[None, :] < (rows - near_win))   # 距对角 >near_win
        has = remote.any(1)
        if has.any():
            prot = np.zeros((nrow, nb), bool)
            for i, js in enumerate(diag):
                prot[i, js] = True
            prot[:, 0] = True
            kq = min(k_remote, nb)
            quota = np.argpartition(-np.where(remote, s, -np.inf), kq - 1, axis=1)[:, :kq]
            qm = np.zeros((nrow, nb), bool)
            np.put_along_axis(qm, quota, True, axis=1)
            qm &= has[:, None]
            prot |= qm
            base = keep.sum(1)
            keep |= qm
            excess = keep.sum(1) - base
            trim = keep & ~prot
            if (excess > 0).any():
                order = np.argsort(np.where(trim, s, np.inf), axis=1)
                pos = np.empty_like(order)
                np.put_along_axis(pos, order, np.broadcast_to(np.arange(nb), order.shape), axis=1)
                keep &= ~(trim & (pos < excess[:, None]))
    return keep


def head_mask(keep, L, tok_causal=None):
    """(nqb,nb) bool 保留表 → (L,L) bool 掩码（True=屏蔽），设备侧展开。

    keep 只做到块级因果，对角块内部仍包含未来 token；因果 LM 必须再叠一层
    token 级上三角，否则每个 token 都能看到同块内最多 127 个未来 token，
    逐层累积会把 NLL 从 3.08 抬到 6.00（实测）。kernel 侧本来就带块内因果。
    """
    t = torch.from_numpy(~keep).to(DEV)                    # (nqb,nb) 仅 16KB
    nqb, nb = t.shape
    # repeat_interleave 在 310P 上退化成逐元素 gather：16K 单 head 要 37.4s（784 head = 8h/样本）。
    # expand+reshape 走连续拷贝，结果逐位相同，单 head 只要 20.9ms。
    m = t[:, None, :, None].expand(nqb, BQ, nb, BLK).reshape(nqb * BQ, nb * BLK)
    if m.shape[0] != L or m.shape[1] != L:
        m = m[:L, :L].contiguous()
    if tok_causal is not None:
        m |= tok_causal
    return m


# ---------------------------------------------------------------- 两段式选块
class PyRerank:
    """BlockRerankSelect 的 python 等价实现（块粒度可配，用于 64/128 对照）。

    语义与 kernel 一致（见 p2_check_brs.py）：
      块分 = 末 8 个 query 行 × 块内全部 token 的 max(q·k)/sqrt(D)
      非候选/非因果块 -> -3e38
      恒保对角块 j=i 与 sink 块 j=0，其余取前 max(0, k-2) 个，
      k = max(k_min, round(dens*(i+1)))
    区别只在性能：逐 query 块调 matmul，远慢于 kernel，仅用于离线归因。
    """

    def __init__(self, k_min=4):
        self.k_min = k_min

    def __call__(self, qT, kT, cand, cfg):
        nh, L, hd = qT.shape
        hkv = kT.shape[0]
        g = nh // hkv
        nqb = math.ceil(L / BQ)
        nb = math.ceil(L / BLK)
        assert L % BLK == 0 and L % BQ == 0, f"L={L} 需同时整除 BLK={BLK} BQ={BQ}"
        kmin = int(cfg[0].item() if hasattr(cfg[0], "item") else cfg[0])
        dI = int(cfg[1].item() if hasattr(cfg[1], "item") else cfg[1])
        scale = 1.0 / math.sqrt(hd)
        score = torch.full((nh, nqb, nb), NEG, dtype=torch.float32, device=qT.device)
        candb = cand > 0.5
        # (hkv, hd, L) fp32 连续转置：NPU 的 3D @ 2D 非连续转置视图会报 expand 维度错
        kf = torch.stack([kT[j].float().t().contiguous() for j in range(hkv)])
        nrow = 8
        last_row = np.minimum((np.arange(nqb) + 1) * BQ, L) - 1

        # 每个 query 块取末 8 行（不足补末行），摊平成固定索引
        rid_list = []
        for i in range(nqb):
            r0 = max(0, int(last_row[i]) - nrow + 1)
            rr = list(range(r0, int(last_row[i]) + 1))
            rr += [int(last_row[i])] * (nrow - len(rr))
            rid_list.extend(rr)
        # 每批固定 C 个 query 块；尾部不足补末行（结果随后丢弃），保证 matmul 形状唯一
        C = min(16, nqb)
        nchunk = math.ceil(nqb / C)
        rid_list.extend([rid_list[-1]] * (nchunk * C * nrow - len(rid_list)))
        rid_t = torch.from_numpy(np.array(rid_list, np.int64)).to(qT.device)
        jmax_np = last_row // BLK
        causal_col = torch.from_numpy(
            np.arange(nb)[None, :] <= jmax_np[:, None]).to(qT.device)   # (nqb,nb)
        diag_col = torch.from_numpy(
            np.arange(nb)[None, :] == np.arange(nqb)[:, None]).to(qT.device)
        ar = torch.arange(nb, dtype=torch.long, device=qT.device)
        neg_blk = torch.full((nh, C, nb), NEG, dtype=torch.float32, device=qT.device)

        # 固定形状 (g*C*8, hd) @ (hd, L)：整段 L 一次算完，块内再折叠，全程只编译一次
        for c in range(nchunk):
            i0 = c * C
            i1 = min(i0 + C, nqb)
            m = i1 - i0
            qs = qT.index_select(1, rid_t[c * C * nrow:(c + 1) * C * nrow]).float()
            tok = torch.empty((nh, C * nrow, L), dtype=torch.float32, device=qT.device)
            for j in range(hkv):
                hs = slice(j * g, (j + 1) * g)
                tok[hs] = (qs[hs].reshape(g * C * nrow, hd) @ kf[j]).view(
                    g, C * nrow, L)
            sblk = (tok * scale).view(nh, C, nrow, nb, BLK).amax(2).amax(-1)[:, :m]
            sblk = torch.where(causal_col[i0:i1][None], sblk, neg_blk[:, :m])
            sblk = torch.where(candb[:, i0:i1, :], sblk, neg_blk[:, :m])
            score[:, i0:i1, :] = sblk
            del tok, qs

        # 一次性选块：forced(对角+sink) ∪ 候选中分数前 kfree；argsort 固定形状
        forced = diag_col[None, :, :].expand(nh, nqb, nb).clone()
        forced[:, :, 0] = True
        free = candb & ~forced
        sm = torch.where(free, score, torch.full_like(score, NEG))
        order = torch.argsort(sm, dim=-1, descending=True)
        pos = torch.empty_like(order)
        pos.scatter_(2, order, ar.view(1, 1, nb).expand(nh, nqb, nb).contiguous())
        k_all = np.maximum(kmin, (dI * (np.arange(nqb) + 1) / 10000.0 + 0.5).astype(np.int64))
        kfree = torch.from_numpy(np.maximum(0, k_all - 2)).to(qT.device).view(1, nqb, 1)
        keep = (forced | (free & (pos < kfree))).half()
        return keep, score


def cand_from_scores(s_all, densI, k_min, mult, group):
    """stage1 分数 → 候选块表 (nh,nqb,nb) fp16。

    每行按 kseg8 取 top-(mult*k) 作为候选（k 与 kernel 的预算公式逐位一致），
    再在 kv-head 组内取并集：同组共享一次 K 读取，候选集取并集只增不减，
    对每个 head 都是超集，不改变预算、只提高召回。
    """
    nh, nqb, nb = s_all.shape
    cand = np.zeros((nh, nqb, nb), np.float16)
    for h in range(nh):
        for i in range(nqb):
            k = max(k_min, (densI * (i + 1) + 5000) // 10000)
            kc = min(mult * k, i + 1)
            row = s_all[h, i, :i + 1]
            idx = np.argpartition(-row, kc - 1)[:kc]
            cand[h, i, idx] = 1.0
    for g in range(nh // group):
        lo = g * group
        u = cand[lo:lo + group].max(0)
        cand[lo:lo + group] = u
    return cand


def sparse_pfa_2stage(q4, k4, v4, li, scale, mod):
    """两段式：kseg8 候选集 → BlockRerankSelect 精确 max8 重排 → 逐 head PFA。"""
    st = AttnState
    L = st.L
    nh = mod.config.num_attention_heads
    hkv = mod.config.num_key_value_heads
    g = nh // hkv
    nb = math.ceil(L / BLK)

    qT = q4[0].transpose(0, 1).contiguous()      # (nh, L, hd)
    kT = k4[0].transpose(0, 1).contiguous()      # (hkv, L, hd)

    t1 = time.perf_counter()
    dI = st.densI if st.densI_layer is None else st.densI_layer[li]
    s_all = np.empty((nh, nb, nb), np.float32)
    for h in range(nh):
        s_all[h] = block_scores(qT[h], kT[h // g], L, (st.qpool,))[st.qpool]
    cand = cand_from_scores(s_all, dI, st.k_min, st.mult, g)
    cand_t = torch.from_numpy(cand).npu()
    cfg = torch.tensor([st.k_min, dI], dtype=torch.int32, device=DEV)
    tsel = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    keep_t, score_t = st.brs(qT, kT, cand_t, cfg)
    torch.npu.synchronize()
    trerank = (time.perf_counter() - t2) * 1000.0
    keep_np = keep_t.cpu().numpy() > 0.5

    # 对拍用：把某一层的真实输入/输出落盘，交给 p2_check_brs.py 做 numpy 参考校验
    if os.environ.get("BRS_DUMP", "") == str(li):
        d = "/root/p3/brs_dump"
        os.makedirs(d, exist_ok=True)
        qT.cpu().numpy().tofile(os.path.join(d, "q.bin"))
        kT.cpu().numpy().tofile(os.path.join(d, "k.bin"))
        cand.tofile(os.path.join(d, "cand.bin"))
        keep_t.cpu().numpy().tofile(os.path.join(d, "keep.bin"))
        score_t.cpu().numpy().tofile(os.path.join(d, "score.bin"))
        np.array([st.k_min, dI], np.int32).tofile(os.path.join(d, "cfg.bin"))
        with open(os.path.join(d, "meta.txt"), "w") as f:
            f.write(f"hq {nh}\nhkv {hkv}\nL {L}\nD {qT.shape[-1]}\n")
            f.write(f"density {dI / 1e4}\nkmin {st.k_min}\ncand_p 1.0\n")
        mark(f"brs dump -> {d} (layer {li}, L={L})")

    out = torch.empty_like(q4)
    for h in range(nh):
        kvh = h // g
        keep_h = keep_np[h]
        m = head_mask(keep_h, L, st.dense_mask)
        o = pfa(q4[:, :, h:h + 1, :].contiguous(), k4[:, :, kvh:kvh + 1, :].contiguous(),
                v4[:, :, kvh:kvh + 1, :].contiguous(), m, scale, 1, 1, L)
        out[:, :, h, :] = o[:, :, 0, :]
        st.dens[li, h] = keep_h[st.valid].sum() / st.valid.sum()
        del m, o
    st.t_sel[li] = tsel
    st.t_rerank[li] = trerank
    return out


# ---------------------------------------------------------------- attention 后端
class AttnState:
    mode = "dense"
    L = 0
    tau = None            # (n_layers, n_heads) fp32
    k_min = 4
    qpool = "pool"        # 打分变体：pool / qmax / hybrid / qcorner / token
    k_remote = 0          # 远端配额（0 = 关闭）
    near_win = 4          # 距对角多少块以内算「近邻」
    kv = None
    dens = None
    t_attn = None
    t_sel = None
    attn_bench = False
    dense_mask = None
    valid = None
    tok_causal = None
    two_stage = False     # True = 两段式（kseg8 候选集 + BlockRerankSelect 重排）
    mult = 2              # 候选倍率 kc = mult * k
    densI = 2000          # 目标密度 ×1e4（两段式的预算口径）
    densI_layer = None    # 逐层密度（×1e4 的 int 列表，长度 = n_layers；None 表示用 densI）
    brs = None            # BlockRerankSelect 句柄
    t_rerank = None
    selector = None       # 外部选择器 (q4,k4,v4,li,mod,st)->keep[nh,nqb,nb] bool


def pfa(q4, k4, v4, mask, scale, Hq, Hkv, kv_len, sparse_mode=1):
    return torch_npu.npu_prompt_flash_attention(
        q4, k4, v4, atten_mask=mask, num_heads=Hq, num_key_value_heads=Hkv,
        input_layout="BSND", scale_value=scale, pre_tokens=kv_len, sparse_mode=sparse_mode)


def _buf(st, name, shape, src):
    """复用预分配的 BSND/QKV 缓冲，避免逐层 contiguous 产生大块分配抖动。

    14B 形状下 q4 单层 167 MB，逐层新分配会让 NPU 分配器在缓存上限附近抖动，
    实测把 744 ms/层的 PFA 拖成 744/1660/2740 ms 三档。仅 prefill 计时路径启用。
    """
    b = getattr(st, name, None)
    if b is None or tuple(b.shape) != tuple(shape) or b.dtype != src.dtype:
        b = torch.empty(shape, dtype=src.dtype, device=src.device)
        setattr(st, name, b)
    return b


def attn_forward(self, hidden_states, attention_mask=None, position_ids=None,
                 past_key_value=None, output_attentions=False, use_cache=False,
                 cache_position=None, position_embeddings=None, **kw):
    st = AttnState
    bsz, q_len, _ = hidden_states.size()
    hd = self.head_dim
    nh = self.config.num_attention_heads
    hkv = self.config.num_key_value_heads
    q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = _apply_rope(q, k, cos, sin)
    # reuse_qkv_buf 只在纯 prefill 计时路径打开（该路径不解码，故不驻留 st.kv）
    reuse = getattr(st, "reuse_qkv_buf", False) and q_len > 1
    if reuse:
        q4 = _buf(st, "b_q4", (bsz, q_len, nh, hd), q)
        q4.copy_(q.transpose(1, 2))
        k4 = _buf(st, "b_k4", (bsz, q_len, hkv, hd), k)
        k4.copy_(k.transpose(1, 2))
        v4 = _buf(st, "b_v4", (bsz, q_len, hkv, hd), v)
        v4.copy_(v.transpose(1, 2))
    else:
        q4 = q.transpose(1, 2).contiguous()
        k4 = k.transpose(1, 2).contiguous()
        v4 = v.transpose(1, 2).contiguous()
    scale = 1.0 / math.sqrt(hd)
    li = self._p3_idx

    cap = getattr(st, "capture", None)
    if cap is not None:
        r1 = min(st.capture_pos + 1, q_len)
        r0 = max(0, r1 - st.capture_n)
        cap[li] = (q4[:, r0:r1, :].detach().clone(), k4.detach().clone())

    # 逐层回调：C″ 的块表离线生成（拿到该层 q4/k4 后立刻打分+重排，不驻留全模型 Q/K）
    hook = getattr(st, "keep_hook", None)
    if hook is not None:
        hook(li, q4, k4)

    if q_len > 1:                                   # prefill
        if q_len != st.L:
            # teacher-forcing 会在原文后追加答案前缀，序列比 install 时的 L 长，掩码要按实际长度重建
            st.L = q_len
            st.valid = causal_valid(q_len)
            st.dense_mask = torch.triu(
                torch.ones((q_len, q_len), dtype=torch.bool, device=DEV), diagonal=1)
        if not reuse:            # 复用缓冲时 st.kv 只会存同一组别名，纯 prefill 计时不需要
            st.kv[li] = (k4, v4)
        if st.attn_bench:
            torch.npu.synchronize()
            t0 = time.perf_counter()
            o = (pfa(q4, k4, v4, st.dense_mask, scale, nh, hkv, st.L)
                 if st.mode == "dense" else sparse_pfa(q4, k4, v4, li, scale, self))
            torch.npu.synchronize()
            st.t_attn[li] = (time.perf_counter() - t0) * 1000.0
        elif st.mode == "dense":
            o = pfa(q4, k4, v4, st.dense_mask, scale, nh, hkv, st.L)
        else:
            o = sparse_pfa(q4, k4, v4, li, scale, self)
    else:                                           # decode：KV 追加后走稠密
        kk, vv = st.kv[li]
        k4 = torch.cat([kk, k4], dim=1)
        v4 = torch.cat([vv, v4], dim=1)
        st.kv[li] = (k4, v4)
        o = pfa(q4, k4, v4, None, scale, nh, hkv, k4.shape[1], sparse_mode=0)

    o = o.reshape(bsz, q_len, -1)
    return self.o_proj(o), None


def sparse_pfa_selector(q4, k4, v4, li, scale, mod):
    """外部选择器：一次性给出 (nh,nqb,nb) keep，再逐 head 调 PFA。

    与 sparse_pfa 的区别只在「怎么选块」：分数、预算、强制块全部由 selector 负责，
    Quest / InfLLM / MoBA / XAttention / Static / Random / Oracle 共用同一条计算路径，
    从而把「选择算法」与「块稀疏 kernel」解耦，保证对比公平。
    """
    st = AttnState
    L = st.L
    nh = mod.config.num_attention_heads
    hkv = mod.config.num_key_value_heads
    g = nh // hkv
    torch.npu.synchronize()          # 选择器内含一次回传同步；先清空队列，t_sel 才只含选择开销
    t1 = time.perf_counter()
    keep_all = st.selector(q4, k4, v4, li, mod, st)
    tsel = (time.perf_counter() - t1) * 1000.0
    out = torch.empty_like(q4)
    for h in range(nh):
        kvh = h // g
        keep_h = keep_all[h]
        m = head_mask(keep_h, L, st.dense_mask)
        o = pfa(q4[:, :, h:h + 1, :].contiguous(), k4[:, :, kvh:kvh + 1, :].contiguous(),
                v4[:, :, kvh:kvh + 1, :].contiguous(), m, scale, 1, 1, L)
        out[:, :, h, :] = o[:, :, 0, :]
        st.dens[li, h] = keep_h[st.valid].sum() / st.valid.sum()
        del m, o
    st.t_sel[li] = tsel
    return out


def sparse_pfa(q4, k4, v4, li, scale, mod):
    st = AttnState
    if st.two_stage:
        return sparse_pfa_2stage(q4, k4, v4, li, scale, mod)
    if st.selector is not None:
        return sparse_pfa_selector(q4, k4, v4, li, scale, mod)
    L = st.L
    nh = mod.config.num_attention_heads
    hkv = mod.config.num_key_value_heads
    g = nh // hkv
    out = torch.empty_like(q4)
    tsel = 0.0
    for h in range(nh):
        kvh = h // g
        t1 = time.perf_counter()
        s = block_scores(q4[0, :, h, :], k4[0, :, kvh, :], L, (st.qpool,))[st.qpool]
        keep = keep_from_score(s, float(st.tau[li, h]), st.k_min, L,
                               st.k_remote, st.near_win)
        m = head_mask(keep, L, st.dense_mask)
        tsel += (time.perf_counter() - t1) * 1000.0
        o = pfa(q4[:, :, h:h + 1, :].contiguous(), k4[:, :, kvh:kvh + 1, :].contiguous(),
                v4[:, :, kvh:kvh + 1, :].contiguous(), m, scale, 1, 1, L)
        out[:, :, h, :] = o[:, :, 0, :]
        st.dens[li, h] = keep[st.valid].sum() / st.valid.sum()
        del m, o
    st.t_sel[li] = tsel
    return out


def install(model, mode, tau=None, L=0, k_min=4, attn_bench=False,
            qpool="pool", k_remote=0, near_win=4, two_stage=False, mult=2, densI=2000,
            densI_layer=None, brs_cls=None, reuse_qkv_buf=False, selector=None):
    nl, nh = len(model.model.layers), model.config.num_attention_heads
    AttnState.mode = mode
    AttnState.L = L
    AttnState.tau = tau
    AttnState.k_min = k_min
    AttnState.qpool = qpool
    AttnState.k_remote = k_remote
    AttnState.near_win = near_win
    AttnState.attn_bench = attn_bench
    AttnState.two_stage = two_stage
    AttnState.mult = mult
    AttnState.densI = densI
    AttnState.densI_layer = densI_layer
    AttnState.kv = [None] * nl
    AttnState.dens = np.zeros((nl, nh), np.float32)
    AttnState.reuse_qkv_buf = reuse_qkv_buf
    AttnState.b_q4 = AttnState.b_k4 = AttnState.b_v4 = None
    AttnState.t_attn = [0.0] * nl
    AttnState.t_sel = [0.0] * nl
    AttnState.t_rerank = [0.0] * nl
    AttnState.keep_hook = None
    AttnState.selector = selector
    if two_stage:
        if brs_cls is None:
            from p3_brs import BlockRerankSelect
            brs_cls = BlockRerankSelect
        AttnState.brs = brs_cls(k_min) if brs_cls is PyRerank else brs_cls()
    AttnState.valid = causal_valid(L) if L else None
    AttnState.dense_mask = torch.triu(
        torch.ones((L, L), dtype=torch.bool, device=DEV), diagonal=1) if L else None
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        a._p3_idx = i
        a.forward = attn_forward.__get__(a)


# ---------------------------------------------------------------- NIAH 任务
# 30 句固定语料在 4K/16K 会被重复几十次，模型会退化复读（实测出现 8208208208 类输出），
# 因此改用大词表模板生成：句子组合空间 ~1e8，避免上下文自相似。
SUBJ = ["engineer", "farmer", "pilot", "teacher", "chemist", "geologist", "archivist",
        "carpenter", "nurse", "cartographer", "musician", "botanist", "clerk", "sailor",
        "surveyor", "electrician", "librarian", "sculptor", "tutor", "courier",
        "inspector", "printer", "tailor", "baker", "diver", "ranger", "warden", "weaver",
        "physicist", "mason", "plumber", "painter", "judge", "curator", "mechanic"]
VERB = ["inspected", "repaired", "measured", "catalogued", "transported", "described",
        "recovered", "assembled", "questioned", "photographed", "unloaded", "calibrated",
        "sketched", "audited", "delivered", "rearranged", "sampled", "logged",
        "compared", "rebuilt", "annotated", "weighed", "packed", "sealed",
        "examined", "tested", "recorded", "restored", "divided", "counted"]
OBJ = ["turbine", "harbour", "granary", "manuscript", "compass", "reservoir", "kiln",
       "ledger", "antenna", "orchard", "boiler", "lighthouse", "archive", "viaduct",
       "telescope", "pipeline", "greenhouse", "anchor", "blueprint", "silo",
       "furnace", "map", "cabinet", "platform", "well", "dock", "tunnel", "clock",
       "battery", "scaffold", "waterwheel", "satchel", "spectrometer", "windmill"]
ADJ = ["weathered", "northern", "copper", "silent", "narrow", "distant", "polished",
       "abandoned", "tidal", "wooden", "granite", "hollow", "shaded", "rusted",
       "eastern", "circular", "fragile", "reinforced", "quiet", "steep",
       "lowland", "coastal", "ornate", "spare", "upland", "walled", "frozen",
       "southern", "modular", "temporary"]
PLACE = ["valley", "estuary", "plateau", "courtyard", "ridge", "quarry", "marsh",
         "suburb", "dockyard", "foothills", "lagoon", "terminus", "ward", "crossing",
         "commons", "heath", "basin", "wharf", "junction", "hollow"]
TPL = [
    "The {adj} {subj} {verb} the {obj} near the {place}.",
    "In {year}, a {adj} {subj} {verb} {num} {obj}s at the {place}.",
    "A {adj} {subj} {verb} the {obj} before the {place} was closed.",
    "Nobody expected that the {adj} {subj} would {verb} the {obj} again.",
    "The {subj} {verb} the {obj} while the {place} stayed {adj}.",
    "Records show that the {adj} {obj} was {verb} by a {subj} in {year}.",
    "After the {place} reopened, the {subj} {verb} every {obj} in {num} days.",
    "The {adj} {place} still holds the {obj} that the {subj} {verb}.",
    "Every {obj} in the {adj} {place} was {verb} by the same {subj}.",
    "The {subj} noted {num} {obj}s along the {adj} edge of the {place}.",
    "Although the {place} was {adj}, the {subj} {verb} the {obj} anyway.",
    "The {adj} {subj} kept a {obj} beside the {place} for {num} years.",
    "Visitors to the {adj} {place} often ask why the {subj} {verb} the {obj}.",
    "The {obj} near the {place} was {verb} in {year} and left untouched since.",
    "A {subj} from the {adj} {place} {verb} the {obj} and returned by evening.",
]

NEEDLE_TPL = {
    "number": "The secret passcode for the vault is {v}.",
    "uuid": "The secret passcode for the vault is {v}.",
    "word": "The secret passcode for the vault is {v}.",
}
QUESTION = ("\n\nQuestion: What is the secret passcode for the vault mentioned in the text above? "
            "Answer with the passcode only, no explanation.")


def gen_needle(kind, rng):
    if kind == "number":
        return "%07d" % rng.randrange(10 ** 7)
    if kind == "uuid":
        h = "0123456789abcdef"
        return "%s-%s-%s-%s-%s" % (
            "".join(rng.choice(h) for _ in range(8)),
            "".join(rng.choice(h) for _ in range(4)),
            "".join(rng.choice(h) for _ in range(4)),
            "".join(rng.choice(h) for _ in range(4)),
            "".join(rng.choice(h) for _ in range(12)))
    return "".join(rng.choice("bcdfghjklmnpqrstvwxz") for _ in range(12))


def make_filler(tok, n_tokens, rng):
    """按模板 + 大词表生成 n_tokens 个 filler token，避免上下文自相似导致的复读退化。"""
    out = []
    while len(out) < n_tokens:
        s = TPL[rng.randrange(len(TPL))].format(
            adj=rng.choice(ADJ), subj=rng.choice(SUBJ), verb=rng.choice(VERB),
            obj=rng.choice(OBJ), place=rng.choice(PLACE),
            year=rng.randrange(1850, 2030), num=rng.randrange(2, 900))
        out.extend(tok(s + " ", add_special_tokens=False).input_ids)
    return out[:n_tokens]


DOC_ROOT = "/usr/local/Ascend"
_POOL = None


def real_pool(tok, need):
    """真实语料 token 池：Ascend 官方 markdown（与 p2_tau_calib 的 docs 语料一致）。

    RULER 的 haystack 用真实文档；模板生成的 filler 只有 15 种句式，
    4K 下同构句重复 ~250 次，会干扰检索（实测 dense/native 都只有 0.13~0.2）。
    """
    global _POOL
    if _POOL is not None and len(_POOL) >= need:
        return _POOL
    files = []
    for root, _, names in os.walk(DOC_ROOT):
        files.extend(os.path.join(root, n) for n in names if n.endswith(".md"))
    files.sort()
    seen, ids = set(), []
    for p in files:
        try:
            t = open(p, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(t) < 200:
            continue
        h = hash(t)
        if h in seen:
            continue
        seen.add(h)
        for i in range(0, len(t), 32768):
            ids.extend(tok(t[i:i + 32768], add_special_tokens=False).input_ids)
        if len(ids) >= max(need, 70000):
            break
    if len(ids) < need:
        raise RuntimeError(f"真实语料不足: {len(ids)} < {need}")
    _POOL = ids
    mark(f"haystack pool = {len(ids)} tokens ({len(seen)} files)")
    return _POOL


def build_sample(tok, L, kind, depth, seed, hay="real", align=0, extra=0):
    rng = random.Random(seed)
    needle = gen_needle(kind, rng)
    msgs = [{"role": "user", "content": "@@DOC@@" + QUESTION}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre, post = text.split("@@DOC@@")
    pre_ids = tok(pre, add_special_tokens=False).input_ids
    post_ids = tok(post, add_special_tokens=False).input_ids
    needle_ids = tok(NEEDLE_TPL[kind].format(v=needle) + " ", add_special_tokens=False).input_ids
    body_len = L - len(pre_ids) - len(post_ids) - len(needle_ids)
    if align:
        # 310P 的 PFA 在带 atten_mask 时要求 Qs 是 128 的整数倍（否则 tiling 直接失败）
        total = len(pre_ids) + body_len + len(needle_ids) + len(post_ids) + extra
        body_len += (-total) % align
    if body_len < 256:
        raise RuntimeError("L too small")
    if hay == "real":
        pool = real_pool(tok, body_len + 1024)
        off = rng.randrange(0, len(pool) - body_len)
        body = pool[off:off + body_len]
    else:
        body = make_filler(tok, body_len, rng)
    at = int(depth * len(body))
    ids = pre_ids + body[:at] + needle_ids + body[at:] + post_ids
    return ids, needle


def norm(s):
    return re.sub(r"[^0-9a-z]", "", s.lower())


def run_niah(model, tok, L, kind, depth, seed, max_new=48, hay="real"):
    ids, needle = build_sample(tok, L, kind, depth, seed, hay)
    Lx = len(ids)
    x = torch.tensor([ids], dtype=torch.long, device=DEV)
    if AttnState.mode == "native":
        # 模型自带 sdpa + HF KV cache，作为「我们的 attention 替换是否忠实」的对照
        with torch.no_grad():
            y = model.generate(input_ids=x, max_new_tokens=max_new, do_sample=False,
                               eos_token_id=tok.eos_token_id,
                               pad_token_id=tok.eos_token_id)
        txt = tok.decode(y[0, Lx:].tolist(), skip_special_tokens=True).split("\n")[0]
        return {"len": Lx, "kind": kind, "depth": depth, "needle": needle,
                "pred": txt[:80], "em": bool(norm(needle) in norm(txt))}

    # 每个样本按实际长度重建状态；两段式相关配置必须原样带过去，否则会被重置成默认值
    install(model, AttnState.mode, AttnState.tau, Lx, AttnState.k_min, False,
            AttnState.qpool, AttnState.k_remote, AttnState.near_win,
            AttnState.two_stage, AttnState.mult, AttnState.densI)
    with torch.no_grad():
        out = model(input_ids=x, use_cache=False)
    nxt = int(out.logits[0, -1].argmax())
    eos = tok.eos_token_id
    gen = []
    with torch.no_grad():
        for step in range(max_new):
            if nxt == eos:
                break
            gen.append(nxt)
            if "\n" in tok.decode(gen[-2:]):
                break
            pos = Lx + step
            o = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=DEV),
                      position_ids=torch.tensor([[pos]], dtype=torch.long, device=DEV),
                      use_cache=False)
            nxt = int(o.logits[0, -1].argmax())
    txt = tok.decode(gen, skip_special_tokens=True).split("\n")[0]
    ok = norm(needle) in norm(txt)
    return {"len": Lx, "kind": kind, "depth": depth, "needle": needle,
            "pred": txt[:80], "em": bool(ok)}


# ---------------------------------------------------------------- 主流程
def load_tau(path, cfg, dens):
    a = np.load(os.path.join(path, f"tau_d{dens}.npy"))
    assert a.shape == (cfg.num_hidden_layers, cfg.num_attention_heads), a.shape
    return a.astype(np.float32)


def main(argv=None):
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL,
                    help="模型目录；支持 Qwen2 / Llama 家族（按 config.model_type 分派）")
    ap.add_argument("--mode", choices=["dense", "sparse", "native"], default="dense")
    ap.add_argument("--task", choices=["ttft", "attnbench", "niah"], default="ttft")
    ap.add_argument("--dens", default="010")
    ap.add_argument("--len", type=int, default=16384)
    ap.add_argument("--lens", default="")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tau-dir", default="/root/tau_calib")
    ap.add_argument("--qpool", default="pool", help="pool/qmax/hybrid/qcorner/token")
    ap.add_argument("--k-remote", type=int, default=0, help="远端配额（0=关闭）")
    ap.add_argument("--near-win", type=int, default=4)
    ap.add_argument("--time-attn", type=int, default=0)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--kinds", default="number,uuid,word")
    ap.add_argument("--hay", choices=["real", "synth"], default="real")
    ap.add_argument("--out", default="")
    ap.add_argument("--compose", default="")
    ap.add_argument("--two-stage", type=int, default=0,
                    help="1 = 两段式：kseg8 候选集 + BlockRerankSelect 精确重排")
    ap.add_argument("--mult", type=int, default=2, help="两段式候选倍率 kc = mult*k")
    args = ap.parse_args(argv)
    MODEL = args.model

    torch.npu.set_device(0)
    model, cfg = load_model(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)

    two_stage = bool(args.two_stage) and args.mode == "sparse"
    tau = (load_tau(args.tau_dir, cfg, args.dens)
           if args.mode == "sparse" and not two_stage else None)
    L = args.len
    bench = args.task == "attnbench"
    if args.mode != "native":
        install(model, args.mode, tau, L if args.task != "niah" else 0, 4, bench,
                args.qpool, args.k_remote, args.near_win, two_stage, args.mult,
                int(args.dens) * 100)
    mark(f"attn backend = {args.mode}, L={L}, dens={args.dens}, "
         f"qpool={args.qpool}, k_remote={args.k_remote}, "
         f"two_stage={two_stage}, mult={args.mult}")

    if args.task in ("ttft", "attnbench"):
        ids = torch.randint(0, 1000, (1, L), device=DEV)

        def fwd():
            with torch.no_grad():
                # 只取最后 token 的 logits：真实服务的 TTFT 口径，也避免 16K×151k 的 5GB logits
                return model(input_ids=ids, use_cache=False, logits_to_keep=1)

        for _ in range(args.warmup):
            out = fwd()
        torch.npu.synchronize()
        ts = []
        for _ in range(args.iters):
            torch.npu.synchronize()
            t = time.perf_counter()
            out = fwd()
            torch.npu.synchronize()
            ts.append((time.perf_counter() - t) * 1000.0)
        res = {"mode": args.mode, "task": args.task, "L": L, "iters": args.iters,
               "ttft_ms": [round(x, 1) for x in ts],
               "ttft_ms_med": round(float(np.median(ts)), 1),
               "npu_peak_GiB": round(torch.npu.max_memory_allocated(0) / 2**30, 1),
               "logits_sum": round(float(out.logits[0, -1, :256].float().sum()), 4)}
        if bench:
            att = np.array(AttnState.t_attn)
            sel = np.array(AttnState.t_sel)
            res["attn_ms_per_layer"] = [round(float(x), 2) for x in att]
            res["attn_ms_total"] = round(float(att.sum()), 1)
            res["attn_share_of_ttft"] = round(float(att.sum() / np.median(ts)), 4)
            if args.mode == "sparse":
                res["sel_ms_total"] = round(float(sel.sum()), 1)
                res["pfa_ms_total"] = round(float(att.sum() - sel.sum()), 1)
                if AttnState.two_stage:
                    res["rerank_ms_total"] = round(
                        float(np.array(AttnState.t_rerank).sum()), 1)
        if args.mode == "sparse":
            res["dens_per_head"] = [round(float(x), 4) for x in AttnState.dens.mean(0)]
            res["dens_global"] = round(float(AttnState.dens.mean()), 4)
        print(json.dumps(res, indent=1), flush=True)
    else:
        lens = [int(x) for x in args.lens.split(",")] if args.lens else [L]
        depths = [float(x) for x in args.depths.split(",")]
        kinds = args.kinds.split(",")
        rows = []
        for Lx in lens:
            for kind in kinds:
                for d in depths:
                    # 用确定性 seed：dense / sparse 必须跑同一批样本，python 的 hash() 每进程随机
                    sd = zlib.crc32(f"{Lx}|{kind}|{d}".encode()) & 0xFFFF
                    r = run_niah(model, tok, Lx, kind, d, seed=sd, hay=args.hay)
                    r["dens_global"] = round(float(AttnState.dens.mean()), 4) \
                        if args.mode == "sparse" else None
                    rows.append(r)
                    mark(f"niah L={Lx} {kind} d={d} em={r['em']} pred={r['pred'][:32]!r}")
        acc = {}
        for Lx in lens:
            sel = [r["em"] for r in rows if r["len"] == Lx]
            acc[str(Lx)] = round(float(np.mean(sel)), 4) if sel else None
        res = {"mode": args.mode, "task": "niah", "dens": args.dens,
               "acc_by_len": acc, "acc_all": round(float(np.mean([r["em"] for r in rows])), 4),
               "n": len(rows), "rows": rows}
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1), flush=True)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)
        mark(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
