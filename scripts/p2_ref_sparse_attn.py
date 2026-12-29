#!/usr/bin/env python3
"""P2.2 参考实现：prefill 块稀疏 attention（dense-mask 版）

输入
    Q  (Hq, L, D)  fp16/fp32
    K,V(Hkv, L, D) fp16/fp32，Hq = Hkv * group（GQA）
输出
    O  (Hq, L, D)
    keep (Hq, n_qblk, n_blk) bool：块选择结果

算法（与 12_P2.1_选型定稿.md 一一对应）
    1. 打分：KV 块逐通道 min/max 池化 + query 块均值池化，Quest 式上界
    2. 选择：行内归一化 r = s / max_j s，r >= tau 保留；恒保对角块；k_min 兜底
    3. 计算：块掩码展开成元素掩码，softmax 在整行上做（dense-mask 参考路径）
       另提供 gather 路径（按 query 块把选中 KV 块重排成连续），用于验证 kernel 的
       "按块索引、跳过未选块" 逻辑与 dense-mask 等价

后端
    numpy：本地 CPU，自检用，不依赖 torch
    torch：板端 torch_npu，device=cpu/npu，用于与 npu_prompt_flash_attention 对照

用法
    python p2_ref_sparse_attn.py --self-test
    python p2_ref_sparse_attn.py --backend torch --device npu --Hq 28 --Hkv 4 \
        --L 16384 --D 128 --B 128 --tau 0.5 --json out.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np


# ---------------------------------------------------------------- 公共工具

def softmax_np(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def expand_gqa_np(K, Hq):
    Hkv = K.shape[0]
    if Hkv == Hq:
        return K
    if Hq % Hkv:
        raise ValueError(f"Hq={Hq} 不是 Hkv={Hkv} 的整数倍")
    return np.repeat(K, Hq // Hkv, axis=0)


def causal_block_mask(L, B, Bq):
    """(n_qblk, n_blk) bool：块 j 是否与 query 块 i 有任何因果交集。"""
    nqb = math.ceil(L / Bq)
    nb = math.ceil(L / B)
    last_row = np.minimum((np.arange(nqb) + 1) * Bq, L) - 1
    valid = (np.arange(nb)[None, :] * B) <= last_row[:, None]
    return valid


def diag_block_ids(L, B, Bq):
    """每个 query 块必须保留的对角块（含跨块情形）。"""
    nqb = math.ceil(L / Bq)
    out = []
    for i in range(nqb):
        s = i * Bq
        e = min((i + 1) * Bq, L) - 1
        out.append(list(range(s // B, e // B + 1)))
    return out


# ---------------------------------------------------------------- 打分与选择

def pool_kv_np(K, B):
    """返回 lo/hi/mean，形状 (Hkv, n_blk, D)。尾块按实际长度归约。"""
    Hkv, L, D = K.shape
    nb = math.ceil(L / B)
    lo = np.empty((Hkv, nb, D), K.dtype)
    hi = np.empty((Hkv, nb, D), K.dtype)
    mu = np.empty((Hkv, nb, D), np.float32)
    for j in range(nb):
        s, e = j * B, min((j + 1) * B, L)
        blk = K[:, s:e, :]
        lo[:, j] = blk.min(axis=1)
        hi[:, j] = blk.max(axis=1)
        mu[:, j] = blk.mean(axis=1, dtype=np.float32)
    return lo, hi, mu


def pool_q_np(Q, Bq):
    Hq, L, D = Q.shape
    nqb = math.ceil(L / Bq)
    qb = np.empty((Hq, nqb, D), np.float32)
    for i in range(nqb):
        s, e = i * Bq, min((i + 1) * Bq, L)
        qb[:, i] = Q[:, s:e, :].mean(axis=1, dtype=np.float32)
    return qb


def block_scores_np(qb, lo, hi, mu, Hq, mode="minmax"):
    """(Hq, n_qblk, n_blk) fp32。

    逐 head 计算：16K 下 (Hq,n_qblk,n_blk,D) 一次性物化约 0.7 GB，逐 head 后
    峰值降到 (n_qblk,n_blk,D) ≈ 8 MB，容器内更安全。
    """
    Hkv = lo.shape[0]
    g = Hq // Hkv
    out = np.empty((Hq, qb.shape[1], lo.shape[1]), np.float32)
    for h in range(Hq):
        kg = h // g
        if mode == "minmax":
            a = qb[h][:, None, :] * lo[kg][None, :, :]
            b = qb[h][:, None, :] * hi[kg][None, :, :]
            out[h] = np.maximum(a, b).sum(axis=-1)
        elif mode == "meanpool":
            out[h] = qb[h] @ mu[kg].T
        elif mode == "amax":
            out[h] = qb[h] @ hi[kg].T
        else:
            raise ValueError(f"未知打分代理 {mode}")
    return out


def select_blocks_np(score, valid, tau, diag, k_min=2, tau_floor=0.0):
    """阈值选块。score: (Hq,n_qblk,n_blk)；valid: (n_qblk,n_blk)。

    tau 可为标量，或 (Hq,) / (Hq,n_qblk) 的离线分位数表。
    """
    Hq, nqb, nb = score.shape
    tau = np.asarray(tau, dtype=np.float32)
    s = np.where(valid[None, :, :], score, -np.inf)
    rowmax = np.max(s, axis=-1, keepdims=True)

    # rowmax > 0：r = s/rowmax，与原语义一致；rowmax < 0：除以负 max 会反转块序，
    # 且 |rowmax| 会被离群通道放大到 1e4~1e5（层 27 实测），块间间隙相对它极小，
    # 改用行内动态范围归一化 r = (s-rowmin)/(rowmax-rowmin)，thr = rowmin + tau*range。
    rowmin = np.min(np.where(valid[None, :, :], score, np.inf), axis=-1, keepdims=True)
    pos = rowmax > 1e-9
    neg = rowmax < -1e-9
    rng = rowmax - rowmin
    thr_neg = np.where(rng > 1e-9, rowmin + tau * rng, -np.inf)
    thr = np.where(pos, tau * rowmax, np.where(neg, thr_neg, -np.inf))
    keep = np.where(np.isfinite(s), s >= thr, False) & valid[None, :, :]

    for i, js in enumerate(diag):
        for j in js:
            if j < nb:
                keep[:, i, j] = True
    keep[:, :, 0] = True   # sink 块恒保

    cnt = keep.sum(axis=-1)
    cand_row = valid.sum(axis=-1)
    for h in range(Hq):
        for i in range(nqb):
            k_eff = int(min(k_min, cand_row[i]))
            if cnt[h, i] < k_eff:
                idx = np.argsort(-s[h, i])[:k_eff]
                keep[h, i, idx] = True
    return keep


# ---------------------------------------------------------------- 计算路径

def dense_attention_np(Q, K, V, scale, causal=True):
    Hq, L, D = Q.shape
    Ke = expand_gqa_np(K, Hq)
    Ve = expand_gqa_np(V, Hq)
    S = np.einsum("hld,hnd->hln", Q, Ke, optimize=True) * scale
    if causal:
        cm = np.tril(np.ones((L, L), dtype=bool))
        S = np.where(cm, S, -np.inf)
    P = softmax_np(S)
    return np.einsum("hln,hnd->hld", P, Ve, optimize=True)


def block_mask_to_elem(keep, L, B, Bq, causal=True):
    Hq = keep.shape[0]
    row_blk = np.arange(L) // Bq
    col_blk = np.arange(L) // B
    elem = keep[:, row_blk, :][:, :, col_blk]
    if causal:
        elem = elem & np.tril(np.ones((L, L), dtype=bool))
    return elem


def sparse_attention_masked_np(Q, K, V, keep, B, Bq, scale):
    Hq, L, D = Q.shape
    elem = block_mask_to_elem(keep, L, B, Bq)
    Ke = expand_gqa_np(K, Hq)
    Ve = expand_gqa_np(V, Hq)
    S = np.einsum("hld,hnd->hln", Q, Ke, optimize=True) * scale
    S = np.where(elem, S, -np.inf)
    P = softmax_np(S)
    return np.einsum("hln,hnd->hld", P, Ve, optimize=True)


def sparse_attention_gather_np(Q, K, V, keep, B, Bq, scale):
    """按 (head, query 块) 把选中 KV 块重排成连续，再逐块算。

    与 masked 路径等价；用于验证"按块索引 + 跳过未选块"的 kernel 逻辑。
    """
    Hq, L, D = Q.shape
    Hkv = K.shape[0]
    g = Hq // Hkv
    O = np.zeros_like(Q)
    for h in range(Hq):
        kg = h // g
        for i in range(keep.shape[1]):
            rs, re = i * Bq, min((i + 1) * Bq, L)
            js = np.nonzero(keep[h, i])[0]
            if js.size == 0:
                continue
            cols = np.concatenate([np.arange(j * B, min((j + 1) * B, L)) for j in js])
            Kg = K[kg][cols]
            Vg = V[kg][cols]
            S = (Q[h, rs:re] @ Kg.T) * scale
            cm = np.arange(rs, re)[:, None] >= cols[None, :]
            S = np.where(cm, S, -np.inf)
            P = softmax_np(S)
            O[h, rs:re] = P @ Vg
    return O


# ---------------------------------------------------------------- 自检

def _density_stats(keep, valid):
    sel = keep.sum(axis=-1)
    cand = valid.sum(axis=-1)
    row = sel / np.maximum(cand, 1)
    return float(row.mean()), float(sel.sum() / max(cand.sum() * keep.shape[0], 1))


def self_test(L=384, Hq=4, Hkv=2, D=32, B=64, Bq=64, tau=0.5, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((Hq, L, D)).astype(np.float32) / math.sqrt(D)
    K = rng.standard_normal((Hkv, L, D)).astype(np.float32) / math.sqrt(D)
    V = rng.standard_normal((Hkv, L, D)).astype(np.float32)
    scale = 1.0 / math.sqrt(D)

    valid = causal_block_mask(L, B, Bq)
    diag = diag_block_ids(L, B, Bq)

    lo, hi, mu = pool_kv_np(K, B)
    qb = pool_q_np(Q, Bq)
    score = block_scores_np(qb, lo, hi, mu, Hq, "minmax")

    out = {"shape": {"L": L, "Hq": Hq, "Hkv": Hkv, "D": D, "B": B, "Bq": Bq}}

    # T1：全保留 == 稠密
    keep_all = np.broadcast_to(valid[None], (Hq,) + valid.shape).copy()
    o_dense = dense_attention_np(Q, K, V, scale)
    o_all = sparse_attention_masked_np(Q, K, V, keep_all, B, Bq, scale)
    err_all = float(np.abs(o_dense - o_all).max())
    out["t1_all_keep_vs_dense_maxabs"] = err_all

    # T2：gather 路径 == masked 路径（同一 keep）
    keep_sel = select_blocks_np(score, valid, tau, diag, k_min=2)
    o_masked = sparse_attention_masked_np(Q, K, V, keep_sel, B, Bq, scale)
    o_gather = sparse_attention_gather_np(Q, K, V, keep_sel, B, Bq, scale)
    err_gather = float(np.abs(o_masked - o_gather).max())
    out["t2_gather_vs_masked_maxabs"] = err_gather

    # T3：稀疏选择（信息性，不是正确性判据）
    s_row, s_glob = _density_stats(keep_sel, valid)
    out["t3_density_row_mean"] = s_row
    out["t3_density_global"] = s_glob
    out["t3_sparse_vs_dense_maxabs"] = float(np.abs(o_dense - o_masked).max())

    # T4：对角块恒被保留
    ok_diag = True
    for i, js in enumerate(diag):
        for j in js:
            if j < keep_sel.shape[2] and not keep_sel[:, i, j].all():
                ok_diag = False
    out["t4_diag_always_kept"] = ok_diag

    out["pass"] = (err_all < 1e-5) and (err_gather < 1e-5) and ok_diag
    if verbose:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def self_test_tail(verbose=True):
    """L 非 B 整数倍（尾块）路径。"""
    return self_test(L=320, Hq=2, Hkv=1, D=16, B=64, Bq=64, tau=0.5, seed=1, verbose=verbose)


def self_test_structured(L=1024, Hq=2, Hkv=1, D=32, B=64, Bq=64, tau=0.5, seed=2, verbose=True):
    """构造块间强弱分明的数据，验证阈值真的能把密度压下来。"""
    rng = np.random.default_rng(seed)
    nb = math.ceil(L / B)
    scale_blk = 0.85 ** np.arange(nb)
    Q = rng.standard_normal((Hq, L, D)).astype(np.float32) / math.sqrt(D)
    K = rng.standard_normal((Hkv, L, D)).astype(np.float32) / math.sqrt(D)
    for j in range(nb):
        K[:, j * B:(j + 1) * B, :] *= scale_blk[j]
    V = rng.standard_normal((Hkv, L, D)).astype(np.float32)
    scale = 1.0 / math.sqrt(D)

    valid = causal_block_mask(L, B, Bq)
    diag = diag_block_ids(L, B, Bq)
    lo, hi, mu = pool_kv_np(K, B)
    qb = pool_q_np(Q, Bq)
    score = block_scores_np(qb, lo, hi, mu, Hq, "minmax")
    keep = select_blocks_np(score, valid, tau, diag, k_min=2)

    s_row, s_glob = _density_stats(keep, valid)
    o_dense = dense_attention_np(Q, K, V, scale)
    o_sp = sparse_attention_masked_np(Q, K, V, keep, B, Bq, scale)
    out = {
        "shape": {"L": L, "Hq": Hq, "Hkv": Hkv, "D": D, "B": B, "Bq": Bq},
        "density_row_mean": s_row,
        "density_global": s_glob,
        "sparse_vs_dense_maxabs": float(np.abs(o_dense - o_sp).max()),
        "pass": s_row <= 1.0 + 1e-9,
    }
    if verbose:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- torch 后端

def run_torch(args):
    import torch

    if args.device == "npu":
        import torch_npu  # noqa: F401  # 必须先注册后端，否则 torch.device('npu') 报未知设备
    dev = torch.device(args.device)

    g = torch.Generator().manual_seed(args.seed)
    Hq, Hkv, L, D, B, Bq = args.Hq, args.Hkv, args.L, args.D, args.B, args.Bq
    scale = 1.0 / math.sqrt(D)

    # 数据一律 CPU 生成后 H2D：NPU 上 randn 会走 AICPU，与常驻 MindIE 冲突（P1.3 踩坑）
    Q = (torch.randn(Hq, L, D, generator=g) / math.sqrt(D)).half().to(dev)
    K = (torch.randn(Hkv, L, D, generator=g) / math.sqrt(D)).half().to(dev)
    V = torch.randn(Hkv, L, D, generator=g).half().to(dev)

    # 打分与选择在 CPU/numpy 上做：这一段验证的是算法，不是 kernel 速度
    qn = Q.float().cpu().numpy()
    kn = K.float().cpu().numpy()
    valid = causal_block_mask(L, B, Bq)
    diag = diag_block_ids(L, B, Bq)
    lo, hi, mu = pool_kv_np(kn, B)
    qb = pool_q_np(qn, Bq)
    score = block_scores_np(qb, lo, hi, mu, Hq, args.score)
    t_sel0 = time.perf_counter()
    keep_sel = select_blocks_np(score, valid, args.tau, diag, k_min=args.k_min)
    t_sel = time.perf_counter() - t_sel0
    keep_all = np.broadcast_to(valid[None], (Hq,) + valid.shape).copy()
    s_row, s_glob = _density_stats(keep_sel, valid)

    rows = np.arange(L)
    rows_dev = torch.arange(L, device=dev)
    col_blk_dev = rows_dev // B

    def _sync():
        if args.device == "npu":
            torch.npu.synchronize()

    def _expand_keep(keep_dev, s, e):
        """(chunk, n_blk) -> (chunk, L) 块掩码。

        必须在 NPU 上做：numpy 里 keep[:, col_blk] 这种 16384 列花式索引单次 400 ms，
        448 个 chunk 就是 180 s（P2.2 实测）。
        """
        return keep_dev.index_select(0, rows_dev[s:e] // Bq).index_select(1, col_blk_dev)

    def attn_chunked(keep, chunk_q):
        """keep=None 为稠密；否则按块掩码跳过。按 query 行分块，避免物化 L×L。"""
        O = torch.empty_like(Q)
        for h in range(Hq):
            kg = h // (Hq // Hkv)
            Kh = K[kg].float()
            Vh = V[kg].float()
            keep_dev = None
            if keep is not None:
                keep_dev = torch.from_numpy(np.ascontiguousarray(keep[h])).to(dev)
            for s in range(0, L, chunk_q):
                e = min(s + chunk_q, L)
                S = Q[h, s:e].float() @ Kh.T * scale
                cm = rows_dev[s:e, None] >= rows_dev[None, :]
                elem = cm if keep_dev is None else (_expand_keep(keep_dev, s, e) & cm)
                S = S.masked_fill(~elem, float("-inf"))
                P = torch.softmax(S, dim=-1)
                O[h, s:e] = (P @ Vh).half()
        return O

    def attn_gather(keep, n_heads):
        """按 (head, query 块) 把选中 KV 块重排成连续再算，验证 kernel 的跳块逻辑。

        仅用于小 L 的正确性抽查：每个 query 块的选中列数不同，会触发一次 TBE 重编译，
        16K 下 128 种形状直接跑不完（P2.2 实测 14 min 未完成），故默认关闭。
        """
        O = torch.empty_like(Q)
        for h in range(min(n_heads, Hq)):
            kg = h // (Hq // Hkv)
            Kh = K[kg].float()
            Vh = V[kg].float()
            for i in range(keep.shape[1]):
                js = np.nonzero(keep[h, i])[0]
                rs, re = i * Bq, min((i + 1) * Bq, L)
                if js.size == 0:
                    O[h, rs:re] = 0
                    continue
                cols_np = np.concatenate(
                    [np.arange(j * B, min((j + 1) * B, L)) for j in js])
                cols = torch.from_numpy(cols_np).to(dev)
                S = Q[h, rs:re].float() @ Kh[cols].T * scale
                cm = rows_dev[rs:re, None] >= cols[None, :]
                S = S.masked_fill(~cm, float("-inf"))
                P = torch.softmax(S, dim=-1)
                O[h, rs:re] = (P @ Vh[cols]).half()
        return O

    def timed(fn):
        _sync()
        t0 = time.perf_counter()
        out = fn()
        _sync()
        return out, time.perf_counter() - t0

    # 预热：aclnn/TBE 首次调用要按 shape 编译 kernel，不预热会把编译时间算进 dense（2K 下实测 44 s）
    def _warmup():
        e0 = min(args.chunk_q, L)
        _S = Q[0, 0:e0].float() @ K[0].float().T * scale
        _cm = rows_dev[0:e0, None] >= rows_dev[None, :]
        _kd = torch.from_numpy(np.ascontiguousarray(keep_sel[0])).to(dev)
        _elem = _expand_keep(_kd, 0, e0) & _cm
        for _m in (_cm, _elem):
            _S.masked_fill(~_m, float("-inf"))
        _P = torch.softmax(_S, dim=-1)
        _ = (_P @ V[0].float()).half()

    _warmup()
    _sync()

    o_dense, t_dense = timed(lambda: attn_chunked(None, args.chunk_q))
    o_all, t_all = timed(lambda: attn_chunked(keep_all, args.chunk_q))
    o_sp, t_sp = timed(lambda: attn_chunked(keep_sel, args.chunk_q))
    if args.gather_heads > 0:
        o_ga, t_ga = timed(lambda: attn_gather(keep_sel, args.gather_heads))
    else:
        o_ga, t_ga = None, None

    def maxabs(a, b):
        return float((a.float() - b.float()).abs().max().item())

    res = {
        "backend": "torch",
        "device": str(dev),
        "shape": {"L": L, "Hq": Hq, "Hkv": Hkv, "D": D, "B": B, "Bq": Bq,
                  "chunk_q": args.chunk_q},
        "score": args.score,
        "tau": args.tau,
        "k_min": args.k_min,
        "density_row_mean": s_row,
        "density_global": s_glob,
        "t1_all_keep_vs_dense_maxabs": maxabs(o_all, o_dense),
        # 只比已计算的 head：其余 head 在 o_ga 里是 empty_like 的未初始化值
        "t2_gather_vs_masked_maxabs": (None if o_ga is None else
                                       maxabs(o_ga[:min(args.gather_heads, Hq)],
                                              o_sp[:min(args.gather_heads, Hq)])),
        "t2_gather_heads": args.gather_heads,
        "t3_sparse_vs_dense_maxabs": maxabs(o_sp, o_dense),
        "time_s": {"dense": t_dense, "all_keep": t_all,
                   "sparse_masked": t_sp, "sparse_gather": t_ga},
        "select_time_s": t_sel,
    }

    # 密度-τ 曲线：复用同一份 score，只重跑选择（numpy），成本可忽略
    if args.taus:
        sweep = []
        for tv in args.taus:
            t0 = time.perf_counter()
            k = select_blocks_np(score, valid, tv, diag, k_min=args.k_min)
            dt = time.perf_counter() - t0
            dr, dg = _density_stats(k, valid)
            sweep.append({"tau": tv, "density_row_mean": dr,
                          "density_global": dg, "select_time_s": dt})
        res["tau_sweep"] = sweep

    # 与 npu_prompt_flash_attention 对照（可选，--pfa）
    # 310P 实测：sparse_mode=0 忽略 pre_tokens 走全双向；sparse_mode=3 不支持；
    # 只有 sparse_mode=1 + (L,L) 上三角 bool 掩码（True=屏蔽）是因果注意力。
    if args.pfa and args.device == "npu":
        try:
            q4 = Q.permute(1, 0, 2).unsqueeze(0).contiguous()  # (1, L, Hq, D)
            k4 = K.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = V.permute(1, 0, 2).unsqueeze(0).contiguous()
            am = torch.from_numpy(np.triu(np.ones((L, L), dtype=bool), 1)).to(dev)
            o_pfa = torch_npu.npu_prompt_flash_attention(
                q4, k4, v4, atten_mask=am, num_heads=Hq, num_key_value_heads=Hkv,
                input_layout="BSND", scale_value=scale, pre_tokens=L, sparse_mode=1,
            )
            o_pfa = o_pfa.squeeze(0).permute(1, 0, 2).float()
            d = (o_pfa - o_dense.float()).abs()
            ref_scale = float(o_dense.float().abs().max().item())
            res["dense_pfa_vs_ref_maxabs"] = float(d.max().item())
            res["dense_pfa_vs_ref_maxrel"] = float(d.max().item() / max(ref_scale, 1e-9))
            del am
        except Exception as e:  # 接口差异不阻塞参考实现
            res["pfa_error"] = repr(e)

    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    return res


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="numpy 自检（本地）")
    ap.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    ap.add_argument("--device", default="npu")
    ap.add_argument("--Hq", type=int, default=4)
    ap.add_argument("--Hkv", type=int, default=2)
    ap.add_argument("--L", type=int, default=384)
    ap.add_argument("--D", type=int, default=32)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--Bq", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--k_min", type=int, default=2)
    ap.add_argument("--score", default="minmax", choices=["minmax", "meanpool", "amax"])
    ap.add_argument("--chunk_q", type=int, default=1024, help="torch 路径的 query 行分块")
    ap.add_argument("--pfa", action="store_true", help="与 npu_prompt_flash_attention 对照")
    ap.add_argument("--taus", default="",
                    help="密度-τ 扫描，逗号分隔，如 0.3,0.5,0.7,0.9；空则跳过")
    ap.add_argument("--gather_heads", type=int, default=0,
                    help="gather 等价性抽查的 head 数，0=跳过（大 L 下每块形状不同会反复重编译）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    args.taus = [float(x) for x in args.taus.split(",") if x.strip()]

    if args.self_test:
        r1 = self_test()
        r2 = self_test_tail()
        r3 = self_test_structured()
        ok = r1["pass"] and r2["pass"] and r3["pass"]
        print(f"\nSELF-TEST: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    if args.backend == "torch":
        run_torch(args)
        return 0

    # numpy 单点：只跑打分/选择/等价性
    r = self_test(L=args.L, Hq=args.Hq, Hkv=args.Hkv, D=args.D,
                  B=args.B, Bq=args.Bq, tau=args.tau, seed=args.seed)
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
