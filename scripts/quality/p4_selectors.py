#!/usr/bin/env python3
"""块选择器适配层：把同类方法统一成 (q4,k4,v4,li,mod,st) -> keep[nh,nqb,nb] bool。

设计约束
  - 所有选择器共享同一个块粒度（BLK=128）与同一个 token 预算公式，保证同密度可比；
  - 恒保对角块与 sink 块（j=0），与 BlockScoreSelect / 两段式的强制块口径一致；
  - 只做「选块」，不做计算；选完之后统一交给 p3_model_run.sparse_pfa_selector。

方法口径
  quest   : 逐通道 q_max × K 块 [lo,hi] 上界，按预算取 top-k（Tang et al., 2024）
  infllm  : 每块取 nrep 个近质心代表 token，query 块末 nrow 行取 max（Xiao et al., 2024）
  moba    : 块均值点积 qbar·kbar，按预算取 top-k（Lu et al., 2025 的推理期选块规则）
  xattn   : 反对角线求和（stride 采样）作为块重要性（Xu et al., 2025）
  static  : 因果滑窗，窗口宽度按目标密度逐行确定（Longformer/BigBird 类）
  random  : 每行在合法块里随机取预算个（固定种子，可复现）
  oracle  : 末 nrow 个 query 行的真实注意力质量落到各 KV 块，按预算取 top-k（检索上界）

实现约定
  - 全部打分在 NPU 上按层批量完成，每层只回传一次 CPU（逐 head 回传会把选择开销抬到 1 s/层）；
  - 累加一律 fp32，但 Q/K 常驻 fp16，只在归约后的小张量上转 fp32，避免 16K 下 300MB 级临时分配；
  - 预算与强制块由 _budget_rows/_forced/_fill_topk_batch 决定，与 BlockScoreSelect 同口径；
  - 逐 head 的参考实现保留为 *_ref，用于 bench 对拍。

注意：oracle 只对「答案行」求真实注意力，同一 keep 套到所有 query 行；这是 NIAH 口径
下可负担的检索上界，不是逐行 oracle，引用时需注明。
"""
import math

import numpy as np
import torch

import p3_model_run as P


def _cfg(st, li):
    """当前层的目标密度（×1e4）。"""
    return st.densI if st.densI_layer is None else int(st.densI_layer[li])


def _budget_rows(densI, nqb, k_min):
    """与 BlockScoreSelect 逐位一致的预算公式：k_i = max(k_min, round(dens*(i+1)))。"""
    return np.maximum(k_min, (densI * (np.arange(nqb) + 1) + 5000) // 10000).astype(np.int64)


def _forced(L, nqb, nb):
    """对角块 + sink 块恒保（块级因果之外的部分由 valid 裁掉）。"""
    keep = np.zeros((nqb, nb), bool)
    for i, js in enumerate(P.diag_ids(L)):
        for j in js:
            if j < nb:
                keep[i, j] = True
    keep[:, 0] = True
    return keep


def _fill_topk_batch(s_all, valid, forced, k_rows):
    """(nh,nqb,nb) 分数 → 每行在 forced 之外补足到 k_rows[i] 个。

    向量化：一次 argsort 拿到行内名次，按名次阈值置位，避免逐 head/逐行 argpartition。
    """
    keep = np.broadcast_to(forced & valid, s_all.shape).copy()
    cand = valid & ~forced
    masked = np.where(cand[None], s_all, -np.inf)
    order = np.argsort(-masked, axis=2)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(s_all.shape[2], dtype=order.dtype)[None, None, :], 2)
    have = keep.sum(2)
    need = np.minimum(k_rows[None, :] - have, cand.sum(1)[None, :])
    need = np.maximum(need, 0)
    keep |= (rank < need[:, :, None]) & cand[None]
    return keep


def _blocks(q4, k4, st):
    """返回 (nh,L,D) 与 (hkv,L,D) 的 fp16 视图，以及 (nh,hkv,nqb,nb)。

    用 unflatten 把序列维拆成 (nqb,BQ)/(nb,BLK)，全程视图不复制；归约后再转 fp32。
    """
    L = st.L
    nh, hkv = q4.shape[2], k4.shape[2]
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    assert L % P.BQ == 0 and L % P.BLK == 0, f"L={L} 需整除 BQ/BLK"
    qf = q4[0, :L].permute(1, 0, 2)                  # (nh,L,D) fp16
    kf = k4[0, :L].permute(1, 0, 2)                  # (hkv,L,D) fp16
    return qf.unflatten(1, (nqb, P.BQ)), kf.unflatten(1, (nb, P.BLK)), nh, hkv, nqb, nb


# ---------------------------------------------------------------- quest
def quest(q4, k4, v4, li, mod, st):
    """Quest：逐通道 q_max 与 K 块 [lo,hi] 的上界，top-k 选块。"""
    L = st.L
    qb, kb, nh, hkv, nqb, nb = _blocks(q4, k4, st)
    g = nh // hkv
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    qmax = qb.amax(2).float()                                       # (nh,nqb,D)
    lo, hi = kb.amin(2).float(), kb.amax(2).float()                 # (hkv,nb,D)
    s_all = torch.empty(nh, nqb, nb, dtype=torch.float32, device=qb.device)
    for kvh in range(hkv):
        qm = qmax[kvh * g:(kvh + 1) * g][:, :, None, :]
        s_all[kvh * g:(kvh + 1) * g] = torch.maximum(
            qm * lo[kvh][None, None], qm * hi[kvh][None, None]).sum(-1)
    return _fill_topk_batch(s_all.cpu().numpy(), valid, forced, k_rows)


# ---------------------------------------------------------------- infllm
def infllm(q4, k4, v4, li, mod, st, nrep=4, nrow=8):
    """InfLLM：块内代表 token 打分，query 块末 nrow 行取 max。"""
    L = st.L
    qb, kb, nh, hkv, nqb, nb = _blocks(q4, k4, st)
    g = nh // hkv
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    last_row = np.minimum((np.arange(nqb) + 1) * P.BQ, L) - 1
    rid = []
    for i in range(nqb):
        r0 = max(0, int(last_row[i]) - nrow + 1)
        rr = list(range(r0, int(last_row[i]) + 1))
        rr += [int(last_row[i])] * (nrow - len(rr))
        rid.extend(rr)
    qsel = q4[0, rid].permute(1, 0, 2).float()                      # (nh,nqb*nrow,D)
    qsel = qsel.reshape(nh, nqb * nrow, -1)
    s_all = torch.empty(nh, nqb, nb, dtype=torch.float32, device=qb.device)
    for kvh in range(hkv):
        kfb = kb[kvh].float()                                       # (nb,BLK,D)
        mean = kfb.mean(1, keepdim=True)
        idx = torch.topk(-((kfb - mean) ** 2).sum(-1), nrep, dim=1).indices
        krep = torch.gather(kfb, 1, idx[..., None].expand(nb, nrep, kfb.shape[-1]))
        krep = krep.reshape(nb * nrep, -1)                          # (nb*nrep,D)
        qh = qsel[kvh * g:(kvh + 1) * g].reshape(g * nqb * nrow, -1)
        s_all[kvh * g:(kvh + 1) * g] = (qh @ krep.T).view(g, nqb, nrow, nb, nrep).amax(2).amax(-1)
    return _fill_topk_batch(s_all.cpu().numpy(), valid, forced, k_rows)


# ---------------------------------------------------------------- moba
def moba(q4, k4, v4, li, mod, st):
    """MoBA 推理期选块：qbar·kbar，top-k。"""
    L = st.L
    qb, kb, nh, hkv, nqb, nb = _blocks(q4, k4, st)
    g = nh // hkv
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    qbar = qb.sum(2, dtype=torch.float32) / P.BQ                     # (nh,nqb,D)
    kbar = kb.sum(2, dtype=torch.float32) / P.BLK                    # (hkv,nb,D)
    s_all = torch.empty(nh, nqb, nb, dtype=torch.float32, device=qb.device)
    for kvh in range(hkv):
        s_all[kvh * g:(kvh + 1) * g] = qbar[kvh * g:(kvh + 1) * g] @ kbar[kvh].T
    return _fill_topk_batch(s_all.cpu().numpy(), valid, forced, k_rows)


# ---------------------------------------------------------------- xattn
def xattn(q4, k4, v4, li, mod, st, stride=8):
    """XAttention：块内反对角线求和（stride 采样）。"""
    L = st.L
    qb, kb, nh, hkv, nqb, nb = _blocks(q4, k4, st)
    g = nh // hkv
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    s_all = torch.zeros(nh, nqb, nb, dtype=torch.float32, device=qb.device)
    for t in range(0, P.BLK, stride):
        qd = qb[:, :, t, :].float()                                  # (nh,nqb,D)
        kd = kb[:, :, P.BLK - 1 - t, :].float()                      # (hkv,nb,D)
        for kvh in range(hkv):
            s_all[kvh * g:(kvh + 1) * g] += qd[kvh * g:(kvh + 1) * g] @ kd[kvh].T
    return _fill_topk_batch(s_all.cpu().numpy(), valid, forced, k_rows)


# ---------------------------------------------------------------- static
def static(q4, k4, v4, li, mod, st):
    """Static：因果滑窗，窗口宽度按目标密度逐行确定，无内容依赖。"""
    L, nh = st.L, q4.shape[2]
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    valid = P.causal_valid(L)
    d = _cfg(st, li) / 1e4
    keep = np.zeros((nh, nqb, nb), bool)
    for i in range(nqb):
        w = max(1, int(round(d * (i + 1))))
        lo = max(0, i - w + 1)
        keep[:, i, lo:i + 1] = True
    keep[:, :, 0] = True
    return keep & valid[None]


# ---------------------------------------------------------------- sinks
def sinks(q4, k4, v4, li, mod, st):
    """Sinks-only：只保 sink 块与对角块，不选任何远端块（无检索能力，作平凡下界）。"""
    L, nh = st.L, q4.shape[2]
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    return np.broadcast_to(forced & valid, (nh, nqb, nb)).copy()


# ---------------------------------------------------------------- random
def random_sel(q4, k4, v4, li, mod, st, seed=0):
    """随机选块：固定种子，作为无信息下界。"""
    L, nh = st.L, q4.shape[2]
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    rng = np.random.default_rng(seed + li)
    # 随机分数复用同一套向量化填充：等价于每行无放回随机取 need 个
    s_all = rng.random((nh, nqb, nb)).astype(np.float32)
    return _fill_topk_batch(s_all, valid, forced, k_rows)


# ---------------------------------------------------------------- oracle
def oracle(q4, k4, v4, li, mod, st, nrow=8):
    """检索上界：末 nrow 个 query 行的真实注意力质量，按块求和后 top-k。

    同一 keep 套到所有 query 行；块级因果由 valid 裁剪。只衡量「答案行」的检索上界。
    """
    L = st.L
    qb, kb, nh, hkv, nqb, nb = _blocks(q4, k4, st)
    g = nh // hkv
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    rows = torch.arange(max(0, L - nrow), L, device=qb.device)
    q = q4[0, rows].permute(1, 0, 2).float()                        # (nh,nrow,D)
    s_all = torch.empty(nh, nqb, nb, dtype=torch.float32, device=qb.device)
    for kvh in range(hkv):
        kh = kb[kvh].reshape(L, -1).float()                          # (L,D)
        logits = (q[kvh * g:(kvh + 1) * g] @ kh.T) / math.sqrt(kh.shape[-1])
        logits = logits.masked_fill(_causal_mask(rows, L, logits.device), -1e30)
        mass = torch.softmax(logits, -1).sum(1)                      # (g,L)
        s = mass.view(g, nb, P.BLK).sum(-1)                          # (g,nb)
        s_all[kvh * g:(kvh + 1) * g] = s[:, None, :].expand(g, nqb, nb)
    return _fill_topk_batch(s_all.cpu().numpy(), valid, forced, k_rows)


def _causal_mask(rows, n, dev):
    """(nrow,n) bool：屏蔽 token 位置 > query 行。"""
    return torch.arange(n, device=dev)[None, :] > rows[:, None]


# ---------------------------------------------------------------- 参考实现（逐 head，仅用于对拍）
def _block_scores_all_heads(q4, k4, L, nh, hkv, variant):
    g = nh // hkv
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    out = np.empty((nh, nqb, nb), np.float32)
    for h in range(nh):
        out[h] = P.block_scores(q4[0, :, h, :], k4[0, :, h // g, :], L, (variant,))[variant]
    return out


def quest_ref(q4, k4, v4, li, mod, st):
    L, nh, hkv = st.L, mod.config.num_attention_heads, mod.config.num_key_value_heads
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    s_all = _block_scores_all_heads(q4, k4, L, nh, hkv, "qmax")
    return _fill_topk_batch(s_all, valid, forced, k_rows)


def infllm_ref(q4, k4, v4, li, mod, st, nrep=4, nrow=8):
    L, nh, hkv = st.L, mod.config.num_attention_heads, mod.config.num_key_value_heads
    g = nh // hkv
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    last_row = np.minimum((np.arange(nqb) + 1) * P.BQ, L) - 1
    rid = []
    for i in range(nqb):
        r0 = max(0, int(last_row[i]) - nrow + 1)
        rr = list(range(r0, int(last_row[i]) + 1))
        rr += [int(last_row[i])] * (nrow - len(rr))
        rid.extend(rr)
    s_all = np.empty((nh, nqb, nb), np.float32)
    for kvh in range(hkv):
        kfb = k4[0, :, kvh, :].float().view(nb, P.BLK, -1)
        mean = kfb.mean(1, keepdim=True)
        idx = torch.topk(-((kfb - mean) ** 2).sum(-1), nrep, dim=1).indices
        krep = torch.gather(kfb, 1, idx[..., None].expand(nb, nrep, kfb.shape[-1]))
        for h in range(kvh * g, (kvh + 1) * g):
            qsel = q4[0, rid, h, :].float().view(nqb, nrow, -1)
            sc = torch.einsum("ird,jpd->ijrp", qsel, krep).amax(3).amax(2)
            s_all[h] = sc.cpu().numpy()
    return _fill_topk_batch(s_all, valid, forced, k_rows)


def moba_ref(q4, k4, v4, li, mod, st):
    L, nh, hkv = st.L, mod.config.num_attention_heads, mod.config.num_key_value_heads
    g = nh // hkv
    nqb, nb = math.ceil(L / P.BQ), math.ceil(L / P.BLK)
    valid, forced = P.causal_valid(L), _forced(L, nqb, nb)
    k_rows = _budget_rows(_cfg(st, li), nqb, st.k_min)
    s_all = np.empty((nh, nqb, nb), np.float32)
    for kvh in range(hkv):
        kb = k4[0, :, kvh, :].float().view(nb, P.BLK, -1).mean(1)
        for h in range(kvh * g, (kvh + 1) * g):
            qb = q4[0, :, h, :].float().view(nqb, P.BQ, -1).mean(1)
            s_all[h] = (qb @ kb.T).cpu().numpy()
    return _fill_topk_batch(s_all, valid, forced, k_rows)


SELECTORS = {
    "quest": quest,
    "infllm": infllm,
    "moba": moba,
    "xattn": xattn,
    "static": static,
    "sinks": sinks,
    "random": random_sel,
    "oracle": oracle,
}
REFS = {"quest": quest_ref, "infllm": infllm_ref, "moba": moba_ref}


def make_selector(name, **kw):
    """返回 selector 回调；dense/twostage/single 走 p3_model_run 的原有路径，返回 None。"""
    if name in ("dense", "twostage", "single"):
        return None
    if name not in SELECTORS:
        raise SystemExit(f"unknown selector: {name}; choose from {sorted(SELECTORS)}")
    fn = SELECTORS[name]

    def _sel(q4, k4, v4, li, mod, st):
        return fn(q4, k4, v4, li, mod, st, **kw)

    return _sel
