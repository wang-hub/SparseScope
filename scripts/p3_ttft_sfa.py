#!/usr/bin/env python3
"""C″：TTFT 稀疏侧的 in-model 实测（只装 SFA，块表离线预生成）

为什么分两个进程
    BlockRerankSelect 与 SparseFlashAttn 不能装进同一 custom OPP 目录（会互相覆盖），
    而块表必须由 BRS 精确重排产生、SFA 又要消费它，故拆成两段：
      --stage keep  (BRS 安装态)：dense prefill + 逐层 kseg8 候选 + BRS 重排 -> keep_layerXX.bin
      --stage ttft  (SFA 安装态)：同一进程内先测 dense TTFT，再换 SFA 读表测 TTFT

selection 成本不进模型路径，按 kernel 实测叠加（EXP-20261119-02）：
    BlockScoreSelect 11.0 ms/层 + BlockRerankSelect 19.76 ms/层 = 30.76 ms/层

用法（容器内，已 source set_env.sh）
    python3 p3_ttft_sfa.py --stage keep --L 16384 --dens 020 --keep-dir /root/p3/ttft_sfa
    python3 p3_ttft_sfa.py --stage ttft --L 16384 --keep-dir /root/p3/ttft_sfa \
        --iters 3 --warmup 1 --out /root/p3/ttft_sfa/ttft_sfa.json
"""
from __future__ import annotations

import argparse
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
SEL_SELECT_MS = 11.0        # BlockScoreSelect（EXP-20261110-05）
SEL_RERANK_MS = 19.76       # BlockRerankSelect 16K 跨块流水版（EXP-20261119-02）
NEG_BIG = -3.0e38


def mark(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_ids(L, seed):
    rs = np.random.RandomState(seed)
    return rs.randint(0, 1000, L).astype(np.int64)


def ids_path(keep_dir):
    return os.path.join(keep_dir, "ids.bin")


def keep_path(keep_dir, li):
    return os.path.join(keep_dir, f"keep_layer{li:02d}.bin")


def get_ids(keep_dir, L, seed):
    p = ids_path(keep_dir)
    if os.path.isfile(p):
        a = np.fromfile(p, np.int64)
        if a.size == L:
            return a
        raise RuntimeError(f"{p} 长度 {a.size} != L={L}")
    return build_ids(L, seed)


# ---------------------------------------------------------------- stage keep
def stage_keep(a):
    from p3_brs import BlockRerankSelect

    model, cfg = P.load_model(P.MODEL)
    nl = len(model.model.layers)
    nh = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    g = nh // hkv
    L = a.L
    nb = (L + BLK - 1) // BLK
    dI = int(a.dens) * 100

    os.makedirs(a.keep_dir, exist_ok=True)
    ids = build_ids(L, a.seed)
    ids.tofile(ids_path(a.keep_dir))
    x = torch.tensor([ids], dtype=torch.long, device=DEV)

    P.install(model, "dense", None, L, a.k_min, False)
    valid = P.causal_valid(L)
    brs = BlockRerankSelect()
    rows = []

    def hook(li, q4, k4):
        t0 = time.perf_counter()
        qT = q4[0].transpose(0, 1).contiguous()      # (nh,L,D)
        kT = k4[0].transpose(0, 1).contiguous()      # (hkv,L,D)
        s_all = np.empty((nh, nb, nb), np.float32)
        for h in range(nh):
            s_all[h] = P.block_scores(qT[h], kT[h // g], L, (a.qpool,))[a.qpool]
        cand = P.cand_from_scores(s_all, dI, a.k_min, a.mult, g)
        cfg_t = torch.tensor([a.k_min, dI], dtype=torch.int32, device=DEV)
        keep, _ = brs(qT, kT, torch.from_numpy(cand).npu(), cfg_t)
        torch.npu.synchronize()
        keep_np = keep.cpu().numpy()
        keep_np.tofile(keep_path(a.keep_dir, li))
        den = float((keep_np > 0.5)[:, valid].sum()) / float(valid.sum() * nh)
        rows.append({"layer": li, "dens_global": round(den, 4),
                     "ms": round((time.perf_counter() - t0) * 1000.0, 1)})
        mark(f"keep L{li:02d} dens={den:.4f} {rows[-1]['ms']:.0f}ms")
        del qT, kT, cand, keep, keep_np

    P.AttnState.keep_hook = hook
    with torch.no_grad():
        model(input_ids=x, use_cache=False, logits_to_keep=1)
    P.AttnState.keep_hook = None

    res = {"stage": "keep", "L": L, "densI": dI, "k_min": a.k_min, "mult": a.mult,
           "qpool": a.qpool, "seed": a.seed, "layers": rows,
           "dens_global_mean": round(float(np.mean([r["dens_global"] for r in rows])), 4),
           "keep_dir": a.keep_dir}
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    return res


# ---------------------------------------------------------------- stage ttft
def row_stats(o, ref):
    """逐 query 行统计相对误差分布：全局 maxrel 会被少数大 logit 行主导，
    p50/p99 与病态行占比才是可比的数值指标。

    统计在 CPU 上做：dav_m200 对 amax(dim=(0,2)) 这种非末维归约会走 ReduceMax
    的 TBE 编译路径并失败（EB3000），搬到 CPU 只多一次 235 MB 拷贝。
    """
    d = (o.float() - ref).abs().cpu()
    rf = ref.abs().cpu()
    rel = (d.amax(dim=(0, 2)) / rf.amax(dim=(0, 2)).clamp_min(1e-6)).numpy()
    p50, p99 = np.percentile(rel, [50, 99])
    return {"maxrel": float(d.max() / rf.max()),
            "meanabs": float(d.mean()),
            "rel_mean": float(d.mean() / rf.mean()),
            "rowrel_p50": float(p50), "rowrel_p99": float(p99),
            "rowrel_gt5pct": float((rel > 0.05).mean())}


def attn_forward_sfa(self, hidden_states, attention_mask=None, position_ids=None,
                     past_key_value=None, output_attentions=False, use_cache=False,
                     cache_position=None, position_embeddings=None, **kw):
    st = P.AttnState
    bsz, q_len, _ = hidden_states.size()
    hd = self.head_dim
    nh = self.config.num_attention_heads
    hkv = self.config.num_key_value_heads
    if q_len != st.L:
        raise RuntimeError(f"SFA 路径只支持 prefill q_len==L（{q_len} vs {st.L}）")

    q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = P._apply_rope(q, k, cos, sin)      # 按家族分派（Llama-3.x rope_scaling）
    # SFA 吃 (Hq,L,D) 连续布局：与稠密 PFA 的 BSND 回排是同一次拷贝，不额外增加搬运
    qh = q.contiguous()[0]
    kh = k.contiguous()[0]
    vh = v.contiguous()[0]
    li = self._p3_idx

    if st.attn_bench:
        torch.npu.synchronize()
        t0 = time.perf_counter()
    o = st.sfa(qh, kh, vh, st.keep[li], st.sfa_mask, st.sfa_cfg)
    if st.attn_bench:
        torch.npu.synchronize()
        st.t_attn[li] = (time.perf_counter() - t0) * 1000.0

    if st.attn_bench and st.check_layer == li and st.check_sparse is None:
        q4 = q.transpose(1, 2).contiguous()
        k4 = k.transpose(1, 2).contiguous()
        v4 = v.transpose(1, 2).contiguous()
        od = P.pfa(q4, k4, v4, st.dense_mask, 1.0 / (hd ** 0.5), nh, hkv, st.L)
        ref = od[0].float().transpose(0, 1)      # (L,nh,D) -> (nh,L,D)
        st.check_sparse = row_stats(o, ref)
        # cfg=1 走稠密因果（忽略 keep）：把 kernel 数值误差与稀疏近似误差分开
        o_d = st.sfa(qh, kh, vh, st.keep[li], st.sfa_mask, st.sfa_cfg_dense)
        st.check_dense = row_stats(o_d, ref)
        st.check_ref = {"absmax": float(ref.abs().max()), "absmean": float(ref.abs().mean())}
        s, d_ = st.check_sparse, st.check_dense
        mark(f"numeric check L{li}: sparse maxrel={s['maxrel']:.3e} meanabs={s['meanabs']:.3e} "
             f"p99={s['rowrel_p99']:.3e} gt5%={s['rowrel_gt5pct']:.3f} | "
             f"dense-cfg maxrel={d_['maxrel']:.3e} meanabs={d_['meanabs']:.3e} "
             f"p99={d_['rowrel_p99']:.3e} gt5%={d_['rowrel_gt5pct']:.3f}")
        del q4, k4, v4, od, ref, o_d

    out = o.transpose(0, 1).unsqueeze(0).reshape(bsz, q_len, -1)
    return self.o_proj(out), None


def install_sfa(model, keeps, L, attn_bench=False, check_layer=-1):
    from p3_sfa import SparseFlashAttn

    st = P.AttnState
    st.L = L
    st.valid = P.causal_valid(L)
    st.dense_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=DEV), diagonal=1)
    st.keep = keeps
    st.sfa = SparseFlashAttn()
    r = torch.arange(BLK, device=DEV)
    st.sfa_mask = torch.where(r[:, None] >= r[None, :], 0.0, NEG_BIG).float().contiguous()
    st.sfa_cfg = torch.tensor([0], dtype=torch.int32, device=DEV)
    st.sfa_cfg_dense = torch.tensor([1], dtype=torch.int32, device=DEV)
    st.t_attn = [0.0] * len(keeps)
    st.attn_bench = attn_bench
    st.check_layer = check_layer
    st.check_sparse = None
    st.check_dense = None
    st.check_ref = None
    st.keep_hook = None
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        a._p3_idx = i
        a.forward = attn_forward_sfa.__get__(a)


def run_ttft(model, ids, warmup, iters):
    x = torch.tensor([ids], dtype=torch.long, device=DEV)

    def fwd():
        with torch.no_grad():
            return model(input_ids=x, use_cache=False, logits_to_keep=1)

    for _ in range(warmup):
        fwd()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        torch.npu.synchronize()
        t = time.perf_counter()
        out = fwd()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t) * 1000.0)
    return ts, out


def stage_ttft(a):
    model, cfg = P.load_model(P.MODEL)
    nl = len(model.model.layers)
    nh = cfg.num_attention_heads
    L = a.L
    nb = (L + BLK - 1) // BLK
    ids = get_ids(a.keep_dir, L, a.seed)

    # ---- 臂 1：稠密 PFA（与归档 26.05 s 同一代码路径）
    # 复用预分配 QKV 缓冲：逐层 contiguous 会让 14B 形状每层新分配 235 MB，叠加
    # st.kv 驻留的 48 层 K/V（3.2 GB），把恒定 744 ms/层的 PFA 拖成三档抖动。
    P.install(model, "dense", None, L, a.k_min, False, reuse_qkv_buf=True)
    dense_ts, _ = run_ttft(model, ids, a.warmup, a.iters)   # warmup 吸收首次编译
    P.AttnState.attn_bench = True
    run_ttft(model, ids, 0, 1)
    attn_dense = [round(float(v), 2) for v in P.AttnState.t_attn]
    P.AttnState.attn_bench = False
    P.AttnState.reuse_qkv_buf = False
    P.AttnState.b_q4 = P.AttnState.b_k4 = P.AttnState.b_v4 = None
    P.AttnState.kv = [None] * nl      # 释放稠密臂驻留的 K/V
    mark(f"dense TTFT med={np.median(dense_ts):.0f}ms "
         f"runs={[round(x, 1) for x in dense_ts]}")
    if a.arms == "dense":
        print(json.dumps({"arms": "dense", "L": L, "n_layers": nl,
                          "ttft_dense_runs": [round(x, 1) for x in dense_ts],
                          "attn_dense_per_layer": attn_dense,
                          "attn_dense_ms_total": round(float(np.sum(attn_dense)), 1),
                          "npu_peak_GiB": round(torch.npu.max_memory_allocated(0) / 2**30, 1)},
                         indent=1), flush=True)
        if a.out:
            json.dump({"arms": "dense", "ttft_dense_runs": [round(x, 1) for x in dense_ts],
                       "attn_dense_per_layer": attn_dense},
                      open(a.out, "w", encoding="utf-8"), indent=1)
        return {"arms": "dense", "ttft_dense_runs": dense_ts}

    # ---- 臂 2：SFA 读表
    keeps = []
    for li in range(nl):
        p = keep_path(a.keep_dir, li)
        arr = np.fromfile(p, np.float16).reshape(nh, nb, nb)
        keeps.append(torch.from_numpy(arr).npu())
    valid = P.causal_valid(L)
    dens = [round(float((k.cpu().numpy() > 0.5)[:, valid].sum()) / float(valid.sum() * nh), 4)
            for k in keeps]

    install_sfa(model, keeps, L, attn_bench=False)
    sfa_ts, out = run_ttft(model, ids, a.warmup, a.iters)
    P.AttnState.attn_bench = True
    P.AttnState.check_layer = a.check_layer
    run_ttft(model, ids, 0, 1)
    attn_sfa = [round(float(v), 2) for v in P.AttnState.t_attn]
    check = {"layer": a.check_layer,
             "sparse": P.AttnState.check_sparse,
             "dense_cfg": P.AttnState.check_dense,
             "ref": P.AttnState.check_ref}
    P.AttnState.attn_bench = False
    mark(f"sfa TTFT med={np.median(sfa_ts):.0f}ms")

    ttft_dense = float(np.median(dense_ts))
    ttft_sfa = float(np.median(sfa_ts))
    sum_dense = float(np.sum(attn_dense))
    sum_sfa = float(np.sum(attn_sfa))
    sel_total = (SEL_SELECT_MS + SEL_RERANK_MS) * nl
    ttft_full = ttft_sfa + sel_total          # 选择段在 attention 之前，串行叠加
    res = {
        "L": L, "n_layers": nl, "iters": a.iters, "warmup": a.warmup,
        "densI": int(a.dens) * 100, "dens_global_mean": round(float(np.mean(dens)), 4),
        "dens_per_layer": dens,
        "ttft_dense_ms": round(ttft_dense, 1),
        "ttft_sfa_ms": round(ttft_sfa, 1),
        "ttft_sfa_plus_sel_ms": round(ttft_full, 1),
        "speedup_model_only": round(ttft_dense / ttft_sfa, 3),
        "speedup_with_selection": round(ttft_dense / ttft_full, 3),
        "attn_dense_ms_total": round(sum_dense, 1),
        "attn_sfa_ms_total": round(sum_sfa, 1),
        "attn_sfa_ms_per_layer": round(sum_sfa / nl, 2),
        "attn_share_dense": round(sum_dense / ttft_dense, 4),
        "attn_share_sfa": round(sum_sfa / ttft_sfa, 4),
        "sel_ms_total": round(sel_total, 1),
        "sel_ms_per_layer": SEL_SELECT_MS + SEL_RERANK_MS,
        "rest_dense_ms": round(ttft_dense - sum_dense, 1),
        "rest_sfa_ms": round(ttft_sfa - sum_sfa, 1),
        "ttft_dense_runs": [round(x, 1) for x in dense_ts],
        "ttft_sfa_runs": [round(x, 1) for x in sfa_ts],
        "attn_dense_per_layer": attn_dense,
        "attn_sfa_per_layer": attn_sfa,
        "numeric_check": check,
        "npu_peak_GiB": round(torch.npu.max_memory_allocated(0) / 2**30, 1),
        "logits_sum": round(float(out.logits[0, -1, :256].float().sum()), 4),
    }
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("dens_per_layer", "attn_dense_per_layer",
                                   "attn_sfa_per_layer")}, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
        mark(f"written {a.out}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["keep", "ttft"], required=True)
    ap.add_argument("--model", default=P.MODEL,
                    help="模型目录；支持 Qwen2 / Llama 家族（按 config.model_type 分派）")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--dens", default="020", help="两段式目标密度（×100 后作为 densI）")
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--qpool", default="kseg8")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--keep-dir", default="/root/p3/ttft_sfa")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--check-layer", type=int, default=0)
    ap.add_argument("--arms", default="both", choices=["both", "dense"],
                    help="只跑稠密臂用于抖动诊断（keep 表必须已存在）")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    P.MODEL = a.model
    torch.npu.set_device(0)
    (stage_keep if a.stage == "keep" else stage_ttft)(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
