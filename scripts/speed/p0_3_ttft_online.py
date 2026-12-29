#!/usr/bin/env python3
"""P0-3：在线 TTFT 直测 —— stage1(BSS) → 候选 → stage2(BRS) → SFA，同一次 prefill 内串行。

背景
    归档的 17.05 s TTFT 是「模型级实测 16.19 s + 实测选择开销 0.86 s」的**组合值**
    （选择开销按单算子 30.76 ms/层 静态叠加）。审稿意见 P0-3 要求去掉这一口径依赖。
    本脚本把三个自定义算子放进同一个进程、同一次 forward 内真实串行执行，
    TTFT 直接读墙钟，不再叠加任何静态系数。

三算子并行加载（ASCEND_CUSTOM_OPP_PATH 冒号分隔，见 p0_3_online.sh）
    .../install_bss/vendors/customize   BlockScoreSelect（stage1 打分+选择）
    .../install/vendors/customize       BlockRerankSelect（stage2 精确重排）
    .../install_sfa/vendors/customize   SparseFlashAttn（块稀疏注意力）

用法（容器内）
    python3 p0_3_ttft_online.py --arms both --L 16384 --dens 020 \
        --tau /root/tau_sweep/tau_d020.npy --iters 3 --warmup 1 \
        --out /root/p3/online_ttft_16384_d020.json
    python3 p0_3_ttft_online.py --arms online --L 16384 --dens 020 \
        --dense-json /root/p3/online_ttft_dense_16384.json     # 复用已测稠密臂
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
from p3_bss import BlockScoreSelect, find_lib  # noqa: E402
from p3_brs import BlockRerankSelect  # noqa: E402
from p3_sfa import SparseFlashAttn  # noqa: E402
from p3_ttft_sfa import run_ttft, row_stats  # noqa: E402

DEV = P.DEV
BLK = 128
NEG_BIG = -3.0e38


def mark(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_ids(L, seed):
    rs = np.random.RandomState(seed)
    return rs.randint(0, 1000, L).astype(np.int64)


def cand_from_score(score, densI, k_min, mult, group):
    """stage1 分数 → 候选块表 (Hq,nb,nb) fp16，全部在 device 上完成。

    与 numpy 版 cand_from_scores 同口径：每行预算 k_i = max(k_min, round(dens*(i+1)))，
    取 top-(mult*k_i) 为候选，再在 kv-head 组内取并集（只增不减，不改变预算）。
    用一次整行 sort 取逐行阈值，避免 nb×nh 次小 topk 的发射开销。
    """
    hq, nb, _ = score.shape
    dev = score.device
    i = torch.arange(nb, device=dev, dtype=torch.int64)
    k = ((densI * (i + 1) + 5000) // 10000).clamp_min(k_min)
    kc = torch.minimum(mult * k, i + 1).clamp_min(1)

    tri = torch.ones(nb, nb, device=dev, dtype=torch.bool).tril()
    neg = torch.finfo(score.dtype).min
    s = score.masked_fill(~tri, neg)
    s_sorted = torch.sort(s, dim=-1, descending=True).values
    # 取第 kc 大（0-indexed kc-1）为阈值，与 numpy argpartition[:kc] 同口径；
    # kc-1 <= nb-1 恒成立，杜绝越界。
    thr = s_sorted.gather(-1, (kc - 1).clamp_min(0).view(1, nb, 1).expand(hq, nb, 1))
    cand = ((s >= thr) & tri).to(torch.float16)

    hkv = hq // group
    cand = cand.view(hkv, group, nb, nb).amax(1, keepdim=True)
    return cand.expand(hkv, group, nb, nb).reshape(hq, nb, nb).contiguous()


class On:
    """在线路径状态（三算子句柄 + 逐层计时）。"""
    bss = None
    brs = None
    sfa = None
    tau = None          # (n_layers,Hq) fp16 on npu
    cfg = None          # int32[2] = (k_min, densI)
    sfa_mask = None
    sfa_cfg = None      # int32[1] = 0（按 keep）
    L = 0
    densI = 2000
    k_min = 4
    mult = 2
    valid = None
    dense_mask = None
    bench = False
    t_stage1 = None
    t_cand = None
    t_stage2 = None
    t_sfa = None
    dens = None
    check_layer = -1
    check_sparse = None
    check_ref = None


def attn_forward_online(self, hidden_states, attention_mask=None, position_ids=None,
                        past_key_value=None, output_attentions=False, use_cache=False,
                        cache_position=None, position_embeddings=None, **kw):
    st = On
    bsz, q_len, _ = hidden_states.size()
    hd = self.head_dim
    nh = self.config.num_attention_heads
    hkv = self.config.num_key_value_heads
    g = nh // hkv
    if q_len != st.L:
        raise RuntimeError(f"在线路径只支持 prefill q_len==L（{q_len} vs {st.L}）")

    q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = P._apply_rope(q, k, cos, sin)
    qh = q.contiguous()[0]          # (Hq,L,D)
    kh = k.contiguous()[0]          # (Hkv,L,D)
    vh = v.contiguous()[0]
    li = self._p3_idx

    if st.bench:
        torch.npu.synchronize()
        t0 = time.perf_counter()
    _keep1, score = st.bss(qh, kh, st.tau[li])          # stage1
    if st.bench:
        torch.npu.synchronize()
        st.t_stage1[li] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()

    cand = cand_from_score(score, st.densI, st.k_min, st.mult, g)
    if st.bench:
        torch.npu.synchronize()
        st.t_cand[li] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()

    keep2, _ = st.brs(qh, kh, cand, st.cfg)             # stage2
    if st.bench:
        torch.npu.synchronize()
        st.t_stage2[li] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()

    o = st.sfa(qh, kh, vh, keep2, st.sfa_mask, st.sfa_cfg)   # 稀疏 FA
    if st.bench:
        torch.npu.synchronize()
        st.t_sfa[li] = (time.perf_counter() - t0) * 1000.0

        keep_np = keep2.cpu().numpy()
        st.dens[li] = float((keep_np > 0.5)[:, st.valid].sum()) / float(st.valid.sum() * nh)

        if st.check_layer == li and st.check_sparse is None:
            q4 = q.transpose(1, 2).contiguous()
            k4 = k.transpose(1, 2).contiguous()
            v4 = v.transpose(1, 2).contiguous()
            od = P.pfa(q4, k4, v4, st.dense_mask, 1.0 / (hd ** 0.5), nh, hkv, st.L)
            ref = od[0].float().transpose(0, 1)
            st.check_sparse = row_stats(o, ref)
            st.check_ref = {"absmax": float(ref.abs().max()), "absmean": float(ref.abs().mean())}
            s = st.check_sparse
            mark(f"numeric check L{li}: maxrel={s['maxrel']:.3e} meanabs={s['meanabs']:.3e} "
                 f"p99={s['rowrel_p99']:.3e} gt5%={s['rowrel_gt5pct']:.3f}")
            del q4, k4, v4, od, ref

    out = o.transpose(0, 1).unsqueeze(0).reshape(bsz, q_len, -1)
    return self.o_proj(out), None


def install_online(model, L, densI, k_min, mult, tau_path, check_layer=-1):
    st = On
    nl = len(model.model.layers)
    st.L = L
    st.densI = densI
    st.k_min = k_min
    st.mult = mult
    st.valid = P.causal_valid(L)
    st.dense_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=DEV), diagonal=1)

    tau = np.asarray(np.load(tau_path), dtype=np.float16)
    if tau.ndim == 2 and tau.shape[0] == nl:
        pass
    elif tau.ndim == 1:
        tau = np.tile(tau[None, :], (nl, 1))
    else:
        raise RuntimeError(f"tau shape {tau.shape} 不支持（期望 ({nl},Hq) 或 (Hq,)）")
    st.tau = torch.from_numpy(np.ascontiguousarray(tau)).npu()

    st.cfg = torch.tensor([k_min, densI], dtype=torch.int32, device=DEV)
    r = torch.arange(BLK, device=DEV)
    st.sfa_mask = torch.where(r[:, None] >= r[None, :], 0.0, NEG_BIG).float().contiguous()
    st.sfa_cfg = torch.tensor([0], dtype=torch.int32, device=DEV)

    st.bss = BlockScoreSelect()
    st.brs = BlockRerankSelect(find_lib("aclnnBlockRerankSelectGetWorkspaceSize"))
    st.sfa = SparseFlashAttn(find_lib("aclnnSparseFlashAttnGetWorkspaceSize"))
    mark(f"ops: bss={st.bss.lib._name} brs={st.brs.lib._name} sfa={st.sfa.lib._name}")

    st.t_stage1 = [0.0] * nl
    st.t_cand = [0.0] * nl
    st.t_stage2 = [0.0] * nl
    st.t_sfa = [0.0] * nl
    st.dens = [0.0] * nl
    st.bench = False
    st.check_layer = check_layer
    st.check_sparse = None
    st.check_ref = None
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        a._p3_idx = i
        a.forward = attn_forward_online.__get__(a)


def run_dense_arm(model, ids, a):
    nl = len(model.model.layers)
    P.install(model, "dense", None, a.L, a.k_min, False, reuse_qkv_buf=True)
    ts, _ = run_ttft(model, ids, a.warmup, a.iters)
    P.AttnState.attn_bench = True
    run_ttft(model, ids, 0, 1)
    attn = [round(float(x), 2) for x in P.AttnState.t_attn]
    P.AttnState.attn_bench = False
    P.AttnState.reuse_qkv_buf = False
    P.AttnState.b_q4 = P.AttnState.b_k4 = P.AttnState.b_v4 = None
    P.AttnState.kv = [None] * nl
    mark(f"dense TTFT med={np.median(ts):.0f}ms runs={[round(x, 1) for x in ts]}")
    return {"ttft_dense_ms": round(float(np.median(ts)), 1),
            "ttft_dense_runs": [round(float(x), 1) for x in ts],
            "attn_dense_ms_total": round(float(np.sum(attn)), 1),
            "attn_dense_per_layer": attn,
            "attn_share_dense": round(float(np.sum(attn)) / float(np.median(ts)), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--arms", default="both", choices=["both", "dense", "online"])
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--dens", default="020")
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--tau", default="/root/tau_sweep/tau_d020.npy")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--check-layer", type=int, default=0)
    ap.add_argument("--dense-json", default="", help="复用已测稠密臂结果，省一次 4×prefill")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    P.MODEL = a.model
    torch.npu.set_device(0)
    densI = int(a.dens) * 100
    model, cfg = P.load_model(a.model)
    nl = len(model.model.layers)
    nh = cfg.num_attention_heads
    ids = build_ids(a.L, a.seed)
    mark(f"model={a.model} layers={nl} heads={nh} L={a.L} densI={densI}")

    res = {"L": a.L, "dens_arg": a.dens, "densI": densI, "k_min": a.k_min,
           "mult": a.mult, "n_layers": nl, "iters": a.iters, "warmup": a.warmup,
           "tau": a.tau, "seed": a.seed, "arms": a.arms}

    if a.arms in ("both", "dense"):
        res.update(run_dense_arm(model, ids, a))
    elif a.dense_json:
        d = json.load(open(a.dense_json, encoding="utf-8"))
        for k in ("ttft_dense_ms", "ttft_dense_runs", "attn_dense_ms_total",
                  "attn_dense_per_layer", "attn_share_dense"):
            if k in d:
                res[k] = d[k]
        mark(f"reuse dense arm from {a.dense_json}: {res.get('ttft_dense_ms')} ms")

    if a.arms in ("both", "online"):
        install_online(model, a.L, densI, a.k_min, a.mult, a.tau, a.check_layer)
        ts, out = run_ttft(model, ids, a.warmup, a.iters)
        On.bench = True
        run_ttft(model, ids, 0, 1)
        On.bench = False
        per = {"stage1": [round(x, 2) for x in On.t_stage1],
               "cand": [round(x, 2) for x in On.t_cand],
               "stage2": [round(x, 2) for x in On.t_stage2],
               "sfa": [round(x, 2) for x in On.t_sfa]}
        sums = {k: round(float(np.sum(v)), 1) for k, v in per.items()}
        ttft = float(np.median(ts))
        res.update({
            "ttft_online_ms": round(ttft, 1),
            "ttft_online_runs": [round(float(x), 1) for x in ts],
            "sel_ms_total": round(sums["stage1"] + sums["cand"] + sums["stage2"], 1),
            "sel_ms_per_layer": round((sums["stage1"] + sums["cand"] + sums["stage2"]) / nl, 2),
            "stage_ms_total": sums,
            "stage_ms_per_layer": {k: round(v / nl, 2) for k, v in sums.items()},
            "stage_per_layer": per,
            "dens_global_mean": round(float(np.mean(On.dens)), 4),
            "dens_per_layer": [round(x, 4) for x in On.dens],
            "numeric_check": {"layer": a.check_layer,
                              "sparse": On.check_sparse,
                              "ref": On.check_ref},
            "npu_peak_GiB": round(torch.npu.max_memory_allocated(0) / 2**30, 1),
            "logits_sum": round(float(out.logits[0, -1, :256].float().sum()), 4),
        })
        if "ttft_dense_ms" in res:
            res["speedup_online"] = round(res["ttft_dense_ms"] / ttft, 3)
            res["sel_share_online"] = round(res["sel_ms_total"] / ttft, 4)
        mark(f"online TTFT med={ttft:.0f}ms sel={res['sel_ms_total']:.0f}ms "
             f"dens={res['dens_global_mean']}")

    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("stage_per_layer", "dens_per_layer",
                                   "attn_dense_per_layer")}, indent=1, ensure_ascii=False),
          flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        mark(f"written {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
