#!/usr/bin/env python3
"""P2.2 附属：用真实 Qwen2.5-7B-Instruct 的 Q/K 标定离线 tau 表

背景
    合成 iid 数据没有块间强弱结构，r = s/max s 集中在 1 附近，任何 tau<0.9 都等价于
    稠密（EXP-20261109-09）。tau[28,28] 必须用真实模型的 Q/K 分布标定。

模式
    dump  : 加载模型，喂一段 L=16384 的真实文本，逐层逐 head 计算块分数并落盘
    merge : 只读 dump 产物，算分位数 tau 表、实测密度、护栏，写 tau_dXXX.npy + json + md

块分数与 12_P2.1_选型定稿.md 完全一致
    Quest 式 min-max 上界：qb[h,i,:] 与 KV 块逐通道 min/max 池化后做 max(q*lo, q*hi)
    再求和；Q/K 取 RoPE 之后的值（与 kernel 看到的张量一致）。

用法（容器内，已 source set_env.sh）
    python3 p2_tau_calib.py --mode dump --corpus docs --offset 0 --L 16384 --out /root/tau_docs0.npz
    python3 p2_tau_calib.py --mode merge --inputs a.npz,b.npz --out-dir /root/tau_calib
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import types

import numpy as np

DOC_ROOT = "/usr/local/Ascend"
CODE_FILES = [
    "/usr/lib/python3.10/inspect.py",
    "/usr/lib/python3.10/_pydecimal.py",
    "/usr/lib/python3.10/turtle.py",
    "/usr/local/lib/python3.10/dist-packages/transformers/modeling_utils.py",
    "/usr/local/lib/python3.10/dist-packages/transformers/trainer.py",
    "/usr/local/lib/python3.10/dist-packages/pyparsing/core.py",
    "/usr/local/lib/python3.10/dist-packages/regex/_regex_core.py",
    "/usr/lib/python3.10/pydoc_data/topics.py",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 语料

def _read(p):
    try:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


def build_text(kind, seed=1234):
    """真实文本语料：docs=Ascend 官方 markdown，code=Python 源码。"""
    if kind == "docs":
        files = []
        for root, _, names in os.walk(DOC_ROOT):
            for n in names:
                if n.endswith(".md"):
                    files.append(os.path.join(root, n))
        files.sort()
        rng = np.random.default_rng(seed)
        rng.shuffle(files)
    elif kind == "code":
        files = [p for p in CODE_FILES if os.path.exists(p)]
    else:
        raise ValueError(f"未知语料 {kind}")

    seen, chunks = set(), []
    for p in files:
        t = _read(p)
        if len(t) < 200:
            continue
        h = hashlib.md5(t.encode("utf-8", "ignore")).hexdigest()
        if h in seen:          # 同一 README 在多个模板目录里重复
            continue
        seen.add(h)
        chunks.append(t)
    text = "\n\n".join(chunks)
    log(f"corpus={kind} files={len(chunks)} chars={len(text)}")
    return text, [os.path.basename(p) for p in files]


def encode_window(tok, text, offset, L):
    """分块 tokenize，凑够 offset+L 个 token 即停（一次性喂 50 万字符会触发超长警告）。"""
    import torch
    need = offset + L
    ids, step = [], 32768
    for i in range(0, len(text), step):
        ids.extend(tok(text[i:i + step], add_special_tokens=False)["input_ids"])
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise RuntimeError(f"语料只有 {len(ids)} token，不够 offset={offset}+L={L}")
    return torch.tensor(ids[offset:offset + L], dtype=torch.long).unsqueeze(0)


# ---------------------------------------------------------------- 块分数

def causal_valid(L, B, Bq):
    nqb, nb = math.ceil(L / Bq), math.ceil(L / B)
    last_row = np.minimum((np.arange(nqb) + 1) * Bq, L) - 1
    return (np.arange(nb)[None, :] * B) <= last_row[:, None]


def diag_ids(L, B, Bq):
    out = []
    for i in range(math.ceil(L / Bq)):
        s, e = i * Bq, min((i + 1) * Bq, L) - 1
        out.append(list(range(s // B, e // B + 1)))
    return out


def block_scores_npu(q, k, B, Bq):
    """q:(1,Hq,L,D) k:(1,Hkv,L,D) fp16 -> (Hq,nqb,nb) fp32 CPU。"""
    import torch
    Hq, L, D = q.shape[1], q.shape[2], q.shape[3]
    Hkv = k.shape[1]
    nqb, nb = L // Bq, L // B
    qf = q[0].float()
    kf = k[0].float()
    qb = qf.view(Hq, nqb, Bq, D).mean(dim=2)          # (Hq,nqb,D)
    kb = kf.view(Hkv, nb, B, D)
    lo = kb.amin(dim=2)                               # (Hkv,nb,D)
    hi = kb.amax(dim=2)
    g = Hq // Hkv
    out = torch.empty(Hq, nqb, nb, dtype=torch.float32, device=q.device)
    for h in range(Hq):
        kg = h // g
        a = qb[h][:, None, :] * lo[kg][None, :, :]
        b = qb[h][:, None, :] * hi[kg][None, :, :]
        out[h] = torch.maximum(a, b).sum(dim=-1)
    del qf, kf, kb, lo, hi, a, b
    return out.cpu()


def patch_attention(model, L, B, Bq, store, qk_store=None, layers_sel=None):
    """把每层 attention 换成：投影 -> RoPE -> 记块分数 -> PFA 算输出。

    310P 上 npu_prompt_flash_attention 的因果语义：sparse_mode=1 + (L,L) 上三角
    bool 掩码（True=屏蔽），且必须显式传 num_key_value_heads（P2.2 实测）。
    """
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
            t0 = time.perf_counter()
            bsz, q_len, _ = hidden_states.shape
            Hq = getattr(self, "num_heads", cfg.num_attention_heads)
            Hkv = getattr(self, "num_key_value_heads", cfg.num_key_value_heads)
            hd = getattr(self, "head_dim", cfg.hidden_size // Hq)
            q = self.q_proj(hidden_states).view(bsz, q_len, Hq, hd).transpose(1, 2)
            k = self.k_proj(hidden_states).view(bsz, q_len, Hkv, hd).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, q_len, Hkv, hd).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            store[layer_idx] = block_scores_npu(q, k, B, Bq)
            if qk_store is not None and layer_idx in layers_sel:
                qk_store[layer_idx] = (q.detach(), k.detach())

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
            torch.npu.synchronize()
            if layer_idx < 3 or layer_idx == cfg.num_hidden_layers - 1:
                log(f"  layer {layer_idx}: {time.perf_counter() - t0:.2f}s")
            return self.o_proj(o), None
        return forward

    for i, layer in enumerate(model.model.layers):
        layer.self_attn.forward = types.MethodType(make(i), layer.self_attn)
    return len(model.model.layers)


# ---------------------------------------------------------------- dump

def load_model_manual(model_path, dev, dtype=None):
    """不经 from_pretrained：该版本 transformers 的 from_pretrained 依赖 accelerate
    （init_empty_weights / find_tied_parameters），容器里没有装。这里用 config +
    safetensors 分片直接加载，逐片 load_state_dict，CPU 峰值约 18 GiB。"""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_utils import no_init_weights

    dtype = dtype or torch.float16
    cfg = AutoConfig.from_pretrained(model_path)
    cfg._attn_implementation = "sdpa"

    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with no_init_weights():
            model = AutoModelForCausalLM.from_config(cfg)
    finally:
        torch.set_default_dtype(old)

    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = sorted(n for n in os.listdir(model_path) if n.endswith(".safetensors"))

    loaded = set()
    for sh in shards:
        sd = load_file(os.path.join(model_path, sh), device="cpu")
        model.load_state_dict(sd, strict=False)
        loaded.update(sd.keys())
        del sd
    expected = set(model.state_dict().keys())
    missing, unexpected = expected - loaded, loaded - expected
    log(f"manual load shards={len(shards)} missing={len(missing)} unexpected={len(unexpected)}")
    if any(k.endswith((".weight", ".bias")) for k in missing):
        raise RuntimeError(f"缺失权重: {sorted(missing)[:5]}")
    return model.eval()


def run_dump(args):
    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoTokenizer

    dev = torch.device(args.device)
    torch.npu.set_device(dev)
    log(f"device={dev} L={args.L} B={args.B} Bq={args.Bq} corpus={args.corpus} offset={args.offset}")

    tok = AutoTokenizer.from_pretrained(args.model)
    text, files = build_text(args.corpus, args.seed)
    ids = encode_window(tok, text, args.offset, args.L)
    log(f"tokens={tuple(ids.shape)} head={ids[0, :8].tolist()}")

    t0 = time.perf_counter()
    model = load_model_manual(args.model, dev)
    model = model.to(dev).eval()
    log(f"model loaded in {time.perf_counter() - t0:.1f}s "
        f"npu_alloc={torch.npu.memory_allocated(dev) / 2**30:.1f}GiB")

    n_layers = len(model.model.layers)
    store = {}
    patch_attention(model, args.L, args.B, args.Bq, store)

    t0 = time.perf_counter()
    with torch.no_grad():
        model.model(input_ids=ids.to(dev), use_cache=False, return_dict=True)
    torch.npu.synchronize()
    dt = time.perf_counter() - t0
    log(f"forward done in {dt:.1f}s npu_peak={torch.npu.max_memory_allocated(dev) / 2**30:.1f}GiB")

    # 末层 Q 有离群值，min-max 上界可到 1e5 量级，超 fp16 上限，必须按 fp32 落盘
    scores = np.stack([store[i].numpy() for i in range(n_layers)]).astype(np.float32)
    bad = [i for i in range(n_layers) if not np.isfinite(scores[i]).all()]
    if bad:
        raise RuntimeError(f"层 {bad} 的块分数出现 NaN/Inf")
    log(f"scores shape={scores.shape} min={float(scores.min()):.3f} max={float(scores.max()):.3f}")

    meta = {
        "model": args.model, "corpus": args.corpus, "offset": args.offset,
        "L": args.L, "B": args.B, "Bq": args.Bq, "seed": args.seed,
        "Hq": int(scores.shape[1]), "Hkv": int(model.config.num_key_value_heads),
        "D": int(model.config.hidden_size // model.config.num_attention_heads),
        "n_layers": n_layers, "n_tokens": int(ids.numel()),
        "files": files[:40], "forward_s": dt,
        "token_head": ids[0, :16].tolist(),
    }
    np.savez_compressed(args.out, scores=scores,
                        meta=np.array(json.dumps(meta, ensure_ascii=False)))
    log(f"saved {args.out}")

    del model
    torch.npu.empty_cache()
    return 0


# ---------------------------------------------------------------- diag

def _recall(S, mass, valid, d):
    """按打分 S 每行取 d 比例块，统计覆盖的真实注意力质量占比。"""
    out = []
    for i in range(S.shape[0]):
        cand = np.where(valid[i])[0]
        if cand.size == 0:
            continue
        kk = max(1, int(round(d * cand.size)))
        top = cand[np.argsort(-S[i, cand])[:kk]]
        out.append(float(mass[i, top].sum() / max(mass[i, cand].sum(), 1e-12)))
    return float(np.mean(out))


def run_diag(args):
    """2K 诊断：比较三种块打分对真实注意力质量的召回率。

    只看块打分的排序质量，不产出 tau 表。真实质量用全量 QK softmax 算（仅 2K 可行）。
    """
    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoTokenizer

    if args.L > 4096:
        raise RuntimeError("diag 需要全量 QK，L 上限 4096")

    dev = torch.device(args.device)
    torch.npu.set_device(dev)
    layers_sel = [int(x) for x in args.layers.split(",") if x.strip()]
    heads = [int(x) for x in args.heads.split(",") if x.strip()]
    log(f"diag L={args.L} B={args.B} Bq={args.Bq} layers={layers_sel} heads={heads}")

    tok = AutoTokenizer.from_pretrained(args.model)
    text, _ = build_text(args.corpus, args.seed)
    ids = encode_window(tok, text, args.offset, args.L)

    model = load_model_manual(args.model, dev).to(dev).eval()
    qk = {}
    patch_attention(model, args.L, args.B, args.Bq, {},
                    qk_store=qk, layers_sel=layers_sel)
    with torch.no_grad():
        model.model(input_ids=ids.to(dev), use_cache=False, return_dict=True)
    torch.npu.synchronize()
    log(f"forward done, captured layers={sorted(qk)}")

    L, B, Bq = args.L, args.B, args.Bq
    nqb, nb = L // Bq, L // B
    valid = causal_valid(L, B, Bq)
    diag = diag_ids(L, B, Bq)
    dens = [float(x) for x in args.diag_densities.split(",") if x.strip()]
    scale = (model.config.hidden_size // model.config.num_attention_heads) ** -0.5
    g = model.config.num_attention_heads // model.config.num_key_value_heads

    rows, raw = [], {}
    for l in layers_sel:
        q, k = qk[l]
        Hq = q.shape[1]
        sc_pool = block_scores_npu(q, k, B, Bq).numpy()          # (Hq,nqb,nb) fp32
        qf, kf = q[0].float(), k[0].float()
        for h in heads:
            qh, kh = qf[h], kf[h // g]
            logits = (qh @ kh.T) * scale
            idx = torch.arange(L, device=logits.device)
            logits = logits.masked_fill(idx[None, :] > idx[:, None], float("-inf"))
            P = torch.softmax(logits, -1)                        # (L,L) 因果注意力
            mass = (P.view(nqb, Bq, L).sum(1) / Bq)              # (nqb,L) 每 query 均值
            Mb = mass.view(nqb, nb, B).sum(-1).cpu().numpy()     # (nqb,nb)
            del P, logits, mass
            torch.npu.empty_cache()

            kb = kh.view(nb, B, kh.shape[-1])
            qb = qh.view(nqb, Bq, kh.shape[-1])
            S_mean = (qb.mean(1) @ kb.mean(1).T).cpu().numpy()
            lo, hi = kb.amin(1), kb.amax(1)
            tok_score = torch.maximum(qh[:, None, :] * lo[None],
                                      qh[:, None, :] * hi[None]).sum(-1)   # (L,nb)
            S_tok = tok_score.view(nqb, Bq, nb).max(1).values.cpu().numpy()
            del tok_score

            diag_only = np.full_like(Mb, -np.inf)
            for i, js in enumerate(diag):
                for j in js:
                    diag_only[i, j] = 1.0

            rec = {"layer": l, "head": h}
            for d in dens:
                rec[f"{d:.2f}"] = {
                    "pool_minmax": round(_recall(sc_pool[h], Mb, valid, d), 4),
                    "pool_mean": round(_recall(S_mean, Mb, valid, d), 4),
                    "token_minmax": round(_recall(S_tok, Mb, valid, d), 4),
                    "diag_only": round(_recall(diag_only, Mb, valid, d), 4),
                    "oracle": 1.0,
                }
            rows.append(rec)
            log(f"  layer {l} head {h}: " + " | ".join(
                f"d={d:.2f} " + "/".join(f"{rec[f'{d:.2f}'][k]:.3f}"
                                         for k in ("pool_minmax", "pool_mean", "token_minmax", "diag_only"))
                for d in dens))
            raw[f"mass_{l}_{h}"] = Mb.astype(np.float32)
            raw[f"pool_{l}_{h}"] = sc_pool[h].astype(np.float32)
            raw[f"mean_{l}_{h}"] = S_mean.astype(np.float32)
            raw[f"tok_{l}_{h}"] = S_tok.astype(np.float32)
            del qh, kh, kb, qb, lo, hi

    np.savez_compressed(args.out_raw, **raw)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"config": {"L": L, "B": B, "Bq": Bq, "layers": layers_sel,
                              "heads": heads, "densities": dens,
                              "metric": "block attention mass recall"},
                   "rows": rows}, f, indent=2)
    log(f"saved {args.out_json}")
    return 0


# ---------------------------------------------------------------- merge

def normalized_r(s, valid):
    """s:(nqb,nb) -> r:(nqb,nb)，行内归一化。

    rowmax > 0：r = s/rowmax（与原语义一致）；
    rowmax < 0：r = (s-rowmin)/(rowmax-rowmin)，与 kernel 的 thr = rowmin+tau*range 等价
                （|rowmax| 会被离群通道放大到 1e4~1e5，块间间隙相对它极小，不能拿它当尺度）；
    rowmax≈0：置 -inf，该行退化。
    """
    sm = np.where(valid, s, -np.inf)
    rowmax = sm.max(axis=-1, keepdims=True)
    rowmin = np.where(valid, s, np.inf).min(axis=-1, keepdims=True)
    pos = rowmax > 0
    neg = rowmax < 0
    rng = rowmax - rowmin
    ok = (pos | neg) & ~(neg & (rng <= 0))      # 负行 range==0：归一化无定义，按退化行处理
    scale = np.where(pos, rowmax, np.where(neg, rng, 1.0))
    r = np.where(np.isfinite(sm) & ok, np.where(pos, sm / scale, (sm - rowmin) / scale), -np.inf)
    return r, ok[..., 0]


def select(s, valid, diag, tau, k_min):
    sm = np.where(valid, s, -np.inf)
    rowmax = sm.max(axis=-1, keepdims=True)
    rowmin = np.where(valid, s, np.inf).min(axis=-1, keepdims=True)
    pos = rowmax > 0
    neg = rowmax < 0
    rng = rowmax - rowmin
    ok = pos | (neg & (rng > 0))
    thr_neg = np.where(rng > 1e-9, rowmin + tau * rng, -np.inf)
    thr = np.where(pos, tau * rowmax, np.where(neg, thr_neg, -np.inf))
    keep = np.where(np.isfinite(sm), sm >= thr, False) & valid
    keep |= (~ok).squeeze(-1)[:, None] & valid      # 退化行（rowmax≈0 或 range==0）：整行保留，保守不丢块
    for i, js in enumerate(diag):
        for j in js:
            if j < keep.shape[1]:
                keep[i, j] = True
    keep[:, 0] = True                            # sink 块恒保
    cnt = keep.sum(axis=-1)
    cand = valid.sum(axis=-1)
    need = cnt < np.minimum(k_min, cand)
    if need.any():
        topk = np.argsort(-np.where(valid, s, -np.inf), axis=-1)[..., :k_min]
        add = np.zeros_like(keep)
        np.put_along_axis(add, topk, True, axis=-1)
        keep |= add & need[..., None] & valid
    return keep, (pos | neg)[..., 0]


def density(keep, valid):
    sel = keep.sum(axis=-1)
    cand = valid.sum(axis=-1)
    row = sel / np.maximum(cand, 1)
    glob = float(sel.sum()) / max(int(cand.sum()), 1)
    return row, glob


def load_npz(p):
    z = np.load(p, allow_pickle=False)
    return z["scores"].astype(np.float32), json.loads(str(z["meta"]))


def run_merge(args):
    paths = [p.strip() for p in args.inputs.split(",") if p.strip()]
    packs = [(p, *load_npz(p)) for p in paths]
    for p, sc, meta in packs:
        log(f"load {p} corpus={meta['corpus']} offset={meta['offset']} shape={sc.shape}")

    L, B, Bq = packs[0][2]["L"], packs[0][2]["B"], packs[0][2]["Bq"]
    n_layers, Hq = packs[0][1].shape[0], packs[0][1].shape[1]
    valid = causal_valid(L, B, Bq)
    diag = diag_ids(L, B, Bq)
    densities = [float(x) for x in args.densities.split(",") if x.strip()]
    k_min = args.k_min

    calib = [(p, sc) for p, sc, m in packs if int(m["offset"]) == 0]
    held = [(p, sc) for p, sc, m in packs if int(m["offset"]) != 0]
    if not calib:
        raise RuntimeError("没有 offset=0 的标定语料")
    log(f"calib={[m['corpus'] for _, _, m in packs if int(m['offset']) == 0]} "
        f"heldout={[m['corpus'] for _, _, m in packs if int(m['offset']) != 0]}")

    out = {
        "config": {
            "L": L, "B": B, "Bq": Bq, "k_min": k_min, "densities": densities,
            "n_layers": n_layers, "Hq": Hq,
            "score": "minmax upper bound (query-block mean pooling)",
            "tau_def": "tau[l,h] = quantile_{1-density}(r); r = s/max_j s (max>0), "
                       "r = (s-rowmin)/(rowmax-rowmin) (max<0), 与 kernel "
                       "thr = rowmin + tau*(rowmax-rowmin) 等价",
        },
        "corpora": [{"path": p, "corpus": m["corpus"], "offset": m["offset"],
                     "n_tokens": m["n_tokens"], "files": m.get("files", [])}
                    for p, _, m in packs],
        "densities": {},
        "per_head": [],
    }

    per_density = {d: {"tau": np.zeros((n_layers, Hq), np.float32),
                       "row_mean": np.zeros((n_layers, Hq), np.float32),
                       "row_mean_held": np.zeros((n_layers, Hq), np.float32),
                       "glob": np.zeros((n_layers, Hq), np.float32),
                       "neg_frac": np.zeros((n_layers, Hq), np.float32),
                       "fallback": np.zeros((n_layers, Hq), bool)} for d in densities}

    for l in range(n_layers):
        for h in range(Hq):
            vals, negs = [], []
            for _, sc in calib:
                r, ok = normalized_r(sc[l, h], valid)
                vals.append(r[valid])
                negs.append(1.0 - float(ok.mean()))
            v = np.concatenate(vals)
            v = v[np.isfinite(v)]
            neg_frac = float(np.mean(negs))
            degenerate = v.size == 0     # 全行 rowmax≈0：归一化无定义，该 head 回退稠密

            rec = {"layer": l, "head": h, "neg_row_frac": neg_frac, "tau": {}, "density": {}}
            for d in densities:
                if degenerate:
                    tau, row_mean, globs = 0.0, 1.0, [1.0]
                    rows_h = []
                    fallback = True
                    per_density[d]["tau"][l, h] = tau
                    per_density[d]["row_mean"][l, h] = row_mean
                    per_density[d]["row_mean_held"][l, h] = float("nan")
                    per_density[d]["glob"][l, h] = 1.0
                    per_density[d]["neg_frac"][l, h] = neg_frac
                    per_density[d]["fallback"][l, h] = fallback
                    rec["tau"][f"{d:.2f}"] = 0.0
                    rec["density"][f"{d:.2f}"] = {
                        "row_mean_calib": 1.0, "row_mean_heldout": None,
                        "global_calib": 1.0, "fallback_dense": True,
                        "reason": "all rows have rowmax<=0"}
                    continue

                tau = float(np.quantile(v, 1.0 - d))
                rows, globs = [], []
                for _, sc in calib:
                    keep, _ = select(sc[l, h], valid, diag, tau, k_min)
                    row, g = density(keep, valid)
                    rows.append(float(row.mean()))
                    globs.append(g)
                rows_h = []
                for _, sc in held:
                    keep, _ = select(sc[l, h], valid, diag, tau, k_min)
                    row, _ = density(keep, valid)
                    rows_h.append(float(row.mean()))

                row_mean = float(np.mean(rows))
                glob_mean = float(np.mean(globs))
                row_mean_held = float(np.mean(rows_h)) if rows_h else float("nan")
                # 只用实测全局密度判护栏：tau 本身可以为负（r 整体偏负时阈值天然为负，
                # 但选择比例仍精确命中目标），不能拿 tau 的绝对值当"分布过平"的判据；
                # 负行已由 thr = rowmin + tau*(rowmax-rowmin) 正常处理，不再按 neg_frac 回退稠密
                fallback = bool(glob_mean > 2.0 * d + 0.05)

                per_density[d]["tau"][l, h] = tau
                per_density[d]["row_mean"][l, h] = row_mean
                per_density[d]["row_mean_held"][l, h] = row_mean_held
                per_density[d]["glob"][l, h] = float(np.mean(globs))
                per_density[d]["neg_frac"][l, h] = neg_frac
                per_density[d]["fallback"][l, h] = fallback

                rec["tau"][f"{d:.2f}"] = round(tau, 5)
                rec["density"][f"{d:.2f}"] = {
                    "row_mean_calib": round(row_mean, 4),
                    "row_mean_heldout": (None if not rows_h else round(row_mean_held, 4)),
                    "global_calib": round(glob_mean, 4),
                    "fallback_dense": fallback,
                }
            out["per_head"].append(rec)

    os.makedirs(args.out_dir, exist_ok=True)
    for d in densities:
        arr = per_density[d]
        key = f"{d:.2f}".replace(".", "")
        np.save(os.path.join(args.out_dir, f"tau_d{key}.npy"), arr["tau"].astype(np.float16))
        summary = {
            "target_density": d,
            "tau": arr["tau"].tolist(),
            "density_row_mean_calib": arr["row_mean"].tolist(),
            "density_row_mean_heldout": arr["row_mean_held"].tolist(),
            "density_global_calib": arr["glob"].tolist(),
            "neg_row_frac": arr["neg_frac"].tolist(),
            "fallback_dense": arr["fallback"].tolist(),
            "stats": {
                "tau_mean": float(arr["tau"].mean()),
                "tau_min": float(arr["tau"].min()),
                "tau_max": float(arr["tau"].max()),
                "density_row_mean": float(arr["row_mean"].mean()),
                "density_global": float(arr["glob"].mean()),
                "density_row_mean_heldout": (float(np.nanmean(arr["row_mean_held"]))
                                             if held else None),
                "density_row_min": float(arr["row_mean"].min()),
                "density_row_max": float(arr["row_mean"].max()),
                "fallback_dense_count": int(arr["fallback"].sum()),
                "neg_row_frac_max": float(arr["neg_frac"].max()),
                "per_layer_mean_tau": arr["tau"].mean(axis=1).tolist(),
            },
        }
        out["densities"][f"{d:.2f}"] = summary

    with open(os.path.join(args.out_dir, "tau_calib.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    write_summary(out, args.out_dir)
    log(f"merge done -> {args.out_dir}")
    print(json.dumps({k: v["stats"] for k, v in out["densities"].items()},
                     indent=2, ensure_ascii=False))
    return 0


def write_summary(out, out_dir):
    cfg = out["config"]
    lines = [
        "# tau 标定结果（真实 Qwen2.5-7B-Instruct Q/K）",
        "",
        f"- 序列长度 L={cfg['L']}，块大小 B=Bq={cfg['B']}，k_min={cfg['k_min']}",
        f"- 打分：{cfg['score']}",
        f"- 定义：{cfg['tau_def']}",
        "",
        "## 语料",
        "",
        "| 文件 | 语料 | offset | token 数 |",
        "|---|---|---|---|",
    ]
    for c in out["corpora"]:
        lines.append(f"| {os.path.basename(c['path'])} | {c['corpus']} | {c['offset']} | {c['n_tokens']} |")

    lines += ["", "## 各目标密度", "",
              "| 目标密度 | tau 均值 | tau 范围 | 全局密度（标定） | 行均值密度 | 留出行均值密度 | 回退稠密 head 数 |",
              "|---|---|---|---|---|---|---|"]
    for d, s in out["densities"].items():
        st = s["stats"]
        held = st["density_row_mean_heldout"]
        held_s = "n/a" if held is None else f"{held:.4f}"
        lines.append(
            f"| {d} | {st['tau_mean']:.4f} | [{st['tau_min']:.4f}, {st['tau_max']:.4f}] | "
            f"{st['density_global']:.4f} | {st['density_row_mean']:.4f} | {held_s} | "
            f"{st['fallback_dense_count']}/{cfg['n_layers'] * cfg['Hq']} |")

    lines += ["", "## 每层平均 tau", ""]
    for d, s in out["densities"].items():
        per = ", ".join(f"{x:.3f}" for x in s["stats"]["per_layer_mean_tau"])
        lines.append(f"- 密度 {d}：{per}")

    lines += [
        "",
        "## 护栏",
        "",
        "`fallback_dense` 判定：实测**全局**密度 > 2×目标密度+0.05。命中后该 (layer, head) 回退稠密。"
        "负行已由行内动态范围阈值（thr = rowmin + tau*(rowmax-rowmin)）正常处理，不再按 rowmax<=0 回退。",
        "",
        "全局密度 = 选中块总数 / 候选块总数，是 kernel 的真实成本口径；行均值密度会被早期行"
        "（候选块少、k_min 兜底占比高）放大，仅作参考。",
        "",
        "## 产物",
        "",
        f"- `tau_d010.npy` / `tau_d020.npy` / `tau_d030.npy`：fp16 `[{cfg['n_layers']},{cfg['Hq']}]`，kernel 直接消费",
        "- `tau_calib.json`：逐 (layer, head) 的 tau、实测密度、护栏标记",
    ]
    with open(os.path.join(out_dir, "tau_calib_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dump", "merge", "diag"], required=True)
    ap.add_argument("--model", default="/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--Bq", type=int, default=128)
    ap.add_argument("--k_min", type=int, default=4)
    ap.add_argument("--densities", default="0.10,0.20,0.30")
    ap.add_argument("--corpus", choices=["docs", "code"], default="docs")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="/root/tau_scores.npz")
    ap.add_argument("--inputs", default="")
    ap.add_argument("--out-dir", default="/root/tau_calib")
    ap.add_argument("--layers", default="0,4,9,13,18,22,27")
    ap.add_argument("--heads", default="0,3,7,10,14,17,21,24")
    ap.add_argument("--diag-densities", default="0.1,0.2,0.3")
    ap.add_argument("--out-json", default="/root/score_diag.json")
    ap.add_argument("--out-raw", default="/root/score_diag_raw.npz")
    args = ap.parse_args(argv)
    if args.mode == "dump":
        return run_dump(args)
    if args.mode == "diag":
        return run_diag(args)
    return run_merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
