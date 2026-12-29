#!/usr/bin/env python3
"""P3 decode 静态 keep 复用可行性：prefill 选出的块表，在 decode 各步还成立吗？

为什么必须先回答这个
    decode 单步的精确 QK 等价于把整份 KV 读一遍，和稠密 attention 的访存完全一样。
    因此「每步重新选块」不可能带来加速；唯一的加速路径是把 prefill 的块表**静态复用**，
    decode 只读被选中的块。静态复用的前提是：prefill 的选块在后续 decode 步里仍然覆盖
    该 head 的真实注意力质量。

口径
    对每个 decode 步 t、每层 l、每 head h：
      static_recall : 真实 softmax 质量落在 prefill keep 块内的比例
      win_recall    : 同上，但 keep 再并上「最近 win 个块」（滑动窗口兜底）
      oracle_recall : 同预算 top-k 按真实质量选块的上限（任何选择器的天花板）
      jacc          : prefill keep 与「真实质量 top-k」的 Jaccard
      needle_*      : needle 块的 keep 命中与质量排名（NIAH 样本）

    真实质量由 decode 那一步的手写 fp32 attention 顺带算出（不额外读 KV），
    所以整套测量只花一次 prefill + N 次 decode 的时间。

用法（容器内，已 source set_env.sh）
    python3 p3_decode_reuse.py --L 16384 --steps 32 --dens 020 --kind number --depth 0.5 \
        --out /root/p3/decode_reuse_16k.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import torch_npu  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb  # noqa: E402

torch.npu.set_device(0)
ANS_PREFIX = "The secret passcode for the vault is:\n"

ST = {
    "kv": [],        # 每层 (k, v) [1,hkv,n,hd] post-RoPE
    "keep": [],      # 每层 [nh, nb] bool（prefill 末块选出的静态块表）
    "kbud": 0,       # 预算块数
    "kmin": 4,
    "win": 2,        # 滑动窗口块数
    "mask": None,
    "needle": None,  # needle 所在块号列表
    "acc": None,     # 逐步累加器
    "lay": None,     # 逐层累加器
    "nh": 0,
    "nkv": 0,
}


def build_keep(li, q, k):
    """kseg8 打分（末 8 个 query 行）+ 预算 top-k → 静态块表。

    与候选集阶段同一打分口径；只算末 8 行是因为 decode 的 query 紧接在 prefill 尾部。
    """
    L = q.shape[2]
    nh, hkv = q.shape[1], k.shape[1]
    g = nh // hkv
    nb = L // P.BLK
    qrow = nb - 1
    kb_n = min(ST["kbud"], nb)
    keep = torch.zeros(nh, nb, dtype=torch.bool, device=q.device)
    for j in range(hkv):
        kb = k[0, j].float().view(nb, P.BLK, -1)
        cen = P.sub_centroids(kb, 8, 0).reshape(nb * 8, -1)   # [nb*8, hd]
        for h in range(j * g, (j + 1) * g):
            qh = q[0, h, L - 8:L, :].float()                   # [8, hd]
            s = (qh @ cen.T).view(8, nb, 8).amax(0).amax(-1)    # [nb]
            top = torch.topk(s, kb_n).indices
            keep[h, top] = True
            keep[h, 0] = True
            keep[h, qrow] = True
    ST["keep"][li] = keep


def decode_record(li, q, kk, vv, scale):
    """手写 fp32 decode attention，顺带统计块质量与静态 keep 召回。"""
    nh = q.shape[1]
    hkv = kk.shape[1]
    g = nh // hkv
    n = kk.shape[2]
    nbb = (n + P.BLK - 1) // P.BLK
    qf = q[0, :, 0, :].float()
    out = torch.empty(nh, q.shape[-1], dtype=torch.float32, device=q.device)
    mass = torch.zeros(nh, nbb, dtype=torch.float32, device=q.device)
    bmax = torch.full((nh, nbb), -torch.inf, dtype=torch.float32, device=q.device)
    pad = nbb * P.BLK - n
    for j in range(hkv):
        kh, vh = kk[0, j].float(), vv[0, j].float()
        qh = qf[j * g:(j + 1) * g]
        sc = qh @ kh.T
        p = torch.softmax(sc * scale, -1)
        out[j * g:(j + 1) * g] = p @ vh
        if pad:
            p = torch.cat([p, p.new_zeros(g, pad)], 1)
            sc = torch.cat([sc, sc.new_full((g, pad), -torch.inf)], 1)
        mass[j * g:(j + 1) * g] = p.view(g, nbb, P.BLK).sum(-1)
        bmax[j * g:(j + 1) * g] = sc.view(g, nbb, P.BLK).amax(-1)

    keep = ST["keep"][li]
    nb_pre = keep.shape[1]
    keep_full = torch.zeros(nh, nbb, dtype=torch.bool, device=q.device)
    keep_full[:, :nb_pre] = keep
    tot = mass.sum(1).clamp(min=1e-9)
    rec_a = (mass * keep_full).sum(1) / tot
    rec_pre = (mass[:, :nb_pre] * keep).sum(1) / mass[:, :nb_pre].sum(1).clamp(min=1e-9)

    pos_blk = (n - 1) // P.BLK
    kb = keep_full.clone()
    lo = max(0, pos_blk - ST["win"] + 1)
    kb[:, lo:pos_blk + 1] = True
    rec_b = (mass * kb).sum(1) / tot

    kbud = int(keep.sum(1).max())
    kk_n = min(kbud, nbb)
    top = mass.topk(kk_n, dim=1).indices
    rec_o = mass.gather(1, top).sum(1) / tot
    inter = keep_full.gather(1, top).sum(1).float()
    union = keep_full.sum(1).float() + kk_n - inter
    jacc = inter / union.clamp(min=1.0)

    acc = ST["acc"]
    acc["static"].append(rec_a)
    acc["static_pre"].append(rec_pre)
    acc["win"].append(rec_b)
    acc["oracle"].append(rec_o)
    acc["jacc"].append(jacc)
    acc["low"].append((rec_a < 0.9).float().mean().reshape(1))
    acc["low_win"].append((rec_b < 0.9).float().mean().reshape(1))

    lay = ST["lay"][li]
    lay["static"].append(rec_a.mean().item())
    lay["win"].append(rec_b.mean().item())
    lay["jacc"].append(jacc.mean().item())

    if ST["needle"]:
        nb_idx = torch.tensor(ST["needle"], device=q.device)
        nbm = mass[:, nb_idx].sum(1) / tot
        rank = (mass > mass[:, nb_idx].amax(1, keepdim=True)).sum(1) + 1
        acc["needle_mass"].append(nbm)
        acc["needle_rank"].append(rank.float())
        acc["needle_hit"].append(keep_full[:, nb_idx].any(1).float().mean().reshape(1))
    return out.half()


def attn_rec(self, hidden_states, attention_mask=None, position_ids=None,
             past_key_value=None, output_attentions=False, use_cache=False,
             cache_position=None, position_embeddings=None, **kw):
    bsz, q_len, _ = hidden_states.size()
    hd = self.head_dim
    nh = self.config.num_attention_heads
    hkv = self.config.num_key_value_heads
    scale = 1.0 / math.sqrt(hd)
    q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    li = self._p3_idx

    if q_len > 1:
        ST["kv"][li] = (k, v)
        build_keep(li, q, k)
        o = P.pfa(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(),
                  v.transpose(1, 2).contiguous(), ST["mask"], scale, nh, hkv, q_len)
    else:
        kk, vv = ST["kv"][li]
        kk = torch.cat([kk, k], 2)
        vv = torch.cat([vv, v], 2)
        ST["kv"][li] = (kk, vv)
        o = decode_record(li, q, kk, vv, scale).unsqueeze(0).unsqueeze(0)
    return self.o_proj(o.reshape(bsz, q_len, -1)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--dens", default="020", help="目标密度 ×1e4，如 010/020/030")
    ap.add_argument("--kind", default="number")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--win", type=int, default=2, help="滑动窗口块数")
    ap.add_argument("--force", type=int, default=1,
                    help="1 = 忽略 EOS 强制跑满 steps（只为量块表稳定性，不代表真实生成）")
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    nl, nh = len(model.model.layers), cfg.num_attention_heads
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids

    # prefill 总长恒为 L（128 的整数倍），decode 从 L 位置开始
    ids, needle = P.build_sample(tok, a.L - len(pre_ids), a.kind, a.depth, a.seed, "real")
    if len(ids) != a.L - len(pre_ids):
        ids, needle = P.build_sample(tok, a.L - len(pre_ids) - 1, a.kind, a.depth,
                                     a.seed, "real")
    x = torch.tensor([ids + pre_ids], dtype=torch.long, device=P.DEV)
    Lp = x.shape[1]

    nids = tok(P.NEEDLE_TPL[a.kind].format(v=needle) + " ", add_special_tokens=False).input_ids
    s0 = next(p for p in range(len(ids) - len(nids)) if ids[p:p + len(nids)] == nids)
    needle_blk = list(range(s0 // P.BLK, (s0 + len(nids) - 1) // P.BLK + 1))

    nb = Lp // P.BLK
    densI = int(a.dens) * 100          # 与 p3_model_run 同口径：020 -> 0.20
    kbud = max(a.kmin, (densI * nb + 5000) // 10000)

    ST.update({"kv": [None] * nl, "keep": [None] * nl, "kbud": kbud, "kmin": a.kmin,
               "win": a.win, "needle": needle_blk, "nh": nh, "nkv": cfg.num_key_value_heads,
               "mask": torch.triu(torch.ones((Lp, Lp), dtype=torch.bool, device=P.DEV),
                                  diagonal=1),
               "acc": {k: [] for k in ("static", "static_pre", "win", "oracle", "jacc",
                                       "low", "low_win", "needle_mass", "needle_rank",
                                       "needle_hit")},
               "lay": [{"static": [], "win": [], "jacc": []} for _ in range(nl)]})
    for i, layer in enumerate(model.model.layers):
        a_ = layer.self_attn
        a_._p3_idx = i
        a_.forward = attn_rec.__get__(a_)

    print(f"[cfg] L={Lp} nb={nb} dens={densI / 1e4:.2f} kbud={kbud} steps={a.steps} "
          f"win={a.win} needle_blk={needle_blk}", flush=True)

    with torch.no_grad():
        out = model(input_ids=x, use_cache=False, logits_to_keep=1)
    nxt = int(out.logits[0, -1].argmax())
    del out
    print(f"[prefill] done, first token={tok.decode([nxt])!r}", flush=True)

    per_step = []
    gen = []
    with torch.no_grad():
        for t in range(a.steps):
            if nxt == tok.eos_token_id and not a.force:
                break
            gen.append(nxt)
            pos = Lp + t
            o = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=P.DEV),
                      position_ids=torch.tensor([[pos]], dtype=torch.long, device=P.DEV),
                      use_cache=False, logits_to_keep=1)
            nxt = int(o.logits[0, -1].argmax())
            del o
            acc = ST["acc"]
            row = {
                "t": t,
                "static": round(float(torch.cat(acc["static"]).mean()), 4),
                "static_pre": round(float(torch.cat(acc["static_pre"]).mean()), 4),
                "win": round(float(torch.cat(acc["win"]).mean()), 4),
                "oracle": round(float(torch.cat(acc["oracle"]).mean()), 4),
                "jacc": round(float(torch.cat(acc["jacc"]).mean()), 4),
                "low_frac": round(float(torch.cat(acc["low"]).mean()), 4),
                "low_win": round(float(torch.cat(acc["low_win"]).mean()), 4),
            }
            if acc["needle_mass"]:
                row["needle_mass"] = round(float(torch.cat(acc["needle_mass"]).mean()), 4)
                row["needle_rank_med"] = int(torch.cat(acc["needle_rank"]).median())
                row["needle_hit"] = round(float(torch.cat(acc["needle_hit"]).mean()), 4)
            per_step.append(row)
            for k in acc:
                acc[k].clear()
            print(f"[step {t:2d}] {json.dumps(row)}", flush=True)

    per_layer = []
    for i in range(nl):
        lay = ST["lay"][i]
        per_layer.append({"layer": i,
                          "static": round(float(np.mean(lay["static"])), 4),
                          "win": round(float(np.mean(lay["win"])), 4),
                          "jacc": round(float(np.mean(lay["jacc"])), 4)})

    res = {"L": Lp, "steps": len(per_step), "dens": densI / 1e4, "kbud": kbud,
           "win": a.win, "kind": a.kind, "depth": a.depth, "seed": a.seed,
           "needle_blk": needle_blk, "gen": tok.decode(gen, skip_special_tokens=True),
           "per_step": per_step, "per_layer": per_layer,
           "agg": {k: round(float(np.mean([r[k] for r in per_step])), 4)
                   for k in per_step[0] if k != "t"},
           "agg_first8": {k: round(float(np.mean([r[k] for r in per_step[:8]])), 4)
                          for k in per_step[0] if k != "t"},
           "agg_last8": {k: round(float(np.mean([r[k] for r in per_step[-8:]])), 4)
                         for k in per_step[0] if k != "t"}}
    print("\n" + json.dumps({k: v for k, v in res.items()
                             if k not in ("per_step", "per_layer", "gen")}, indent=1),
          flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
