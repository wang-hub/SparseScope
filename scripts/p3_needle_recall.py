#!/usr/bin/env python3
"""解释稀疏检索失败：直接量测 needle 块是否被选中，以及 attention 质量召回。

对每个 NIAH 样本跑一次 dense 前向（为了拿真实 Q/K），逐层逐 head 统计：
  dens        : 该密度下 keep 的全局密度
  needle_hit  : 末行 query 的 keep 是否包含 needle 所在块
  mass_recall : 末行 query 的真实 attention 质量落在 keep 块内的比例
  needle_rank : needle 块在该行按上界分数的名次（1 = 最高）

用法（容器内）
    python3 p3_needle_recall.py --L 16384 --depths 0.1,0.5,0.9
"""
import argparse
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import torch_npu  # noqa: F401

torch.npu.set_device(0)
ANS_PREFIX = "The secret passcode for the vault is:\n"
CUR = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--kinds", default="number,word,uuid")
    ap.add_argument("--dens", default="010,020,030")
    ap.add_argument("--tau-dir", default="/root/tau_calib")
    ap.add_argument("--qpool", default="pool", help="打分变体，须与 tau 表标定变体一致")
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P.MODEL = a.model

    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    taus = {d: P.load_tau(a.tau_dir, cfg, d) for d in a.dens.split(",")}
    nl, nh = len(model.model.layers), cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    g = nh // hkv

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

        c = CUR
        if c.get("active"):
            last = c["last"]                         # 最后一个真实 token 行（padding 之前）
            valid = P.causal_valid(q_len)            # 块级 (nqb, nb)，不是 token 级
            qrow = valid.shape[0] - 1                # 末行 query 所属的块行
            c["nbv"] = int(valid[qrow].sum())
            for h in range(nh):
                kvh = h // g
                s = P.block_scores(q4[0, :, h, :], k4[0, :, kvh, :], q_len, (a.qpool,))[a.qpool]
                qv = q4[0, last, h, :].float()
                logit = (k4[0, :, kvh, :].float() @ qv) / math.sqrt(hd)
                w = torch.softmax(logit[:last + 1], 0).cpu().numpy()
                for d, tau in taus.items():
                    kp = P.keep_from_score(s, float(tau[li, h]), 4, q_len)
                    rowk = kp[qrow]
                    c[d]["dens"].append(kp[valid].sum() / valid.sum())
                    c[d]["hit"].append(bool(rowk[c["blk"]].any()))
                    sel = np.zeros(len(w), bool)
                    for j in np.where(rowk[:len(w) // P.BLK + 1])[0]:
                        sel[j * P.BLK:min((j + 1) * P.BLK, len(w))] = True
                    c[d]["mass"].append(float(w[sel].sum()))
                    order = np.argsort(-np.where(valid[qrow], s[qrow], -np.inf))
                    c[d]["rank"].append(int(np.where(order == c["blk"][0])[0][0]) + 1)
        out = P.pfa(q4, k4, v4, CUR["mask"], 1.0 / math.sqrt(hd), nh, hkv, q_len)
        return self.o_proj(out.reshape(bsz, q_len, -1)), None

    for i, layer in enumerate(model.model.layers):
        layer.self_attn._p3_idx = i
        layer.self_attn.forward = attn_rec.__get__(layer.self_attn)

    def sample(kind, d):
        ids, needle = P.build_sample(tok, a.L - len(pre_ids), kind, d, 20261111, "real")
        n = len(tok(ANS_PREFIX + needle, add_special_tokens=False).input_ids) - len(pre_ids)
        want = a.L - len(pre_ids) - n
        if len(ids) != want:
            ids, needle = P.build_sample(tok, want, kind, d, 20261111, "real")
        return ids, needle

    rows = []
    for kind in a.kinds.split(","):
        for dep in [float(x) for x in a.depths.split(",")]:
            ids, needle = sample(kind, dep)
            nids = tok(P.NEEDLE_TPL[kind].format(v=needle) + " ", add_special_tokens=False).input_ids
            s0 = next(p for p in range(len(ids) - len(nids))
                      if ids[p:p + len(nids)] == nids)
            x = torch.tensor([ids + pre_ids], dtype=torch.long, device=P.DEV)
            pad = (-x.shape[1]) % P.BLK
            if pad:
                x = torch.cat([x, torch.full((1, pad), tok.eos_token_id,
                                             dtype=torch.long, device=P.DEV)], 1)
            Lf = x.shape[1]
            blk = list(range(s0 // P.BLK, (s0 + len(nids) - 1) // P.BLK + 1))
            CUR.clear()
            CUR.update({"active": True, "blk": blk, "last": Lf - pad - 1,
                        "mask": torch.triu(torch.ones((Lf, Lf), dtype=torch.bool,
                                                      device=P.DEV), diagonal=1)})
            for d in taus:
                CUR[d] = {"dens": [], "hit": [], "mass": [], "rank": []}
            with torch.no_grad():
                model(input_ids=x, use_cache=False, logits_to_keep=1)
            CUR["active"] = False
            rec = {"kind": kind, "depth": dep, "needle_blocks": blk,
                   "n_valid_blk_last": CUR["nbv"]}
            for d in taus:
                c = CUR[d]
                rec[d] = {"dens": round(float(np.mean(c["dens"])), 4),
                          "needle_hit": round(float(np.mean(c["hit"])), 4),
                          "mass_recall": round(float(np.mean(c["mass"])), 4),
                          "needle_rank_med": int(np.median(c["rank"])),
                          "needle_rank_p90": int(np.percentile(c["rank"], 90))}
                print(f"  [{kind:6s} d={dep:.1f}] {d} " + json.dumps(rec[d]), flush=True)
            rows.append(rec)

    print("\n== 汇总（9 样本均值）==", flush=True)
    for d in taus:
        for key in ("dens", "needle_hit", "mass_recall"):
            print(f"{d:>4s} {key:12s} {np.mean([r[d][key] for r in rows]):.4f}", flush=True)
    if a.out:
        json.dump({"L": a.L, "rows": rows}, open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
