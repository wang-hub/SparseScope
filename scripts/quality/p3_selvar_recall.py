#!/usr/bin/env python3
"""选块策略扫描：用 needle 块名次/命中率评估打分变体与远端配额。

为什么不用质量召回
    EXP-20261111-02 用「选中块的注意力质量占比」评过 pool/qmax/hybrid/token，结论是 pool 最优；
    但 EXP-20261111-04 证明这个口径会掩盖检索失效——needle 块可能只占 <1% 质量，却承载答案。
    本脚本改用直接指标，并按「该 head 是否真的在看 needle」分层：

      hit / hit_hi      末行 query 的 keep 是否含 needle 块（全 head / 仅 needle 质量 ≥mass_thr 的 head）
      rank / rank_hi    needle 块按块分数的名次（1 = 最高）
      rank_remote       只在「远端候选」（距对角 >near_win 块）里的名次
      rank_mass         needle 块按真实注意力质量的名次（诊断上限）
      mass_recall       末行真实注意力质量落在 keep 内的比例

    hit_hi 是决定性指标：needle 块在大多数 head 上质量≈0（保不保都无所谓），答案只经由少数
    head 传递；全局平均会把「关键 head 是否命中」稀释成 1/28。

密度口径
    每个 (layer, head) 用 r 的分位阈值把全局密度匹配到目标值（与 p2_score_var16k 同口径），
    不同打分变体/配额之间可比；实际密度一并输出。

用法（容器内，已 source set_env.sh）
    python3 p3_selvar_recall.py --L 16384 --out /root/p3/selvar_recall_16384.json
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import torch_npu  # noqa: F401

torch.npu.set_device(0)
ANS_PREFIX = "The secret passcode for the vault is:\n"
CUR = {}


def parse_strats(text):
    out = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        name, _, q = tok.partition(":")
        out.append((name, int(q) if q else 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--kinds", default="number,word,uuid")
    ap.add_argument("--dens", default="0.1,0.2,0.3")
    ap.add_argument("--variants", default="pool,qmax,hybrid,qcorner")
    ap.add_argument("--strats", default="",
                    help="变体:配额 列表；默认各变体配额 0，再加 pool/qcorner 的配额 4/8")
    ap.add_argument("--near-win", type=int, default=4)
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--mass-thr", type=float, default=0.05,
                    help="「关键 head」的 needle 块质量阈值")
    ap.add_argument("--probe", default="",
                    help="精确 probe 的 query 行数（仅末 query 块，算真实块质量作上限参照）；"
                         "默认关闭——fp32 小 M 矩阵乘在 310P 上退化严重")
    ap.add_argument("--layers", default="", help="只统计这些层（默认全部）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    variants = tuple(x.strip() for x in a.variants.split(",") if x.strip())
    dens = [float(x) for x in a.dens.split(",")]
    probe_ns = [int(x) for x in a.probe.split(",") if x.strip()]
    if a.strats:
        strats = parse_strats(a.strats)
    else:
        strats = [(v, 0) for v in variants]
        strats += [(v, q) for v in ("pool", "qcorner") for q in (4, 8)]

    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    nl, nh = len(model.model.layers), cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    g = nh // hkv
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(nl))

    def attn_rec(self, hidden_states, attention_mask=None, position_ids=None,
                 past_key_value=None, output_attentions=False, use_cache=False,
                 cache_position=None, position_embeddings=None, **kw):
        bsz, q_len, _ = hidden_states.size()
        hd = self.head_dim
        q = self.q_proj(hidden_states).view(bsz, q_len, nh, hd).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, hkv, hd).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = P.apply_rotary_pos_emb(q, k, cos, sin)
        q4 = q.transpose(1, 2).contiguous()
        k4 = k.transpose(1, 2).contiguous()
        v4 = v.transpose(1, 2).contiguous()
        li = self._p3_idx

        c = CUR
        if c.get("active") and li in c["layers"]:
            last = c["last"]
            valid = P.causal_valid(q_len)
            qrow = valid.shape[0] - 1
            nb = valid.shape[1]
            vq = valid[qrow]
            remote = vq & (np.arange(nb) < (qrow - a.near_win))
            rcand = np.flatnonzero(remote)
            for h in range(nh):
                kvh = h // g
                S = P.block_scores(q4[0, :, h, :], k4[0, :, kvh, :], q_len, variants)

                qv = q4[0, last, h, :].float()
                logit = (k4[0, :, kvh, :].float() @ qv) / math.sqrt(hd)
                w = torch.softmax(logit[:last + 1], 0).cpu().numpy()
                wp = np.zeros(nb * P.BLK, np.float64)
                wp[:len(w)] = w
                bm = wp.reshape(nb, P.BLK).sum(1)          # 块级注意力质量

                c["nm"].append(float(bm[c["blk"]].sum()))
                ord_m = np.argsort(-np.where(vq, bm, -np.inf))
                c["rm"].append(int(np.where(ord_m == c["blk"][0])[0][0]) + 1)
                nval = int(vq.sum())

                for name, s in S.items():
                    r = P.norm_r(s, valid)
                    vals = r[valid]
                    vals = vals[np.isfinite(vals)]
                    order = np.argsort(-np.where(vq, s[qrow], -np.inf))
                    rank = int(np.where(order == c["blk"][0])[0][0]) + 1
                    rank_rem = -1
                    if rcand.size:
                        rord = rcand[np.argsort(-s[qrow, rcand])]
                        pos = np.where(rord == c["blk"][0])[0]
                        if pos.size:
                            rank_rem = int(pos[0]) + 1
                    for d in dens:
                        k = max(1, int(round(d * nval)))
                        hitk = bool(np.isin(c["blk"], order[:k]).any())
                        for qq in [q for vv, q in strats if vv == name]:
                            st = c["s"][f"{name}:{qq}"][d]
                            tau = float(np.quantile(vals, 1.0 - d)) if vals.size else 0.0
                            kp = P.keep_from_score(s, tau, a.k_min, q_len, qq, a.near_win)
                            rowk = kp[qrow]
                            st["dens"].append(kp[valid].sum() / valid.sum())
                            st["hit"].append(bool(rowk[c["blk"]].any()))
                            st["hit_topk"].append(hitk)
                            st["rank"].append(rank)
                            st["rank_remote"].append(rank_rem)
                            st["mass"].append(float(bm[rowk].sum()))

                # 精确 probe：只用末 query 块的最后 N 行 query，算真实块质量（softmax 分母用全部 key）
                # 这是「打分信号天花板」参照——若连它都到不了目标，说明问题不在打分紧度。
                if probe_ns and last + 1 > max(probe_ns):
                    lk = k4[0, :last + 1, kvh, :].float()
                    for n in probe_ns:
                        qn = q4[0, last - n + 1:last + 1, h, :].float()
                        w2 = torch.softmax((qn @ lk.T) / math.sqrt(hd), -1).cpu().numpy()
                        wp2 = np.zeros((n, nb * P.BLK), np.float64)
                        wp2[:, :last + 1] = w2
                        bm2 = wp2.reshape(n, nb, P.BLK).sum(-1).max(0)
                        ord2 = np.argsort(-np.where(vq, bm2, -np.inf))
                        rk2 = int(np.where(ord2 == c["blk"][0])[0][0]) + 1
                        st2 = c["probe"][n]
                        st2["rank"].append(rk2)
                        st2["mass"].append(float(bm2[c["blk"]].sum()))
                        for d in dens:
                            k = max(1, int(round(d * nval)))
                            st2[f"{d:.2f}"].append(bool(np.isin(c["blk"], ord2[:k]).any()))
            if li % 7 == 6:
                print(f"    layer {li} done [{time.time() - c['t0']:.0f}s]", flush=True)

        out = P.pfa(q4, k4, v4, CUR["mask"], 1.0 / math.sqrt(hd), nh, hkv, q_len)
        return self.o_proj(out.reshape(bsz, q_len, -1)), None

    for i, layer in enumerate(model.model.layers):
        layer.self_attn._p3_idx = i
        layer.self_attn.forward = attn_rec.__get__(layer.self_attn)

    def sample(kind, dep):
        ids, needle = P.build_sample(tok, a.L - len(pre_ids), kind, dep, 20261111, "real")
        n = len(tok(ANS_PREFIX + needle, add_special_tokens=False).input_ids) - len(pre_ids)
        want = a.L - len(pre_ids) - n
        if len(ids) != want:
            ids, needle = P.build_sample(tok, want, kind, dep, 20261111, "real")
        return ids, needle

    rows = []
    for kind in a.kinds.split(","):
        for dep in [float(x) for x in a.depths.split(",")]:
            ids, needle = sample(kind, dep)
            nids = tok(P.NEEDLE_TPL[kind].format(v=needle) + " ", add_special_tokens=False).input_ids
            s0 = next(p for p in range(len(ids) - len(nids)) if ids[p:p + len(nids)] == nids)
            x = torch.tensor([ids + pre_ids], dtype=torch.long, device=P.DEV)
            pad = (-x.shape[1]) % P.BLK
            if pad:
                x = torch.cat([x, torch.full((1, pad), tok.eos_token_id,
                                             dtype=torch.long, device=P.DEV)], 1)
            Lf = x.shape[1]
            blk = list(range(s0 // P.BLK, (s0 + len(nids) - 1) // P.BLK + 1))
            keys = [f"{v}:{q}" for v, q in strats]
            CUR.clear()
            CUR.update({"active": True, "blk": blk, "last": Lf - pad - 1, "t0": time.time(),
                        "layers": set(layers), "nm": [], "rm": [],
                        "mask": torch.triu(torch.ones((Lf, Lf), dtype=torch.bool,
                                                      device=P.DEV), diagonal=1),
                        "s": {k: {d: {"dens": [], "hit": [], "hit_topk": [], "rank": [],
                                      "rank_remote": [], "mass": []} for d in dens}
                              for k in keys},
                        "probe": {n: {"rank": [], "mass": [],
                                      **{f"{d:.2f}": [] for d in dens}} for n in probe_ns}})
            with torch.no_grad():
                model(input_ids=x, use_cache=False, logits_to_keep=1)
            CUR["active"] = False

            nm = np.array(CUR["nm"], np.float64)
            rm = np.array(CUR["rm"], np.float64)
            hi = nm >= a.mass_thr
            rec = {"kind": kind, "depth": dep, "needle_blocks": blk,
                   "n_head_units": int(nm.size), "hi_frac": round(float(hi.mean()), 4),
                   "rank_mass_med": int(np.median(rm)),
                   "rank_mass_med_hi": int(np.median(rm[hi])) if hi.any() else -1,
                   "needle_mass_med": round(float(np.median(nm)), 5),
                   "needle_mass_p90": round(float(np.percentile(nm, 90)), 4),
                   "needle_mass_max": round(float(nm.max()), 4),
                   "n_layers": len(layers)}
            for k in keys:
                rec[k] = {}
                for d in dens:
                    st = CUR["s"][k][d]
                    hit = np.array(st["hit"], bool)
                    hk = np.array(st["hit_topk"], bool)
                    rk = np.array(st["rank"], float)
                    ms = np.array(st["mass"], float)
                    rem = [v for v in st["rank_remote"] if v > 0]
                    rec[k][f"{d:.2f}"] = {
                        "dens": round(float(np.mean(st["dens"])), 4),
                        "hit": round(float(hit.mean()), 4),
                        "hit_hi": round(float(hit[hi].mean()), 4) if hi.any() else -1.0,
                        "hit_topk_hi": round(float(hk[hi].mean()), 4) if hi.any() else -1.0,
                        "rank_med": int(np.median(rk)),
                        "rank_hi_med": int(np.median(rk[hi])) if hi.any() else -1,
                        "rank_p90": int(np.percentile(rk, 90)),
                        "rank_remote_med": int(np.median(rem)) if rem else -1,
                        "mass_recall": round(float(ms.mean()), 4),
                        "mass_recall_hi": round(float(ms[hi].mean()), 4) if hi.any() else -1.0,
                    }
            for n in probe_ns:
                st2 = CUR["probe"][n]
                rk2 = np.array(st2["rank"], float)
                rec[f"probe{n}"] = {"rank_med": int(np.median(rk2)),
                                    "rank_hi_med": int(np.median(rk2[hi])) if hi.any() else -1}
                for d in dens:
                    h2 = np.array(st2[f"{d:.2f}"], bool)
                    rec[f"probe{n}"][f"{d:.2f}"] = {
                        "hit": round(float(h2.mean()), 4),
                        "hit_hi": round(float(h2[hi].mean()), 4) if hi.any() else -1.0}
            print(f"  [{kind:6s} d={dep:.1f}] hi={rec['hi_frac']:.3f} "
                  f"rank_mass={rec['rank_mass_med']}(hi {rec['rank_mass_med_hi']}) "
                  f"nmass={rec['needle_mass_med']:.5f} "
                  f"| " + " ".join(f"{k}:{rec[k][f'{d:.2f}']['hit_hi']:.2f}"
                                   for k in keys for d in dens[:1])
                  + " | probe " + " ".join(f"{n}:{rec[f'probe{n}'][f'{dens[0]:.2f}']['hit_hi']:.2f}"
                                           for n in probe_ns), flush=True)
            rows.append(rec)

    print("\n== 汇总（样本均值；hit_hi 为关键 head 命中率）==", flush=True)
    summary = {}
    for k in keys + [f"probe{n}" for n in probe_ns]:
        summary[k] = {}
        for d in dens:
            out = {}
            for m in ("dens", "hit", "hit_hi", "hit_topk_hi", "mass_recall", "mass_recall_hi",
                      "rank_med", "rank_hi_med", "rank_remote_med"):
                v = [r[k][f"{d:.2f}"][m] for r in rows if m in r[k][f"{d:.2f}"]]
                v = [x for x in v if x is not None and x >= 0]
                out[m] = round(float(np.mean(v)), 4) if v else -1
            summary[k][f"{d:.2f}"] = out
            print(f"{k:>12s} d={d:.2f} " + json.dumps(out), flush=True)
    print(f"\nhi_frac 均值 {np.mean([r['hi_frac'] for r in rows]):.4f}；"
          f"rank_mass 中位 {np.mean([r['rank_mass_med'] for r in rows]):.1f}"
          f"（关键 head {np.mean([r['rank_mass_med_hi'] for r in rows]):.1f}）；"
          f"needle 质量中位 {np.mean([r['needle_mass_med'] for r in rows]):.5f}", flush=True)
    if a.out:
        json.dump({"L": a.L, "strats": keys, "dens": dens, "mass_thr": a.mass_thr,
                   "rows": rows, "summary": summary},
                  open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
