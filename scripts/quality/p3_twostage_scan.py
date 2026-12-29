#!/usr/bin/env python3
"""两段式精确重排的离线可行性验证（路线 B 第一步，不写 kernel）。

背景
    单段 kseg8 的关键 head 命中率 hit_hi 在 d=0.10/0.20/0.30 只有
    0.692/0.751/0.777，而「按 kseg8 分数完美取 top-k」的上限 hit_topk_hi 是
    0.818/0.895/0.936。这段差距里既有代理打分的排序损失，也有
    tau 阈值 + 恒保对角/sink + k_min 兜底 造成的机制损失，必须先分开。

做法
    对末 query 块，先用 kseg8 取 top-kc 候选（kc = mult * k），再对候选算精确分重排：
      max    块内 max(q·k)/sqrt(d)          —— 真上界，最便宜
      massc  候选集内局部 softmax 的块质量   —— 贴近真实注意力，两段式可拿到
      massf  全 key softmax 的块质量         —— 诊断上限，两段式拿不到，仅作参照
    指标全部按「关键 head」（needle 块真实注意力质量 >= mass_thr）统计。

对照口径
    base_topk   kseg8 完美 top-k（单段排序上限）
    base_keep   kseg8 + tau/对角/k_min 的实际 keep（现状）
    ceil_max    不设候选集，直接按精确 max 排序取 top-k（max 口径天花板）
    ceil_massf  不设候选集，直接按真实块质量排序取 top-k（绝对天花板）
    two_*       候选集 = 强制块 ∪ proxy top-kc，再按精确分取 top-k

用法（容器内，已 source set_env.sh）
    python3 p3_twostage_scan.py --L 16384 --out /root/p3/twostage_scan_16384.json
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
SQ = math.sqrt(128.0)
NEG = float("-inf")


def quota_mask(order_p, vq, kc, sch):
    """同预算 kc 下的序列分层候选集。

    sch = qW : 把序列切成 W 个连续窗口，预算在窗口间均摊，各取窗内 top-n
    sch = hW : 一半预算给全局 top，另一半按 W 个窗口均摊
    order_p 是全局按分数降序的块索引，vq 是块级 valid。
    """
    nb = len(order_p)
    W = int(sch[1:])
    nglob = kc // 2 if sch[0] == "h" else 0
    m = np.zeros(nb, bool)
    m[order_p[:nglob]] = True
    nwin = kc - nglob
    base, rem = divmod(nwin, W)
    bounds = np.linspace(0, nb, W + 1).astype(int)
    for w in range(W):
        lo, hi = bounds[w], bounds[w + 1]
        if hi <= lo:
            continue
        n = base + (1 if w < rem else 0)
        if n <= 0:
            continue
        idx = order_p[(order_p >= lo) & (order_p < hi) & vq[order_p]]
        m[idx[:n]] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--kinds", default="number,word,uuid")
    ap.add_argument("--dens", default="0.1,0.2,0.3")
    ap.add_argument("--variant", default="kseg8")
    ap.add_argument("--mults", default="2,3", help="候选集倍率 kc = mult * k")
    ap.add_argument("--s2", default="max,max8,massf",
                    help="stage2 精确分口径（massc 等价于 massf）")
    ap.add_argument("--quota", default="",
                    help="额外候选集方案，逗号分隔：q8/q16=等分窗口配额，"
                         "h8/h16=一半全局top+一半窗口配额（预算与 mult 相同）")
    ap.add_argument("--near-win", type=int, default=4)
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--mass-thr", type=float, default=0.05)
    ap.add_argument("--layers", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dens = [float(x) for x in a.dens.split(",")]
    mults = [int(x) for x in a.mults.split(",")]
    s2s = [x.strip() for x in a.s2.split(",") if x.strip()]
    quotas = [x.strip() for x in a.quota.split(",") if x.strip()]

    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    nl, nh = len(model.model.layers), cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    g = nh // hkv
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(nl))

    def exact_scores(qb, kb, qrow, last, nb, hd):
        """末 query 块对全部 key 的精确分。

        返回 (s_max, s_max8, massf)，均为 (nb,) 数组：
          s_max   块内 max(q·k)/sqrt(d)，对 query 块全部行取 max —— 真上界
          s_max8  同上，但只对 query 块末 8 行取 max —— 可部署口径（Cube M=8 摊到 16）
          massf   块级真实注意力质量（全 key softmax 后按块求和、再对行取 max）

        候选集内做局部 softmax 只是把各块质量同除一个常数，不改变候选集内排序，
        所以两段式的 mass 口径直接复用 massf，无需额外 softmax。
        """
        nq = qb.shape[0]
        qidx = qrow * P.BQ + torch.arange(nq, device=qb.device)
        kidx = torch.arange(last + 1, device=qb.device)
        causal = kidx[None, :] > qidx[:, None]
        for dt in (torch.float16, torch.float32):
            qq = qb.to(dt).contiguous()
            kk = kb.to(dt).t().contiguous()
            E = (torch.matmul(qq, kk).float() / math.sqrt(hd)).masked_fill(causal, NEG)
            Ep = torch.full((nq, nb * P.BLK), NEG, device=E.device)
            Ep[:, :last + 1] = E
            Eblk = Ep.view(nq, nb, P.BLK)
            # 3D 双轴 amax 在 16K 下会让 TBE ReduceMax 的 UB 分配超限，拆成两步 2D 归约
            s_max = Eblk.amax(dim=2).amax(dim=0)
            s_max8 = Eblk[-min(8, nq):].amax(dim=2).amax(dim=0)
            W = torch.softmax(E, -1)
            Wp = torch.zeros((nq, nb * P.BLK), device=E.device)
            Wp[:, :last + 1] = W
            massf = Wp.view(nq, nb, P.BLK).sum(2).amax(0)
            sn, s8, mn = s_max.cpu().numpy(), s_max8.cpu().numpy(), massf.cpu().numpy()
            if np.isfinite(sn).all() and np.isfinite(s8).all() and np.isfinite(mn).all():
                return sn, s8, mn
            CUR["fp32fb"] = CUR.get("fp32fb", 0) + 1
        return sn, s8, mn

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
            Lf = c["Lf"]
            nb = Lf // P.BLK
            valid = P.causal_valid(Lf)
            qrow = Lf // P.BQ - 1
            vq = valid[qrow]
            nval = int(vq.sum())
            blk = c["blk"]
            blk0 = blk[0]
            diag = set(int(j) for j in P.diag_ids(Lf)[qrow] if j < nb) | {0}
            qb_all = q4[0]
            kb_all = k4[0]
            kb_cache = {}

            for h in range(nh):
                kvh = h // g
                s = P.block_scores(qb_all[:, h, :], kb_all[:, kvh, :],
                                   Lf, (a.variant,))[a.variant][qrow]

                # needle 块的真实注意力质量（沿用既有 hi 口径：末 token 单行 softmax）
                qv = qb_all[last, h, :].float()
                logit = (kb_all[:, kvh, :].float() @ qv) / SQ
                w = torch.softmax(logit[:last + 1], 0).cpu().numpy()
                wp = np.zeros(nb * P.BLK, np.float64)
                wp[:len(w)] = w
                bm = wp.reshape(nb, P.BLK).sum(1)
                c["nm"].append(float(bm[blk].sum()))

                if kvh not in kb_cache:
                    kb_cache[kvh] = kb_all[:last + 1, kvh, :].contiguous()
                kb = kb_cache[kvh]
                qb = qb_all[qrow * P.BQ:last + 1, h, :].contiguous()
                s_max, s_max8, massf = exact_scores(qb, kb, qrow, last, nb, hd)

                order_p = np.argsort(-np.where(vq, s, NEG))
                r = P.norm_r(s, valid)
                vals = r[valid]
                vals = vals[np.isfinite(vals)]

                # 绝对天花板：不设候选集，直接按精确分取 top-k
                order_max_all = np.argsort(-np.where(vq, s_max, NEG))
                order_max8_all = np.argsort(-np.where(vq, s_max8, NEG))
                order_massf_all = np.argsort(-np.where(vq, massf, NEG))

                for d in dens:
                    k = max(1, int(round(d * nval)))
                    tau = float(np.quantile(vals, 1.0 - d)) if vals.size else 0.0
                    kp = P.keep_from_score(s, tau, a.k_min, Lf, 0, a.near_win)
                    b = c["base"][f"{d:.2f}"]
                    b["hit_topk"].append(bool(np.isin(blk, order_p[:k]).any()))
                    b["hit_keep"].append(bool(kp[qrow][blk].any()))
                    b["dens"].append(float(kp[valid].sum() / valid.sum()))
                    c["ceil"][f"{d:.2f}"]["max"].append(
                        bool(np.isin(blk, order_max_all[:k]).any()))
                    c["ceil"][f"{d:.2f}"]["max8"].append(
                        bool(np.isin(blk, order_max8_all[:k]).any()))
                    c["ceil"][f"{d:.2f}"]["massf"].append(
                        bool(np.isin(blk, order_massf_all[:k]).any()))

                    for mult in mults:
                        kc = max(k, int(round(mult * d * nval)))
                        cand_mask = np.zeros(nb, bool)
                        cand_mask[order_p[:kc]] = True
                        cand_mask[list(diag)] = True
                        st = c["cand"][f"{d:.2f}"][str(mult)]
                        st["hit"].append(bool(cand_mask[blk].any()))
                        st["size"].append(int(cand_mask.sum()))

                        for s2 in s2s:
                            v = s_max if s2 == "max" else (s_max8 if s2 == "max8" else massf)
                            order2 = np.argsort(-np.where(cand_mask & vq, v, NEG))
                            hit = bool(np.isin(blk, order2[:k]).any())
                            pos = np.where(order2 == blk0)[0]
                            rk = int(pos[0]) + 1 if pos.size else -1
                            rec = c["two"][f"{d:.2f}"][str(mult)][s2]
                            rec["hit"].append(hit)
                            rec["rank"].append(rk)

                        # 序列分层配额：同预算 kc 下按窗口均摊，保证中段覆盖
                        for sch in quotas:
                            cm = quota_mask(order_p, vq, kc, sch)
                            cm[list(diag)] = True
                            q = c["quota"][f"{d:.2f}"][f"{mult}.{sch}"]
                            q["cand"].append(bool(cm[blk].any()))
                            q["size"].append(int(cm.sum()))
                            order2 = np.argsort(-np.where(cm & vq, s_max8, NEG))
                            q["hit"].append(bool(np.isin(blk, order2[:k]).any()))

            print(f"    layer {li} done [{time.time() - c['t0']:.1f}s]", flush=True)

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

            def mk(dd):
                return {f"{d:.2f}": dd() for d in dens}

            CUR.clear()
            CUR.update({
                "active": True, "blk": blk, "last": Lf - pad - 1, "Lf": Lf,
                "t0": time.time(), "layers": set(layers), "nm": [],
                "mask": torch.triu(torch.ones((Lf, Lf), dtype=torch.bool,
                                              device=P.DEV), diagonal=1),
                "base": mk(lambda: {"hit_topk": [], "hit_keep": [], "dens": []}),
                "ceil": mk(lambda: {"max": [], "max8": [], "massf": []}),
                "cand": mk(lambda: {str(m): {"hit": [], "size": []} for m in mults}),
                "two": mk(lambda: {str(m): {s: {"hit": [], "rank": []} for s in s2s}
                                   for m in mults}),
                "quota": mk(lambda: {f"{m}.{s}": {"hit": [], "cand": [], "size": []}
                                     for m in mults for s in quotas}),
            })
            with torch.no_grad():
                model(input_ids=x, use_cache=False, logits_to_keep=1)
            CUR["active"] = False

            nm = np.array(CUR["nm"], np.float64)
            hi = nm >= a.mass_thr
            rec = {"kind": kind, "depth": dep, "needle_blocks": blk,
                   "n_units": int(nm.size), "hi_frac": round(float(hi.mean()), 4),
                   "fp32fb": int(CUR.get("fp32fb", 0))}

            def agg(st, key):
                v = np.array(st[key], bool)
                return (round(float(v.mean()), 4),
                        round(float(v[hi].mean()), 4) if hi.any() else -1.0)

            for d in dens:
                kd = f"{d:.2f}"
                rec.setdefault("base", {})[kd] = {
                    "hit_topk": agg(CUR["base"][kd], "hit_topk"),
                    "hit_keep": agg(CUR["base"][kd], "hit_keep"),
                    "dens": round(float(np.mean(CUR["base"][kd]["dens"])), 4)}
                rec.setdefault("ceil", {})[kd] = {
                    s: agg(CUR["ceil"][kd], s) for s in ("max", "max8", "massf")}
                rec.setdefault("two", {})[kd] = {}
                for m in mults:
                    st = CUR["two"][kd][str(m)]
                    rec["two"][kd][str(m)] = {s: agg(st[s], "hit") for s in s2s}
                    rec["two"][kd][str(m)]["_cand"] = agg(CUR["cand"][kd][str(m)], "hit")
                    rec["two"][kd][str(m)]["_cand_size"] = round(
                        float(np.mean(CUR["cand"][kd][str(m)]["size"])), 2)
                rec.setdefault("quota", {})[kd] = {}
                for m in mults:
                    for sch in quotas:
                        st = CUR["quota"][kd][f"{m}.{sch}"]
                        rec["quota"][kd][f"{m}.{sch}"] = {
                            "hit": agg(st, "hit"), "cand": agg(st, "cand"),
                            "size": round(float(np.mean(st["size"])), 2)}
            rows.append(rec)
            b10 = rec["base"]["0.10"]
            print(f"  [{kind:6s} d={dep:.1f}] hi={rec['hi_frac']:.3f} "
                  f"| d0.1 topk_hi={b10['hit_topk'][1]:.3f} keep_hi={b10['hit_keep'][1]:.3f} "
                  f"ceil_max={rec['ceil']['0.10']['max'][1]:.3f} "
                  f"ceil_massf={rec['ceil']['0.10']['massf'][1]:.3f} "
                  + " ".join(f"x{m}:{rec['two']['0.10'][str(m)].get('max', (-1, -1))[1]:.3f}"
                             for m in mults)
                  + "".join(f" {sch}:{rec['quota']['0.10'][f'{m}.{sch}']['hit'][1]:.3f}"
                            for m in mults for sch in quotas), flush=True)

    # ---------------- 汇总 ----------------
    def m(vals):
        v = [x for x in vals if x is not None and x >= 0]
        return round(float(np.mean(v)), 4) if v else -1

    print("\n== 汇总（样本均值；括号内为 hi 关键 head 口径）==", flush=True)
    summary = {}
    for d in dens:
        kd = f"{d:.2f}"
        summary[kd] = {
            "base_topk": [m([r["base"][kd]["hit_topk"][0] for r in rows]),
                          m([r["base"][kd]["hit_topk"][1] for r in rows])],
            "base_keep": [m([r["base"][kd]["hit_keep"][0] for r in rows]),
                          m([r["base"][kd]["hit_keep"][1] for r in rows])],
            "dens": m([r["base"][kd]["dens"] for r in rows]),
            "ceil_max": [m([r["ceil"][kd]["max"][0] for r in rows]),
                         m([r["ceil"][kd]["max"][1] for r in rows])],
            "ceil_max8": [m([r["ceil"][kd]["max8"][0] for r in rows]),
                          m([r["ceil"][kd]["max8"][1] for r in rows])],
            "ceil_massf": [m([r["ceil"][kd]["massf"][0] for r in rows]),
                           m([r["ceil"][kd]["massf"][1] for r in rows])],
            "two": {},
        }
        for mm in mults:
            summary[kd]["two"][str(mm)] = {
                "_cand": [m([r["two"][kd][str(mm)]["_cand"][0] for r in rows]),
                          m([r["two"][kd][str(mm)]["_cand"][1] for r in rows])],
                "_cand_size": m([r["two"][kd][str(mm)]["_cand_size"] for r in rows]),
            }
            for s in s2s:
                summary[kd]["two"][str(mm)][s] = [
                    m([r["two"][kd][str(mm)][s][0] for r in rows]),
                    m([r["two"][kd][str(mm)][s][1] for r in rows])]
        if quotas:
            summary[kd]["quota"] = {}
            for mm in mults:
                for sch in quotas:
                    key = f"{mm}.{sch}"
                    summary[kd]["quota"][key] = {
                        "hit": [m([r["quota"][kd][key]["hit"][0] for r in rows]),
                                m([r["quota"][kd][key]["hit"][1] for r in rows])],
                        "cand": [m([r["quota"][kd][key]["cand"][0] for r in rows]),
                                 m([r["quota"][kd][key]["cand"][1] for r in rows])],
                        "size": m([r["quota"][kd][key]["size"] for r in rows])}
        print(f"d={d:.2f} " + json.dumps(summary[kd], ensure_ascii=False), flush=True)

    if a.out:
        json.dump({"L": a.L, "variant": a.variant, "dens": dens, "mults": mults,
                   "s2": s2s, "quota": quotas, "mass_thr": a.mass_thr, "rows": rows,
                   "summary": summary}, open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
