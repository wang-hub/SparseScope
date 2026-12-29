#!/usr/bin/env python3
"""块粒度受控对照：同一份 Q/K 上比较 64 vs 128 的两段式选块质量。

背景
    p3_g23_probe.py 跑的是真实稀疏前向，改 BLK 会改变隐藏状态，两次运行的 Q/K 分布
    本身不同（uuid 的 need_mass 差 10 倍），mass_recall 的差异被前向轨迹污染。
    本脚本先用 **dense** 前向跑一次，抓取每层「答案行所在 query 块末 8 行」的 Q 与
    该层完整 K，然后在完全相同的一份 Q/K 上分别按 64 / 128 粒度复算：
      stage1 kseg8 候选集 → stage2 max8 精确重排 → forced(对角+sink) + top-kfree
    并与该行真实的 dense 注意力质量对比，得到 cand_hit / keep_hit / mass_recall。

    因为 Q/K、needle token 区间、目标密度都相同，粒度是唯一变量，结论是受控的。

用法（容器内，已 source set_env.sh）
    python3 p3_g23_blk_ctrl.py --L 16384 --dens 020 --kinds number --depths 0.1 \
        --seeds 20261111 --out /root/p3/g23blkctrl_d020_number_d01.json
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

torch.npu.set_device(0)
ANS_PREFIX = "The secret passcode for the vault is:\n"
NEG = -3.0e38


def stage_scores(q8, k, BLK, hd, nh, hkv, gq):
    """返回 (s1 kseg8, s2 max8)，均 (nh, nb)。q8:(nh,8,hd) k:(hkv,L,hd) fp16 numpy。"""
    L = k.shape[1]
    nb = L // BLK
    s1 = np.empty((nh, nb), np.float32)
    s2 = np.empty((nh, nb), np.float32)
    for j in range(hkv):
        kb = k[j].astype(np.float32).reshape(nb, BLK, hd)
        seg = kb.reshape(nb, 8, BLK // 8, hd).mean(2)             # (nb,8,hd)
        kflat = kb.reshape(nb * BLK, hd)                          # (nb*BLK,hd)
        for h in range(j * gq, (j + 1) * gq):
            qh = q8[h].astype(np.float32)                         # (8,hd)
            a = qh @ seg.reshape(nb * 8, hd).T                    # (8, nb*8)
            s1[h] = a.reshape(8, nb, 8).max(2).max(0)
            b = qh @ kflat.T                                      # (8, nb*BLK)
            s2[h] = b.reshape(8, nb, BLK).max(2).max(0)
    return s1, s2


def mass_at(qrow, k, qpos, BLK, hd, nh, hkv, gq, scale):
    """答案行的 dense 注意力按块聚合。返回 (nh, nb)。"""
    L = k.shape[1]
    nb = L // BLK
    m = np.empty((nh, nb), np.float32)
    for j in range(hkv):
        kf = k[j].astype(np.float32)
        sc = (qrow[j * gq:(j + 1) * gq].astype(np.float32) @ kf.T) * scale  # (gq,L)
        sc[:, qpos + 1:] = -np.inf
        sc -= sc.max(1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(1, keepdims=True)
        m[j * gq:(j + 1) * gq] = p.reshape(gq, nb, BLK).sum(-1)
    return m


def select(s1, s2, cand, kmin, dI, i, nb, nh, gq):
    k_all = max(kmin, int(dI * (i + 1) / 10000.0 + 0.5))
    kfree = max(0, k_all - 2)
    forced = np.zeros(nb, bool)
    forced[0] = True
    forced[i] = True
    keep = np.tile(forced, (nh, 1))
    free = cand & ~keep
    sm = np.where(free, s2, NEG)
    order = np.argsort(-sm, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(nb), order.shape), axis=1)
    keep |= free & (rank < kfree)
    return keep, k_all


def cand_from(s1, kmin, dI, mult, i, nb, nh, gq):
    k = max(kmin, (dI * (i + 1) + 5000) // 10000)
    kc = min(mult * k, i + 1)
    cand = np.zeros((nh, nb), bool)
    for h in range(nh):
        idx = np.argpartition(-s1[h, :i + 1], kc - 1)[:kc]
        cand[h, idx] = True
    for j in range(nh // gq):
        lo = j * gq
        cand[lo:lo + gq] = cand[lo:lo + gq].any(0)
    return cand


def one_blk(q8, k, qrow, qpos, needle_tok, BLK, a, hd, nh, hkv, gq):
    L = k.shape[1]
    nb = L // BLK
    scale = 1.0 / math.sqrt(hd)
    i = qpos // BLK
    n0, n1 = needle_tok
    need = list(range(n0 // BLK, n1 // BLK + 1))
    s1, s2 = stage_scores(q8, k, BLK, hd, nh, hkv, gq)
    cand = cand_from(s1, a.kmin, a.densI, a.mult, i, nb, nh, gq)
    keep, k_all = select(s1, s2, cand, a.kmin, a.densI, i, nb, nh, gq)
    mass = mass_at(qrow, k, qpos, BLK, hd, nh, hkv, gq, scale)

    visible = np.arange(nb) <= i
    s2v = np.where(visible[None], s2, NEG)
    best = s2v[:, need].max(1, keepdims=True)
    rank = (s2v > best).sum(1) + 1
    keep_m = keep & visible[None]
    rec = (mass * keep_m).sum(1) / np.maximum(mass.sum(1), 1e-12)
    return {
        "blk": BLK, "nb": nb, "k_all": k_all, "dens": float(keep_m.sum() / (nh * visible.sum())),
        "need_mass": float(mass[:, need].sum(1).mean()),
        "cand_hit": float(cand[:, need].any(1).mean()),
        "keep_hit": float(keep_m[:, need].any(1).mean()),
        "mass_recall": float(rec.mean()),
        "rank_med": int(np.median(rank)),
        "rank_pct": float(np.median(rank / (i + 1))),
        "needle_keep_mass": float((mass[:, need] * keep_m[:, need]).sum(1).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--dens", default="020")
    ap.add_argument("--kinds", default="number")
    ap.add_argument("--depths", default="0.1")
    ap.add_argument("--seeds", default="20261111")
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.densI = int(a.dens) * 100

    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    nh, hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    gq = nh // hkv

    P.install(model, "dense", None, a.L, a.kmin, False, qpool="kseg8")
    P.AttnState.capture = {}
    P.AttnState.capture_n = 8

    jobs = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        for kind in a.kinds.split(","):
            for dep in [float(x) for x in a.depths.split(",")]:
                jobs.append((seed, kind, dep))

    results = []
    for seed, kind, dep in jobs:
        ids, needle = P.build_sample(tok, a.L - len(pre_ids), kind, dep, seed, "real")
        if len(ids) != a.L - len(pre_ids):
            ids, needle = P.build_sample(tok, a.L - len(pre_ids) - 1, kind, dep, seed, "real")
        nt = tok(ANS_PREFIX + needle, add_special_tokens=False).input_ids[len(pre_ids):]
        tot = len(ids) + len(pre_ids) + len(nt)
        pad = (-tot) % 128                       # 同时对齐 64 与 128
        ids_p = ids + [tok.eos_token_id] * pad
        x = torch.tensor([ids_p + pre_ids + nt], dtype=torch.long, device=P.DEV)
        qpos = len(ids_p) + len(pre_ids) - 1

        nids = tok(P.NEEDLE_TPL[kind].format(v=needle) + " ",
                   add_special_tokens=False).input_ids
        s0 = next(p for p in range(len(ids_p) - len(nids))
                  if ids_p[p:p + len(nids)] == nids)
        needle_tok = (s0, s0 + len(nids) - 1)

        P.AttnState.capture = {}
        P.AttnState.capture_pos = qpos
        with torch.no_grad():
            model(input_ids=x, use_cache=False, logits_to_keep=1)

        print(f"\n[cfg] seed={seed} {kind} d={dep:.2f} T={x.shape[1]} qpos={qpos} "
              f"needle_tok={needle_tok}", flush=True)
        print(" layer | cand 128/64 | keep 128/64 | recall 128/64 | rankpct 128/64")
        rows = []
        for li in range(len(model.model.layers)):
            q4, k4 = P.AttnState.capture[li]
            # capture 是 BSND：q4 (1,8,nh,hd)、k4 (1,L,hkv,hd)
            q8 = q4[0].permute(1, 0, 2).contiguous().float().cpu().numpy().astype(np.float16)
            kk = k4[0].permute(1, 0, 2).contiguous().float().cpu().numpy().astype(np.float16)
            qrow = q8[:, -1, :]
            r128 = one_blk(q8, kk, qrow, qpos, needle_tok, 128, a, hd, nh, hkv, gq)
            r64 = one_blk(q8, kk, qrow, qpos, needle_tok, 64, a, hd, nh, hkv, gq)
            rows.append({"layer": li, "b128": r128, "b64": r64})
            print(f" {li:5d} | {r128['cand_hit']:.2f}/{r64['cand_hit']:.2f} "
                  f"| {r128['keep_hit']:.2f}/{r64['keep_hit']:.2f} "
                  f"| {r128['mass_recall']:.3f}/{r64['mass_recall']:.3f} "
                  f"| {r128['rank_pct']:.3f}/{r64['rank_pct']:.3f}", flush=True)
            del q4, k4
            P.AttnState.capture[li] = None

        agg = {}
        for key in ("cand_hit", "keep_hit", "mass_recall", "need_mass",
                    "needle_keep_mass", "rank_pct", "dens"):
            v1 = float(np.mean([r["b128"][key] for r in rows]))
            v2 = float(np.mean([r["b64"][key] for r in rows]))
            agg[key] = [round(v1, 4), round(v2, 4), round(v2 - v1, 4)]
        print(json.dumps(agg), flush=True)
        results.append({"seed": seed, "kind": kind, "depth": dep, "qpos": qpos,
                        "needle_tok": list(needle_tok), "needle": needle,
                        "rows": rows, "agg": agg})
        del x
        torch.npu.empty_cache()

    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({"dens": a.densI / 1e4, "mult": a.mult, "jobs": results},
                  open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
