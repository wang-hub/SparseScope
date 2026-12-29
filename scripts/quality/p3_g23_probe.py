#!/usr/bin/env python3
"""G2-3 误差归因：短木板任务（uuid/number × 早深度）的逐层选块归因。

36 任务两段式结果里，唯一显著退化的桶是 depth=0.10（Δlp -0.82，CI 上界 -0.003）
与 uuid（Δlp -0.24）。本脚本回答一个具体问题：
    这些损失是「stage1 候选集没把 needle 块选进来」，还是「选进来了但同密度下的
    信息损失」？

做法
    构造与 p3_niah_tf 完全相同的样本，跑一次两段式 sparse forward；
    在 BlockRerankSelect 的调用点截获每层的 qT/kT/cand/keep，对「预测答案首 token
    的那个 query 位置」逐层计算：
      need_mass   : 稠密口径下 needle 块占该 query 注意力的比例（逐 head）
      cand_hit    : stage1 候选集包含 needle 块的 head 比例
      keep_hit    : stage2 keep 包含 needle 块的 head 比例
      mass_recall : keep 覆盖的真实注意力质量
      rank        : needle 块在该层 stage2 精确分数中的名次（中位数）
      dens        : 该 query 行的实际块密度
    逐层输出后可以看清「哪一层、哪个 head、丢了多少质量」。

用法（容器内，已 source set_env.sh）
    python3 p3_g23_probe.py --dens 020 --kind uuid --depth 0.10 --seed 20261111 \
        --out /root/p3/g23_probe_uuid_d010.json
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


class ProbeBRS:
    """包住 BlockRerankSelect：不改数值，只额外算每层的 needle 归因。"""

    def __init__(self, inner, qpos, need_blk, scale):
        self.inner = inner
        self.qpos = qpos
        self.need = need_blk
        self.scale = scale
        self.rows = []

    def __call__(self, qT, kT, cand, cfg):
        keep, score = self.inner(qT, kT, cand, cfg)
        li = len(self.rows)
        nh, L, hd = qT.shape
        hkv = kT.shape[0]
        g = nh // hkv
        qrow = self.qpos // P.BQ

        qf = qT[:, self.qpos, :].float()                    # (nh, hd)
        sc = torch.full((nh, L), -torch.inf, dtype=torch.float32, device=qT.device)
        for j in range(hkv):
            s = qf[j * g:(j + 1) * g] @ kT[j].float().T     # (g, L)
            sc[j * g:(j + 1) * g] = s
        sc[:, self.qpos + 1:] = -torch.inf
        p = torch.softmax(sc * self.scale, -1)
        nb = L // P.BLK
        mass = p.view(nh, nb, P.BLK).sum(-1)                # (nh, nb)

        keep_row = keep[:, qrow, :] > 0.5                   # (nh, nb)
        cand_row = cand[:, qrow, :] > 0.5
        need = torch.tensor(self.need, dtype=torch.long, device=qT.device)

        need_mass = mass[:, need].sum(1)
        hit_keep = keep_row[:, need].any(1)
        hit_cand = cand_row[:, need].any(1)
        rec = (mass * keep_row).sum(1)

        # needle 块在 stage2 分数中的名次（只在本行可见块内比较）
        qlast = min(self.qpos, L - 1) // P.BLK
        srow = score[:, qrow, :].clone()
        srow[:, qlast + 1:] = -torch.inf
        best = srow[:, need].amax(1, keepdim=True)
        rank = (srow > best).sum(1) + 1

        self.rows.append({
            "layer": li,
            "dens": round(float(keep_row.float().mean()), 4),
            "need_mass_mean": round(float(need_mass.mean()), 4),
            "need_mass_max": round(float(need_mass.max()), 4),
            "keep_hit": round(float(hit_keep.float().mean()), 4),
            "cand_hit": round(float(hit_cand.float().mean()), 4),
            "mass_recall": round(float(rec.mean()), 4),
            "rank_med": int(rank.median()),
            "rank_p90": int(rank.float().quantile(0.9)),
            # 丢质量的 head 里，needle 块本身占多少
            "loss": round(float((need_mass * (~hit_keep).float()).sum()), 4),
        })
        return keep, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--dens", default="020")
    ap.add_argument("--kinds", default="uuid,number")
    ap.add_argument("--depths", default="0.1,0.25")
    ap.add_argument("--seeds", default="20261111,20261112")
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--dens-map", default="",
                    help="逐层密度覆盖，如 '0-17:1000,18-27:3800'（单位 1e-4）")
    ap.add_argument("--blk", type=int, default=128,
                    help="块粒度；128=部署口径（走 BlockRerankSelect），64 走 PyRerank")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.blk != 128:
        P.set_block(a.blk)
        print(f"[blk] {a.blk}（python PyRerank，非部署口径）", flush=True)

    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    densI = int(a.dens) * 100
    densI_layer = None
    if a.dens_map:
        densI_layer = [densI] * len(model.model.layers)
        for part in a.dens_map.split(","):
            rng, v = part.split(":")
            lo, hi = rng.split("-") if "-" in rng else (rng, rng)
            for i in range(int(lo), int(hi) + 1):
                densI_layer[i] = int(v)
    P.install(model, "sparse", None, a.L, a.kmin, False, qpool="kseg8",
              two_stage=True, mult=a.mult, densI=densI, densI_layer=densI_layer,
              brs_cls=(P.PyRerank if a.blk != 128 else None))
    brs = P.AttnState.brs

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
        pad = (-(len(ids) + len(pre_ids) + len(nt))) % P.BLK
        ids_p = ids + [tok.eos_token_id] * pad
        x = torch.tensor([ids_p + pre_ids + nt], dtype=torch.long, device=P.DEV)
        qpos = len(ids_p) + len(pre_ids) - 1

        nids = tok(P.NEEDLE_TPL[kind].format(v=needle) + " ",
                   add_special_tokens=False).input_ids
        s0 = next(p for p in range(len(ids_p) - len(nids))
                  if ids_p[p:p + len(nids)] == nids)
        need_blk = list(range(s0 // P.BLK, (s0 + len(nids) - 1) // P.BLK + 1))

        probe = ProbeBRS(brs, qpos, need_blk, 1.0 / math.sqrt(
            getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)))
        P.AttnState.brs = probe
        print(f"\n[cfg] seed={seed} {kind} d={dep:.2f} T={x.shape[1]} qpos={qpos} "
              f"needle_blk={need_blk}", flush=True)
        import time as _t
        _t0 = _t.time()
        with torch.no_grad():
            model(input_ids=x, use_cache=False, logits_to_keep=1)
        _dt = _t.time() - _t0
        P.AttnState.brs = brs
        print(f"[time] forward={_dt:.0f}s sel={sum(P.AttnState.t_sel):.0f}ms "
              f"rerank={sum(P.AttnState.t_rerank):.0f}ms", flush=True)
        rows = probe.rows
        agg = {
            "need_mass_mean": round(float(np.mean([r["need_mass_mean"] for r in rows])), 4),
            "keep_hit": round(float(np.mean([r["keep_hit"] for r in rows])), 4),
            "cand_hit": round(float(np.mean([r["cand_hit"] for r in rows])), 4),
            "mass_recall": round(float(np.mean([r["mass_recall"] for r in rows])), 4),
            "dens": round(float(np.mean([r["dens"] for r in rows])), 4),
            "loss_total": round(float(sum(r["loss"] for r in rows)), 4),
        }
        print(" layer  dens  need_m  keep  cand  recall  rank  loss")
        for r in rows:
            print(f" {r['layer']:5d} {r['dens']:.3f} {r['need_mass_mean']:.4f} "
                  f"{r['keep_hit']:.2f} {r['cand_hit']:.2f} {r['mass_recall']:.3f} "
                  f"{r['rank_med']:5d} {r['loss']:.4f}")
        print(json.dumps(agg), flush=True)
        results.append({"L": x.shape[1], "qpos": qpos, "blk": a.blk, "dens": densI / 1e4,
                        "mult": a.mult, "kind": kind, "depth": dep, "seed": seed,
                        "needle_blk": need_blk, "needle": needle,
                        "rows": rows, "agg": agg})
        del x
        torch.npu.empty_cache()

    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({"dens": densI / 1e4, "mult": a.mult, "jobs": results},
                  open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
