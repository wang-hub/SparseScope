#!/usr/bin/env python3
"""NIAH 的 teacher-forcing 口径：只测「检索」，不掺生成漂移。

对每个样本：context + chat 模板 + 答案前缀（"The secret passcode for the vault is "）
  top1   : 答案首 token 的 argmax 是否等于正确值
  tf_em  : 答案所有 token 的 argmax 是否逐个等于正确值（teacher-forced 精确复制）
  lp     : 正确 passcode 逐 token 平均 logprob

对照组 in_q：把 passcode 直接写在问题里（无检索），验证模型本身的复制能力。

两个工程约束（310P）
  1) PFA 带 atten_mask 时要求 Qs 是 128 的整数倍，因此把 context 长度取成
     L - len(prefix) - len(answer)，使总长恒等于 L。
  2) 不做逐 token decode：每个新 kv_len 都会触发一次 PFA 算子编译（实测一次
     teacher-forcing 样本能打出 45+ 个编译点）。总长固定为 L 后可以完全复用
     已有 4K/16K 算子缓存。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import torch_npu  # noqa: E402

torch.npu.set_device(0)
ANS_PREFIX = "The secret passcode for the vault is:\n"


def sec(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def parse_dens_map(spec, nl, base):
    """'0-17:1000,18-27:3800' -> 长度 nl 的逐层 densI 列表；空串返回 None。"""
    if not spec:
        return None
    arr = [int(base)] * nl
    for part in spec.split(","):
        rng, v = part.split(":")
        lo, hi = rng.split("-") if "-" in rng else (rng, rng)
        if not 200 <= int(v) <= 9000:
            raise SystemExit(f"dens-map 单位是 1e-4：{v} 不在 [200, 9000]（0.02–0.90）")
        for i in range(int(lo), int(hi) + 1):
            arr[i] = int(v)
    return arr


def ans_ids(tok, needle, pre_ids):
    """答案在上下文中的真实 token 序列。

    ANS_PREFIX 以空格结尾，Qwen 会把 "is " 与后续词合并成带前导空格的 token，
    直接 tokenize 裸 needle 会少一个前导空格，导致 top1 恒错。
    """
    full = tok(ANS_PREFIX + needle, add_special_tokens=False).input_ids
    if full[:len(pre_ids)] == pre_ids:
        return full[len(pre_ids):]
    return full


def eval_one(model, tok, ids, needle, pre_ids):
    nt = ans_ids(tok, needle, pre_ids)
    n = len(nt)
    total = len(ids) + len(pre_ids) + n
    pad = (-total) % P.BLK
    if pad:
        ids = ids + [tok.eos_token_id] * pad
    x = torch.tensor([ids + pre_ids + nt], dtype=torch.long, device=P.DEV)
    k = pad + n + 1                       # 覆盖 pred(nt[0]) .. pred(nt[n-1])
    with torch.no_grad():
        lg = model(input_ids=x, use_cache=False, logits_to_keep=k).logits[0].float()
    lp = torch.log_softmax(lg, -1)
    pred = lg[:n].argmax(-1).tolist()
    ok = sum(p == t for p, t in zip(pred, nt))
    return {"top1": pred[0] == nt[0], "tf_em": pred == nt,
            "tok_acc": round(ok / n, 4), "n": n, "n_ok": ok,
            "lp": float(np.mean([float(lp[i, t]) for i, t in enumerate(nt)])),
            "pred": tok.decode(pred), "top5": [tok.decode([int(i)]) for i in lg[0].topk(5).indices]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=P.MODEL,
                    help="模型目录；支持 Qwen2 / Llama 家族（按 config.model_type 分派）")
    ap.add_argument("--mode", default="dense")
    ap.add_argument("--dens", default="010")
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--kinds", default="number,word,uuid")
    ap.add_argument("--seeds", default="20261111",
                    help="逗号分隔；不同 seed 会换 needle 取值与 haystack 偏移，任务数 = kinds×depths×seeds")
    ap.add_argument("--tau-dir", default="/root/tau_calib")
    ap.add_argument("--qpool", default="pool", help="打分变体：pool/kmeanN/tokN/...")
    ap.add_argument("--two-stage", type=int, default=0,
                    help="1 = 两段式：kseg8 候选集 + BlockRerankSelect 精确重排")
    ap.add_argument("--mult", type=int, default=2, help="两段式候选倍率 kc = mult*k")
    ap.add_argument("--dens-map", default="",
                    help="逐层密度覆盖，如 '0-17:1000,18-27:3800'（单位 1e-4，1000 = 密度 0.10）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P.MODEL = a.model

    model, cfg = P.load_model(P.MODEL)
    tok = P.AutoTokenizer.from_pretrained(P.MODEL)
    two_stage = bool(a.two_stage) and a.mode == "sparse"
    tau = (P.load_tau(a.tau_dir, cfg, a.dens)
           if a.mode == "sparse" and not two_stage else None)
    densI_layer = parse_dens_map(a.dens_map, len(model.model.layers), int(a.dens) * 100)
    # P3_BRS_PY=1：两段式改用 python fp32 参考重排（PyRerank），绕过 Ascend C kernel
    brs_cls = P.PyRerank if os.environ.get("P3_BRS_PY") else None
    P.install(model, a.mode, tau, a.L, 4, False, qpool=a.qpool,
              two_stage=two_stage, mult=a.mult, densI=int(a.dens) * 100,
              densI_layer=densI_layer, brs_cls=brs_cls)
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids

    def sample(kind, d, extra=0, seed=20261111):
        """总长恒为 a.L：context 长度扣掉答案前缀/答案/额外后缀的 token 数。"""
        ids, needle = P.build_sample(tok, a.L - len(pre_ids) - extra, kind, d, seed, "real")
        n = len(ans_ids(tok, needle, pre_ids))
        want = a.L - len(pre_ids) - extra - n
        if len(ids) != want:
            ids, needle = P.build_sample(tok, want, kind, d, seed, "real")
        return ids, needle

    seeds = [int(s) for s in a.seeds.split(",")]
    rows = []
    for seed in seeds:
        for kind in a.kinds.split(","):
            for d in [float(x) for x in a.depths.split(",")]:
                ids, needle = sample(kind, d, seed=seed)
                r = eval_one(model, tok, ids, needle, pre_ids)
                r.update({"kind": kind, "depth": d, "seed": seed, "needle": needle})
                rows.append(r)
                print(f"  [{a.mode}] s={seed} {kind:6s} d={d:.2f} top1={r['top1']} tf_em={r['tf_em']} "
                      f"tok_acc={r['tok_acc']:.3f} lp={r['lp']:6.2f} pred={r['pred']!r}", flush=True)

    sec("对照组：passcode 直接写在问题里（无检索）")
    ctrl = []
    for kind in ("number", "uuid"):
        ids, needle = sample(kind, 0.5, seed=seeds[0])
        q = tok(f"\nNote: the passcode is {needle}.", add_special_tokens=False).input_ids
        ids, needle = sample(kind, 0.5, extra=len(q), seed=seeds[0])
        r = eval_one(model, tok, ids + q, needle, pre_ids)
        ctrl.append(r)
        print(f"  [in_q] {kind:6s} top1={r['top1']} tf_em={r['tf_em']} lp={r['lp']:6.2f} "
              f"pred={r['pred']!r}", flush=True)

    n = len(rows)
    n_tok = sum(r["n"] for r in rows)
    n_ok = sum(r["n_ok"] for r in rows)
    by_kind = {}
    for kind in sorted({r["kind"] for r in rows}):
        ks = [r for r in rows if r["kind"] == kind]
        by_kind[kind] = {
            "n": len(ks),
            "n_tok": sum(r["n"] for r in ks),
            "top1": round(sum(r["top1"] for r in ks) / len(ks), 4),
            "tok_acc": round(float(np.mean([r["tok_acc"] for r in ks])), 4),
            "tok_acc_pool": round(sum(r["n_ok"] for r in ks) / max(1, sum(r["n"] for r in ks)), 4),
            "lp": round(float(np.mean([r["lp"] for r in ks])), 4),
        }
    res = {"mode": a.mode, "dens": a.dens, "L": a.L, "n": n, "n_tok": n_tok,
           "depths": [float(x) for x in a.depths.split(",")], "seeds": seeds,
           "two_stage": two_stage, "mult": a.mult, "dens_map": a.dens_map,
           "densI_layer_mean": (round(float(np.mean(densI_layer)) / 1e4, 4)
                                if densI_layer else None),
           "dens_global": round(float(P.AttnState.dens.mean()), 4),
           "sel_ms_total": round(float(np.sum(P.AttnState.t_sel)), 1),
           "rerank_ms_total": round(float(np.sum(P.AttnState.t_rerank)), 1),
           "top1": round(sum(r["top1"] for r in rows) / n, 4),
           "tf_em": round(sum(r["tf_em"] for r in rows) / n, 4),
           "tok_acc": round(float(np.mean([r["tok_acc"] for r in rows])), 4),
           "tok_acc_pool": round(n_ok / max(1, n_tok), 4),
           "lp": round(float(np.mean([r["lp"] for r in rows])), 4),
           "by_kind": by_kind,
           "ctrl_top1": round(sum(r["top1"] for r in ctrl) / len(ctrl), 4),
           "ctrl_tf_em": round(sum(r["tf_em"] for r in ctrl) / len(ctrl), 4),
           "ctrl_tok_acc": round(float(np.mean([r["tok_acc"] for r in ctrl])), 4),
           "rows": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
        print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
