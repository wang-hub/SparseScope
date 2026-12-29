#!/usr/bin/env python3
"""统一评测骨架（P4）：任务 / 选择器 / 评分三层解耦。

    python3 p4_harness.py --task niah --selector dense --model <path> --L 16384 --out out.jsonl

任务（--task）
    niah        : 单针检索，teacher-forcing 口径；dense 与 p3_niah_tf.py 逐位一致（回归锚点）
    multineedle : 多针检索（--needles 2/4/8），答案按出现顺序列出，判全针命中
    ruler       : RULER 子集，JSONL {task, context, question, answers[]}
    longbench2  : LongBench v2 ≤16K 子集，JSONL {context, question, options[4], answer}
    ppl         : 长文 PPL，JSONL {text} 或 .txt

选择器（--selector）
    dense        : 稠密 PFA（基线）
    twostage     : kseg8 候选集 + BlockRerankSelect（本文方案）
    single       : 单段 kseg8 + τ（历史对照，需 tau 表）
    quest/infllm/moba/xattn/static/random/oracle : p4_selectors 的同类方法

输出
    --out 指定的 JSONL（每任务一行）+ 同名 .summary.json
    统一字段：tok_acc/tf_em/top1/lp/ppl、dens_global、needle_hit/cand_hit/mass_recall、
              sel_ms_per_layer、e2e_ms

工程约束（310P）
    PFA 带 atten_mask 时要求 Qs 是 128 的整数倍，所有样本都补齐到 128 的整数倍，
    且总长固定为 --L，保证算子缓存复用（不逐样本重编译）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import zlib

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, "/root/p3_src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p3_model_run as P  # noqa: E402
import p4_selectors as SEL  # noqa: E402
import p3_niah_tf as T  # noqa: E402
import torch_npu  # noqa: E402

torch.npu.set_device(0)
ANS_PREFIX = T.ANS_PREFIX
NIAH_DEPTHS = "0.1,0.25,0.5,0.65,0.8,0.9"
NIAH_SEEDS = "20261111,20261112"


# ---------------------------------------------------------------- 命中率记录
class KeepRec:
    """逐 head 记录 keep 表，并顺带算 needle 命中与真实注意力质量召回。

    指标定义与 p3_needle_recall.py 一致：取「最后一个真实 token」所在 query 行，
    needle_hit = 该行 keep 是否覆盖 needle 块；mass_recall = 该行真实 attention
    质量落在 keep 块内的比例。cand_hit 只在两段式（有候选集）时有值。
    """

    def __init__(self):
        self.active = False
        self.q4 = None
        self.k4 = None
        self.li = -1
        self.nh = 0
        self.g = 1
        self.needle_blocks = []
        self.last_row = 0
        self.cand = None
        self.keeps = []
        self.hits = []
        self.cand_hits = []
        self.masses = []
        self._kcache = {}

    def start(self, nh, g, needle_blocks, last_row):
        self.nh, self.g = int(nh), int(g)
        self.needle_blocks = list(needle_blocks)
        self.last_row = int(last_row)
        self.keeps, self.hits, self.cand_hits, self.masses = [], [], [], []
        self.cand = None
        self._kcache = {}
        self.active = True

    def stop(self):
        self.active = False
        self.q4 = self.k4 = self.cand = None

    def on_qkv(self, li, q4, k4):
        if not self.active:
            return
        if li != self.li:
            self.li, self._kcache = li, {}
        self.q4, self.k4 = q4, k4

    def on_cand(self, cand):
        if self.active:
            self.cand = cand

    def on_keep(self, keep):
        if not self.active:
            return
        h = len(self.keeps) % self.nh
        self.keeps.append(keep)
        if not self.needle_blocks:
            return
        qrow = min(self.last_row // P.BLK, keep.shape[0] - 1)
        rowk = keep[qrow]
        self.hits.append(bool(rowk[self.needle_blocks].any()))
        if self.cand is not None:
            self.cand_hits.append(bool(self.cand[h, qrow][self.needle_blocks].any()))
        self.masses.append(self._mass(h, rowk))

    def _mass(self, h, rowk):
        last = self.last_row
        kvh = h // self.g
        kf = self._kcache.get(kvh)
        if kf is None:
            kf = self.k4[0, :, kvh, :].float()
            self._kcache[kvh] = kf
        q = self.q4[0, last, h, :].float()
        logit = (kf @ q) / math.sqrt(q.shape[-1])
        w = torch.softmax(logit[:last + 1], 0).float().cpu().numpy()
        sel = np.zeros(last + 1, bool)
        for j in np.where(rowk[:last // P.BLK + 1])[0]:
            sel[j * P.BLK:min((j + 1) * P.BLK, last + 1)] = True
        return float(w[sel].sum())

    def stats(self):
        if not self.keeps:
            return {"needle_hit": None, "cand_hit": None, "mass_recall": None}
        return {
            "needle_hit": round(float(np.mean(self.hits)), 4) if self.hits else None,
            "cand_hit": round(float(np.mean(self.cand_hits)), 4) if self.cand_hits else None,
            "mass_recall": round(float(np.mean(self.masses)), 4) if self.masses else None,
        }


REC = KeepRec()
_ORIG_HEAD_MASK = P.head_mask
_ORIG_CAND = P.cand_from_scores


def _patched_head_mask(keep, L, tok_causal=None):
    REC.on_keep(keep)
    return _ORIG_HEAD_MASK(keep, L, tok_causal)


def _patched_cand(s_all, densI, k_min, mult, group):
    cand = _ORIG_CAND(s_all, densI, k_min, mult, group)
    REC.on_cand(cand)
    return cand


P.head_mask = _patched_head_mask
P.cand_from_scores = _patched_cand


# ---------------------------------------------------------------- 打分
def answer_ids(tok, ans_text, pre_ids, prefix=ANS_PREFIX):
    """答案 token 序列；与 p3_niah_tf.ans_ids 同口径（前缀里的空格会并入首个 token）。"""
    full = tok(prefix + ans_text, add_special_tokens=False).input_ids
    if full[:len(pre_ids)] == pre_ids:
        return full[len(pre_ids):]
    return full


def lf_last(ids, pre_ids, ans_text, tok, prefix=ANS_PREFIX):
    """返回 (补齐到 128 倍数的总长, 最后一个真实 token 的下标)。"""
    n = len(answer_ids(tok, ans_text, pre_ids, prefix))
    total = len(ids) + len(pre_ids) + n
    return total + (-total) % P.BLK, total - 1


def tf_score(model, tok, ids, ans_text, pre_ids, prefix=ANS_PREFIX):
    """teacher-forcing：把答案前缀+答案接在样本后，逐 token 判 argmax 与 logprob。"""
    nt = answer_ids(tok, ans_text, pre_ids, prefix)
    n = len(nt)
    total = len(ids) + len(pre_ids) + n
    pad = (-total) % P.BLK
    if pad:
        ids = ids + [tok.eos_token_id] * pad
    x = torch.tensor([ids + pre_ids + nt], dtype=torch.long, device=P.DEV)
    k = pad + n + 1
    t0 = time.perf_counter()
    with torch.no_grad():
        lg = model(input_ids=x, use_cache=False, logits_to_keep=k).logits[0].float()
    torch.npu.synchronize()
    e2e = (time.perf_counter() - t0) * 1000.0
    lp = torch.log_softmax(lg, -1)
    pred = lg[:n].argmax(-1).tolist()
    ok = sum(p == t for p, t in zip(pred, nt))
    return {"top1": bool(pred[0] == nt[0]), "tf_em": bool(pred == nt),
            "tok_acc": round(ok / n, 4), "n": n, "n_ok": ok,
            "lp": float(np.mean([float(lp[i, t]) for i, t in enumerate(nt)])),
            "pred": tok.decode(pred), "e2e_ms": round(e2e, 1), "Lf": x.shape[1]}


def option_lp(model, tok, prefix_ids, opt_text):
    """四选一：option 文本在 prefix 之后的 teacher-forced 平均 logprob。"""
    nt = tok(opt_text, add_special_tokens=False).input_ids
    ids = prefix_ids + nt
    pad = (-len(ids)) % P.BLK
    if pad:
        ids = ids + [tok.eos_token_id] * pad
    x = torch.tensor([ids], dtype=torch.long, device=P.DEV)
    # logits_to_keep 取的是「末尾 k 个」位置：要多留 1 个位置来预测首个 option token
    k = pad + len(nt) + 1
    with torch.no_grad():
        lg = model(input_ids=x, use_cache=False, logits_to_keep=k).logits[0].float()
    lp = torch.log_softmax(lg, -1)
    vals = [float(lp[i, t]) for i, t in enumerate(nt)]
    return float(np.mean(vals)), x.shape[1]


def ppl_nll(model, ids):
    """长文 PPL：整段前向取 hidden states，再分块过 lm_head，避免 16K×151k logits 撑爆显存。

    Qwen2Model.forward 返回的 last_hidden_state 已经过 final norm，不能再 norm 一次
    （RMSNorm 不幂等，二次归一化会把 PPL 抬高数倍）。
    """
    x = torch.tensor([ids], dtype=torch.long, device=P.DEV)
    with torch.no_grad():
        o = model.model(input_ids=x, use_cache=False)
    h = (o[0] if isinstance(o, (tuple, list)) else o.last_hidden_state)[0]
    del o
    L = h.shape[0]
    tot, n = 0.0, 0
    ch = 256
    for i in range(0, L - 1, ch):
        j = min(i + ch, L - 1)
        lg = model.lm_head(h[i:j])
        lp = torch.log_softmax(lg.float(), -1)
        tgt = x[0, i + 1:j + 1]
        tot += float(-lp.gather(1, tgt[:, None]).sum())
        n += j - i
        del lg, lp
    return tot, n


# ---------------------------------------------------------------- 任务构造
def sample_niah(tok, L, kind, d, extra=0, seed=20261111):
    """与 p3_niah_tf.main().sample 逐字一致：总长恒为 L。"""
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    ids, needle = P.build_sample(tok, L - len(pre_ids) - extra, kind, d, seed, "real")
    n = len(T.ans_ids(tok, needle, pre_ids))
    want = L - len(pre_ids) - extra - n
    if len(ids) != want:
        ids, needle = P.build_sample(tok, want, kind, d, seed, "real")
    return ids, needle


def sample_multi(tok, L, kind, n_needle, seed):
    """多针：needle 在正文里等距插入，答案按出现顺序列出。"""
    rng = random.Random(seed)
    needles = [P.gen_needle(kind, rng) for _ in range(n_needle)]
    q = ("\n\nQuestion: List the secret passcodes for the vault mentioned in the text above, "
         "in the order they appear, separated by single spaces. "
         "Answer with the passcodes only, no explanation.")
    msgs = [{"role": "user", "content": "@@DOC@@" + q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre, post = text.split("@@DOC@@")
    pre_ids = tok(pre, add_special_tokens=False).input_ids
    post_ids = tok(post, add_special_tokens=False).input_ids
    ans = " ".join(needles)
    ans_ids = answer_ids(tok, ans, pre_ids)
    nd_ids = [tok(P.NEEDLE_TPL[kind].format(v=v) + " ", add_special_tokens=False).input_ids
              for v in needles]
    body_len = L - len(pre_ids) - len(post_ids) - sum(len(x) for x in nd_ids) - len(ans_ids)
    total = L
    body_len += (-total) % P.BLK
    if body_len < 512:
        raise SystemExit(f"L={L} 太小，放不下 {n_needle} 个 needle")
    pool = P.real_pool(tok, body_len + 1024)
    off = rng.randrange(0, len(pool) - body_len)
    body = pool[off:off + body_len]
    seg = body_len // (n_needle + 1)
    ids = list(pre_ids)
    at = 0
    for i, nd in enumerate(nd_ids):
        cut = seg * (i + 1)
        ids += body[at:cut] + nd
        at = cut
    ids += body[at:] + post_ids
    return ids, needles, ans


def needle_blocks(tok, ids, needle_text):
    """needle 覆盖的块号区间；找不到返回 []。"""
    nids = tok(needle_text + " ", add_special_tokens=False).input_ids
    for p in range(len(ids) - len(nids) + 1):
        if ids[p:p + len(nids)] == nids:
            return list(range(p // P.BLK, (p + len(nids) - 1) // P.BLK + 1))
    return []


def load_jsonl(path):
    if not os.path.exists(path):
        raise SystemExit(f"缺少数据文件：{path}（--data-dir 下按 README 的字段格式准备）")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fit_ids(tok, ids, L):
    """把序列裁/补到恰好 L 个 token（头部截断）。

    不足时不能用 eos 填充：Qwen 系把 <|endoftext|> 当硬边界，几百个 eos 前缀会让
    模型读不到正文（实测 RULER 16K 由 EM=1 掉到 tok_acc=0.14）。改为把正文头部
    自然重复一遍补齐，语义上等价于「同一文档的开头再出现一次」。
    """
    if len(ids) > L:
        return ids[len(ids) - L:]
    if len(ids) < L:
        if not ids:
            raise ValueError("empty ids")
        pad = L - len(ids)
        return (ids * ((pad + len(ids) - 1) // len(ids)))[:pad] + ids
    return ids


# ---------------------------------------------------------------- 主流程
def build_install(args, model, cfg, densI, densI_layer):
    sel = args.selector
    if sel == "dense":
        P.install(model, "dense", None, args.L, args.k_min, False, qpool=args.qpool)
    elif sel == "single":
        tau = P.load_tau(args.tau_dir, cfg, args.dens)
        P.install(model, "sparse", tau, args.L, args.k_min, False, qpool=args.qpool,
                  densI=densI, densI_layer=densI_layer)
    elif sel == "twostage":
        P.install(model, "sparse", None, args.L, args.k_min, False, qpool=args.qpool,
                  two_stage=True, mult=args.mult, densI=densI, densI_layer=densI_layer)
    else:
        fn = SEL.make_selector(sel)
        P.install(model, "sparse", None, args.L, args.k_min, False, qpool=args.qpool,
                  selector=fn, densI=densI, densI_layer=densI_layer)
    # dense 路径不记录 keep：避免 keep_hook 持有各层 q4 引用（16K 下约 3.3 GB）
    P.AttnState.keep_hook = REC.on_qkv if sel != "dense" else None


def run_row(args, model, tok, task, sid, meta, score_fn, Lf):
    """跑一个任务：前向（由 score_fn 内部触发）+ 汇总指标。"""
    t0 = time.perf_counter()
    r = score_fn()
    torch.npu.synchronize()
    wall = (time.perf_counter() - t0) * 1000.0
    st = P.AttnState
    rec = REC.stats()
    sparse = st.mode != "dense"
    row = {"task": task, "selector": args.selector, "model": os.path.basename(args.model),
           "L": args.L, "dens": args.dens, "id": sid}
    row.update(meta)
    row.update({k: r.get(k) for k in ("top1", "tf_em", "tok_acc", "lp", "pred") if k in r})
    if "ppl" in r:
        row["ppl"] = r["ppl"]
    row["e2e_ms"] = round(r.get("e2e_ms", wall), 1)
    row["Lf"] = Lf
    if sparse:
        row["dens_global"] = round(float(st.dens.mean()), 4)
        row["sel_ms_per_layer"] = round(float(np.mean(st.t_sel)), 3)
        row.update(rec)
        if st.two_stage:
            row["rerank_ms_per_layer"] = round(float(np.mean(st.t_rerank)), 3)
    else:
        row["dens_global"] = None
        row["sel_ms_per_layer"] = None
    print(f"  [{args.selector:9s}] {task:11s} {sid} "
          f"tok_acc={row.get('tok_acc')} lp={row.get('lp')} "
          f"dens={row['dens_global']} hit={row.get('needle_hit')}", flush=True)
    return row


def task_niah(args, model, tok):
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for seed in seeds:
        for kind in args.kinds.split(","):
            for d in [float(x) for x in args.depths.split(",")]:
                ids, needle = sample_niah(tok, args.L, kind, d, seed=seed)
                blk = needle_blocks(tok, ids, P.NEEDLE_TPL[kind].format(v=needle))
                Lf, last = lf_last(ids, pre_ids, needle, tok)
                REC.start(model.config.num_attention_heads,
                          model.config.num_attention_heads // model.config.num_key_value_heads,
                          blk, last)
                sid = f"{kind}_d{d}_s{seed}"
                rows.append(run_row(
                    args, model, tok, "niah", sid,
                    {"kind": kind, "depth": d, "seed": seed, "needle": needle},
                    lambda: T.eval_one(model, tok, ids, needle, pre_ids), Lf))
                REC.stop()
    return rows


def task_multineedle(args, model, tok):
    pre_ids = tok(ANS_PREFIX, add_special_tokens=False).input_ids
    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        for kind in args.kinds.split(","):
            for n in [int(x) for x in args.needles.split(",")]:
                ids, needles, ans = sample_multi(tok, args.L, kind, n, seed)
                blk = []
                for v in needles:
                    blk += needle_blocks(tok, ids, P.NEEDLE_TPL[kind].format(v=v))
                Lf, last = lf_last(ids, pre_ids, ans, tok)
                REC.start(model.config.num_attention_heads,
                          model.config.num_attention_heads // model.config.num_key_value_heads,
                          sorted(set(blk)), last)
                sid = f"{kind}_n{n}_s{seed}"
                rows.append(run_row(
                    args, model, tok, "multineedle", sid,
                    {"kind": kind, "n_needle": n, "seed": seed, "needles": needles},
                    lambda: tf_score(model, tok, ids, ans, pre_ids), Lf))
                REC.stop()
    return rows


def task_ruler(args, model, tok):
    off = int(getattr(args, "offset", 0) or 0)
    allrows = load_jsonl(os.path.join(args.data_dir, "ruler.jsonl"))
    rows = allrows[off: off + args.max_samples]
    prefix = "Answer: "
    pre_ids = tok(prefix, add_special_tokens=False).input_ids
    out = []
    for i, r in enumerate(rows):
        ctx = tok(r["context"], add_special_tokens=False).input_ids
        q = tok("\n\nQuestion: " + r["question"] + "\n", add_special_tokens=False).input_ids
        ans = r["answers"][0]
        nt = answer_ids(tok, ans, pre_ids, prefix)
        ids = fit_ids(tok, ctx + q, args.L - len(pre_ids) - len(nt))
        REC.start(model.config.num_attention_heads,
                  model.config.num_attention_heads // model.config.num_key_value_heads, [], 0)
        out.append(run_row(
            args, model, tok, "ruler", f"{r.get('task','ruler')}_{off + i}",
            {"subtask": r.get("task"), "answer": ans},
            lambda: tf_score(model, tok, ids, ans, pre_ids, prefix), args.L))
        REC.stop()
    return out


def task_longbench2(args, model, tok):
    off = int(getattr(args, "offset", 0) or 0)
    allrows = load_jsonl(os.path.join(args.data_dir, "longbench2.jsonl"))
    rows = allrows[off: off + args.max_samples]
    out = []
    for i, r in enumerate(rows):
        opts = r["options"]
        ctx = tok(r["context"], add_special_tokens=False).input_ids
        head = tok("\n\nQuestion: " + r["question"] + "\nAnswer: ", add_special_tokens=False).input_ids
        REC.start(model.config.num_attention_heads,
                  model.config.num_attention_heads // model.config.num_key_value_heads, [], 0)
        lps, t0 = [], time.perf_counter()
        for o in opts:
            # 逐选项把 context 截到「恰好 L - head - option」，总长恒为 L：四条序列同一形状，
            # 只编译一次算子；不在问题与选项之间插 eos 填充。
            room = args.L - len(head) - len(tok(o, add_special_tokens=False).input_ids)
            if room < 256:
                raise SystemExit(f"L={args.L} 放不下该样本的 context+option")
            prefix = fit_ids(tok, ctx, room) + head
            v, _ = option_lp(model, tok, prefix, o)
            lps.append(v)
        torch.npu.synchronize()
        e2e = (time.perf_counter() - t0) * 1000.0
        pick = int(np.argmax(lps))
        gold = r["answer"]
        gold_idx = (ord(gold) - ord("A")) if isinstance(gold, str) and len(gold) == 1 else int(gold)
        out.append(run_row(
            args, model, tok, "longbench2", f"{r.get('id', i)}",
            {"subtask": r.get("task"), "n_opt": len(opts), "lps": [round(x, 4) for x in lps]},
            lambda: {"tok_acc": float(pick == gold_idx), "tf_em": bool(pick == gold_idx),
                     "top1": bool(pick == gold_idx), "lp": float(np.max(lps)),
                     "pred": "ABCD"[pick], "e2e_ms": round(e2e, 1)}, args.L))
        REC.stop()
    return out


def task_ppl(args, model, tok):
    path = os.path.join(args.data_dir, "ppl.jsonl")
    if os.path.exists(path):
        texts = [r["text"] for r in load_jsonl(path)]
    else:
        texts = []
        d = os.path.join(args.data_dir, "ppl")
        for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if n.endswith(".txt"):
                texts.append(open(os.path.join(d, n), encoding="utf-8", errors="ignore").read())
        if not texts:
            raise SystemExit(f"缺少 PPL 数据：{path} 或 {d}/*.txt")
    off = int(getattr(args, "offset", 0) or 0)
    texts = texts[off: off + args.max_samples]
    maxw = int(getattr(args, "ppl_max_win", 2) or 0)
    out = []
    for i, t in enumerate(texts):
        ids = tok(t, add_special_tokens=False).input_ids
        nwin_total = len(ids) // args.L
        if nwin_total == 0:
            continue
        if maxw and nwin_total > maxw:
            wins = sorted(set(int(round(x)) for x in np.linspace(0, nwin_total - 1, maxw)))
        else:
            wins = list(range(nwin_total))
        nll, ntok, t0 = 0.0, 0, time.perf_counter()
        dens_acc, sel_acc = [], []
        for w in wins:
            a, b = w * args.L, (w + 1) * args.L
            REC.start(model.config.num_attention_heads,
                      model.config.num_attention_heads // model.config.num_key_value_heads, [], 0)
            a_nll, a_n = ppl_nll(model, ids[a:b])
            nll += a_nll
            ntok += a_n
            if P.AttnState.mode != "dense":
                dens_acc.append(float(P.AttnState.dens.mean()))
                sel_acc.append(float(np.mean(P.AttnState.t_sel)))
            REC.stop()
        torch.npu.synchronize()
        e2e = (time.perf_counter() - t0) * 1000.0
        ppl = float(math.exp(nll / max(1, ntok)))
        row = run_row(
            args, model, tok, "ppl", f"doc{off + i}",
            {"n_win": len(wins), "n_win_total": nwin_total, "n_tok": ntok, "nll": round(nll, 2)},
            lambda: {"ppl": round(ppl, 4), "lp": round(-nll / max(1, ntok), 4),
                     "e2e_ms": round(e2e, 1)}, args.L)
        # 多窗口时按窗口均值汇报密度/选择耗时（run_row 只能看到最后一个窗口）
        if dens_acc:
            row["dens_global"] = round(float(np.mean(dens_acc)), 4)
            row["sel_ms_per_layer"] = round(float(np.mean(sel_acc)), 3)
        out.append(row)
    return out


def summarize(args, rows):
    keys = ("top1", "tf_em", "tok_acc", "lp", "ppl", "needle_hit", "cand_hit",
            "mass_recall", "dens_global", "sel_ms_per_layer", "e2e_ms")
    s = {"task": args.task, "selector": args.selector, "model": os.path.basename(args.model),
         "L": args.L, "dens": args.dens, "n": len(rows)}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            s[k] = round(float(np.mean(v)), 4)
    if args.task in ("niah", "multineedle"):
        by_kind = {}
        for kind in sorted({r["kind"] for r in rows}):
            ks = [r for r in rows if r["kind"] == kind]
            by_kind[kind] = {k: round(float(np.mean([x[k] for x in ks])), 4)
                             for k in ("tok_acc", "lp", "needle_hit") if ks[0].get(k) is not None}
        s["by_kind"] = by_kind
        if args.task == "niah":
            by_d = {}
            for d in sorted({r["depth"] for r in rows}):
                ks = [r for r in rows if r["depth"] == d]
                by_d[str(d)] = round(float(np.mean([x["tok_acc"] for x in ks])), 4)
            s["tok_acc_by_depth"] = by_d
    return s


TASKS = {"niah": task_niah, "multineedle": task_multineedle, "ruler": task_ruler,
         "longbench2": task_longbench2, "ppl": task_ppl}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--task", choices=sorted(TASKS), default="niah")
    ap.add_argument("--selector", default="dense",
                    help="dense/twostage/single/quest/infllm/moba/xattn/static/sinks/random/oracle")
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--dens", default="020", help="目标密度（×100），如 020 = 0.20")
    ap.add_argument("--dens-map", default="", help="逐层密度覆盖，如 '0-17:1000,18-27:3800'")
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--mult", type=int, default=2, help="两段式候选倍率 kc = mult*k")
    ap.add_argument("--qpool", default="kseg8", help="单段/两段式 stage1 打分变体")
    ap.add_argument("--tau-dir", default="/root/tau_calib")
    ap.add_argument("--seeds", default=NIAH_SEEDS)
    ap.add_argument("--depths", default=NIAH_DEPTHS)
    ap.add_argument("--kinds", default="number,word,uuid")
    ap.add_argument("--needles", default="2,4,8", help="multineedle 的针数")
    ap.add_argument("--data-dir", default="/root/p4_data")
    ap.add_argument("--ppl-max-win", type=int, default=2,
                    help="PPL 每文档最多取多少个 16K 窗口（0=全部），跨文档等距抽样")
    ap.add_argument("--offset", type=int, default=0,
                    help="数据起始下标（分块到独立进程，规避长上下文复位）")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.max_samples <= 0:
        args.max_samples = 10 ** 9
    P.MODEL = args.model

    model, cfg = P.load_model(args.model)
    tok = P.AutoTokenizer.from_pretrained(args.model)
    densI = int(args.dens) * 100
    densI_layer = T.parse_dens_map(args.dens_map, len(model.model.layers), densI)
    build_install(args, model, cfg, densI, densI_layer)
    P.mark(f"harness task={args.task} selector={args.selector} L={args.L} dens={args.dens} "
           f"qpool={args.qpool} k_min={args.k_min} mult={args.mult}")

    rows = TASKS[args.task](args, model, tok)
    s = summarize(args, rows)
    print(json.dumps(s, indent=1, ensure_ascii=False), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(args.out.replace(".jsonl", "") + ".summary.json", "w", encoding="utf-8") as f:
            json.dump({"summary": s, "rows": rows}, f, indent=1, ensure_ascii=False)
        P.mark(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
