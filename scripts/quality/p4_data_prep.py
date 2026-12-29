#!/usr/bin/env python3
"""P4 任务数据准备：RULER 16K / LongBench-v2 ≤16K / PG-19 PPL。

    HF_ENDPOINT=https://hf-mirror.com python3 p4_data_prep.py --out /root/p4_data

产物
    <out>/ruler.jsonl      {task, context, question, answers[]}
    <out>/longbench2.jsonl {id, task, domain, difficulty, context, question, options[4], answer}
    <out>/ppl/*.txt        PG-19 测试集长文（每篇 ≥ --ppl-min-tokens）

数据来源
    simonjegou/ruler        16384/test-00000-of-00001.parquet（RULER 官方生成的 16K 子集）
    zai-org/LongBench-v2    data.json（503 道四选一，本地按 token 长度过滤到 ≤16K）
    emozilla/pg19           data/test-*.parquet（100 本测试书，取前 N 本长文）
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

# simonjegou/ruler 16K 的真实任务码；cwe/fwe/niah_multikey_2/3 的 context 超过 16K
# 会被 fit_ids 从头部截断（可能切掉 needle），因此默认不纳入 16K 评测集。
RULER_TASKS = ("niah_single_1", "niah_single_2", "niah_single_3",
               "niah_multikey_1", "niah_multiquery", "niah_multivalue",
               "qa_1", "qa_2", "vt")

QSPLIT = re.compile(r"\n\s*Question\s*:", re.I)


def norm_ruler(df, per_task, tasks, tok=None, max_ctx=0):
    """把 RULER 行归一成 {task, context, question, answers, ctx_tok}。

    simonjegou/ruler 的 16K parquet 已拆好列（context/question/answer），
    官方原始 jsonl 则是单列 input；两种都支持。

    max_ctx>0 时按 tokenizer 精确长度过滤，保证 context+prompt+answer 能塞进 16K。
    """
    rows, dropped, dropped_len = [], 0, 0
    cnt = Counter()
    split_cols = {"context", "question", "answer"}.issubset(df.columns)
    for _, r in df.iterrows():
        task = str(r.get("task", ""))
        if tasks and task not in tasks:
            continue
        if cnt[task] >= per_task:
            continue
        if split_cols:
            ctx, q = str(r["context"]), str(r["question"])
            outs = r["answer"]
        else:
            text = str(r.get("input", ""))
            m = list(QSPLIT.finditer(text))
            if not m:
                dropped += 1
                continue
            p = m[-1]
            ctx = text[:p.start()].rstrip()
            q = re.sub(r"\s*Answer\s*:?\s*$", "", text[p.end():].strip(), flags=re.I)
            outs = r.get("outputs")
        if outs is None:
            continue
        ans = [outs] if isinstance(outs, str) else list(outs)
        ans = [str(x) for x in ans if str(x) != ""]
        if not ans:
            dropped += 1
            continue
        nctx = None
        if tok is not None and max_ctx > 0:
            nctx = len(tok(ctx, add_special_tokens=False)["input_ids"])
            if nctx > max_ctx:
                dropped_len += 1
                continue
        rows.append({"task": task, "context": ctx, "question": q.strip(),
                     "answers": ans, "ctx_tok": nctx})
        cnt[task] += 1
        if tasks and all(cnt[t] >= per_task for t in tasks):
            break
    return rows, dropped, dropped_len, cnt


def prep_ruler(out, tok, per_task, max_ctx):
    p = hf_hub_download("simonjegou/ruler", "16384/test-00000-of-00001.parquet",
                        repo_type="dataset")
    df = pd.read_parquet(p)
    print(f"[ruler] parquet rows={len(df)} cols={list(df.columns)}")
    # 按任务分组：每个任务独立扫描到 per_task 条即停，避免跨任务交错导致全表分词
    rows, tot_empty, tot_len = [], 0, 0
    by_task = {}
    for task in RULER_TASKS:
        sub = df[df["task"] == task]
        if sub.empty:
            continue
        rs, de, dl, cnt = norm_ruler(sub, per_task, (task,), tok=tok, max_ctx=max_ctx)
        rows += rs
        tot_empty += de
        tot_len += dl
        by_task[task] = int(cnt.get(task, 0))
    path = os.path.join(out, "ruler.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[ruler] kept={len(rows)} dropped_empty={tot_empty} dropped_len={tot_len} "
          f"max_ctx={max_ctx} by_task={by_task} -> {path}")
    return len(rows)


def prep_longbench2(out, tok, max_len, per_domain):
    p = hf_hub_download("zai-org/LongBench-v2", "data.json", repo_type="dataset")
    data = json.load(open(p, encoding="utf-8"))
    print(f"[longbench2] raw={len(data)} keys={list(data[0].keys())}")
    keep, skipped_len, skipped_char, cnt = [], 0, 0, Counter()
    room = max_len - 512  # 预留 question/options/答案前缀
    char_cap = max_len * 8  # 粗筛：>8 字符/token 的样本必然超长，避免完整分词
    for r in data:
        opts = [r["choice_A"], r["choice_B"], r["choice_C"], r["choice_D"]]
        declared = r.get("length")
        if isinstance(declared, (int, float)) and declared > max_len:
            skipped_len += 1
            continue
        if len(r["context"]) > char_cap:
            skipped_char += 1
            continue
        enc = tok(r["context"], add_special_tokens=False, truncation=True, max_length=room + 1)
        if len(enc["input_ids"]) > room:
            skipped_len += 1
            continue
        dom = str(r.get("domain", "unknown"))
        if cnt[dom] >= per_domain:
            continue
        keep.append({"id": str(r.get("_id", len(keep))), "task": r.get("sub_domain"),
                     "domain": dom, "difficulty": r.get("difficulty"),
                     "context": r["context"], "question": r["question"],
                     "options": opts, "answer": r["answer"]})
        cnt[dom] += 1
    path = os.path.join(out, "longbench2.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[longbench2] kept={len(keep)} skipped_len={skipped_len} skipped_char={skipped_char} "
          f"by_domain={dict(cnt)} -> {path}")
    return len(keep)


def prep_ppl(out, tok, n_docs, min_tokens, max_tokens):
    p = hf_hub_download("emozilla/pg19",
                        "data/test-00000-of-00001-29a571947c0b5ccc.parquet",
                        repo_type="dataset")
    df = pd.read_parquet(p)
    print(f"[ppl] pg19 test rows={len(df)} cols={list(df.columns)}")
    d = os.path.join(out, "ppl")
    os.makedirs(d, exist_ok=True)
    n = 0
    for _, r in df.iterrows():
        text = str(r.get("text", ""))
        if len(text) < min_tokens * 3:  # 粗筛，避免对超长文本重复 tokenize
            continue
        ids = tok(text, add_special_tokens=False, truncation=True, max_length=max_tokens)
        if len(ids["input_ids"]) < min_tokens:
            continue
        with open(os.path.join(d, f"pg19_{n:02d}.txt"), "w", encoding="utf-8") as f:
            f.write(text)
        n += 1
        if n >= n_docs:
            break
    print(f"[ppl] wrote {n} docs (>= {min_tokens} tokens) -> {d}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Qwen2.5-14B-Instruct")
    ap.add_argument("--out", default="/root/p4_data")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--ruler-per-task", type=int, default=20)
    ap.add_argument("--ruler-max-ctx", type=int, default=0,
                    help="RULER context 的 token 上限；0 表示用 max_len-256")
    ap.add_argument("--lb-per-domain", type=int, default=25)
    ap.add_argument("--ppl-docs", type=int, default=20)
    ap.add_argument("--ppl-min-tokens", type=int, default=16384)
    ap.add_argument("--ppl-max-tokens", type=int, default=32768)
    ap.add_argument("--skip", default="")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    todo = {"ruler", "longbench2", "ppl"} - {x for x in a.skip.split(",") if x}
    if "ruler" in todo:
        max_ctx = a.ruler_max_ctx or (a.max_len - 256)
        prep_ruler(a.out, tok, a.ruler_per_task, max_ctx)
    if "longbench2" in todo:
        prep_longbench2(a.out, tok, a.max_len, a.lb_per_domain)
    if "ppl" in todo:
        prep_ppl(a.out, tok, a.ppl_docs, a.ppl_min_tokens, a.ppl_max_tokens)
    print("[done]", os.listdir(a.out))


if __name__ == "__main__":
    main()
