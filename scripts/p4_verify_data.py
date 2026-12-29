#!/usr/bin/env python3
"""校验 P4 三类数据：长度上限、字段完整、answer 非空。"""
import json
import os

D = os.environ.get("P4_DATA", "/root/p4_data")


def load(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


r = load(os.path.join(D, "ruler.jsonl"))
print(f"ruler n={len(r)}")
from collections import Counter
print("  by_task:", dict(Counter(x["task"] for x in r)))
ctx = [x.get("ctx_tok") for x in r if x.get("ctx_tok")]
print(f"  ctx_tok min/max/mean={min(ctx)}/{max(ctx)}/{sum(ctx)/len(ctx):.0f}  (>16128: {sum(c>16128 for c in ctx)})")
print(f"  empty answers: {sum(not x['answers'] for x in r)}")
for t in ("niah_single_1", "niah_multiquery", "qa_1"):
    x = next(y for y in r if y["task"] == t)
    print(f"  [{t}] q={x['question'][:70]!r} a={x['answers'][:3]}")

lb = load(os.path.join(D, "longbench2.jsonl"))
print(f"\nlongbench2 n={len(lb)}")
print("  by_domain:", dict(Counter(x["domain"] for x in lb)))
print("  answer chars:", dict(Counter(len(str(x['answer'])) for x in lb)))
print("  option counts:", dict(Counter(len(x["options"]) for x in lb)))
x = lb[0]
print(f"  sample q={x['question'][:60]!r} ans={x['answer']!r} ctx_chars={len(x['context'])}")

pp = sorted(os.listdir(os.path.join(D, "ppl")))
print(f"\nppl docs={len(pp)}")
sizes = [os.path.getsize(os.path.join(D, "ppl", f)) for f in pp]
print(f"  bytes min/max/mean={min(sizes)}/{max(sizes)}/{sum(sizes)//len(sizes)}")
