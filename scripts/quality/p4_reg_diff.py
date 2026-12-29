#!/usr/bin/env python3
"""P4 回归对拍：p3_niah_tf.py（参考）vs p4_harness.py --selector dense（新骨架）。

    python p4_reg_diff.py --ref reg_tf_dense.json --new reg_p4_dense.jsonl [--expect 0.4212,-4.1244,0.7778]

判据：同一 (kind, depth, seed) 任务的 top1/tf_em/tok_acc/lp/pred 全部逐位相等。
浮点按 repr 精确比较：两臂跑的是同一条前向，任何差异都是骨架改动引入的，不能放容差。
"""
import argparse
import json
import sys

FIELDS = ("top1", "tf_em", "tok_acc", "lp", "pred")


def load_ref(p):
    d = json.load(open(p, encoding="utf-8"))
    return d, {(r["kind"], float(r["depth"]), int(r["seed"])): r for r in d["rows"]}


def load_new(p):
    rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
    return rows, {(r["kind"], float(r["depth"]), int(r["seed"])): r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--expect", default="", help="历史 dense 汇总 tok_acc,lp,top1（可选，第三方校验）")
    a = ap.parse_args()

    dref, ref = load_ref(a.ref)
    rows, new = load_new(a.new)
    if set(ref) != set(new):
        print(f"FAIL 任务集合不一致: ref={len(ref)} new={len(new)} "
              f"missing={sorted(set(ref) - set(new))[:3]} extra={sorted(set(new) - set(ref))[:3]}")
        return 1

    bad = []
    for k in sorted(ref):
        r, n = ref[k], new[k]
        for f in FIELDS:
            if r[f] != n[f]:
                bad.append((k, f, r[f], n[f]))
        # needle 必须同一条（同 seed 同深度，语料偏移一致）
        if r["needle"] != n["needle"]:
            bad.append((k, "needle", r["needle"], n["needle"]))

    n = len(ref)
    print(f"tasks={n}  mismatch_fields={len(bad)}")
    for b in bad[:40]:
        print(f"  DIFF {b[0]} {b[1]}: ref={b[2]!r} new={b[3]!r}")

    agg_ref = {k: dref[k] for k in ("tok_acc", "lp", "top1") if k in dref}
    agg_new = {k: round(sum(float(x[k]) for x in rows) / len(rows), 4)
               for k in ("tok_acc", "lp", "top1")}
    print(f"agg ref={agg_ref}")
    print(f"agg new={agg_new}")
    if a.expect:
        e = [float(x) for x in a.expect.split(",")]
        got = [agg_ref["tok_acc"], agg_ref["lp"], agg_ref["top1"]]
        ok = all(abs(x - y) < 5e-4 for x, y in zip(e, got))
        print(f"expect={e} ref={got} -> {'MATCH' if ok else 'MISMATCH'}")

    if bad:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS（逐任务逐位一致）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
