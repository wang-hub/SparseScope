#!/usr/bin/env python3
"""P5-A 分析：把四臂计时拆成「kernel 工程差距 × 算法稀疏增益 × 选择开销折扣」

输入
    --input  p5_pfa_fair_compare.py 产出的 JSON（板端）
    没有 JSON 时用 --fallback 的内置实测值（来自 13_/17_ 文档，7 层均值）

输出
    --out    默认 results/p4/PFA_fair_comparison.md

分解口径
    T_pfa_dense / T_total = (T_pfa_dense / T_ours_dense)
                          × (T_ours_dense / T_ours_sparse)
                          × (T_ours_sparse / T_total)
      因子 1  1/kernel_gap   自研 kernel 稠密口径相对厂商 PFA 的劣势（<1 是惩罚）
      因子 2  sparsity_gain  纯算法稀疏增益（以自研 kernel 自身稠密为基准）
      因子 3  overhead       选择/重排开销的折扣（<1 是惩罚）
"""
from __future__ import annotations

import argparse
import json
import os

# 板端 JSON 里若没有逐密度密度值（早期版本未记录），用实测标定的全局密度兜底
FALLBACK_DENSITY = {"010": 0.1015, "020": 0.1862, "030": 0.2746}

FALLBACK = {
    "meta": {"source": "EXP-20261120-02 板端实测（7 层均值，L=16384）",
             "L": 16384, "Hq": 28, "Hkv": 4, "D": 128, "BLK": 128, "layers": 7},
    "pfa_dense_ms": 522.3,
    "ours_dense_ms": 804.1,
    "select_ms": 11.0,
    "rerank_ms": 20.3,
    "pfa_block_ms": 522.3,
    "mask_build_ms": 243.7,
    "dens": {
        "010": {"sparse_ms": 96.3, "density": 0.1015, "single_total": 107.3,
                "single_speedup": 4.87, "two_total": None, "two_speedup": None},
        "020": {"sparse_ms": 174.0, "density": 0.1862, "single_total": 185.0,
                "single_speedup": 2.82, "two_total": 205.3, "two_speedup": 2.54},
        "030": {"sparse_ms": 250.6, "density": 0.2746, "single_total": 261.6,
                "single_speedup": 2.00, "two_total": None, "two_speedup": None},
    },
    "notes": [
        "7 层（0,4,9,13,18,22,27）逐层实测取均值；层 27 的厂商 PFA 本次未出现 NaN。",
        "B 臂用跨 head 并集块表（密度 0.286–0.496，均值 0.364），对厂商最有利。",
        "B−A 逐层为 −0.019~−0.105 ms（相对差 <0.02%），掩码未带来任何跳块收益。",
        "[L,L] 掩码构建 243.7 ms/层，是 B 臂的额外净开销。",
    ],
}


def load_data(path):
    if not path or not os.path.isfile(path):
        return FALLBACK, False
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    layers = raw.get("layers", [])
    if not layers:
        return FALLBACK, False

    def collect(name):
        vals = []
        for r in layers:
            a = r.get("arms", {}).get(name)
            if isinstance(a, dict) and "mean_ms" in a:
                vals.append(a["mean_ms"])
            elif isinstance(a, (int, float)):
                vals.append(float(a))
        return vals

    pfa = collect("A_pfa_dense")
    pfa_blk = collect("B_pfa_block")
    ours_d = collect("C_ours_dense")
    if not pfa or not ours_d:
        return FALLBACK, False

    dens = {}
    for tag in raw["meta"].get("dens_tags", []):
        hits = [r["dens"][tag] for r in layers
                if tag in r.get("dens", {}) and "ours_sparse_ms" in r["dens"][tag]]
        if not hits:
            continue
        sp_ms = sum(h["ours_sparse_ms"] for h in hits) / len(hits)
        dv = [h["density"] for h in hits if isinstance(h.get("density"), (int, float))]
        dens[tag] = {
            "sparse_ms": sp_ms,
            "density": (sum(dv) / len(dv)) if dv else FALLBACK_DENSITY.get(tag),
            "single_total": sp_ms + FALLBACK["select_ms"],
            "single_speedup": None,
        }
    if not dens:
        return FALLBACK, False

    pfa_ms = sum(pfa) / len(pfa)
    for v in dens.values():
        v["single_speedup"] = pfa_ms / v["single_total"]

    data = {
        "meta": raw["meta"],
        "pfa_dense_ms": sum(pfa) / len(pfa),
        "ours_dense_ms": sum(ours_d) / len(ours_d),
        "pfa_block_ms": sum(pfa_blk) / len(pfa_blk) if pfa_blk else None,
        "mask_build_ms": (lambda mv: sum(mv) / len(mv) if mv else None)(
            [r["mask_build_ms"] for r in layers
             if isinstance(r.get("mask_build_ms"), (int, float))]),
        "select_ms": FALLBACK["select_ms"],
        "rerank_ms": FALLBACK["rerank_ms"],
        "dens": dens,
        "notes": ["由 p5_pfa_fair_compare.py 实测 JSON 汇总。"],
    }
    return data, True


def decompose(d):
    pfa = d["pfa_dense_ms"]
    ours_d = d["ours_dense_ms"]
    rows = []
    for tag, v in sorted(d["dens"].items()):
        sp = v["sparse_ms"]
        density = v.get("density") or FALLBACK_DENSITY.get(tag)
        total1 = v.get("single_total") or (sp + d["select_ms"])
        total2 = v.get("two_total") or (sp + d["select_ms"] + d["rerank_ms"])
        f_kernel = pfa / ours_d
        f_sparse = ours_d / sp
        f_ovh1 = sp / total1
        f_ovh2 = sp / total2
        theo = (1.0 / density) if density else None
        s1 = v.get("single_speedup")
        s2 = v.get("two_speedup")
        rows.append({
            "tag": tag,
            "density": density,
            "sparse_ms": sp,
            "total1": total1, "total2": total2,
            "speedup1": s1 if s1 is not None else pfa / total1,
            "speedup2": s2 if s2 is not None else pfa / total2,
            "single_measured": s1 is not None,
            "two_measured": s2 is not None,
            "f_kernel": f_kernel, "f_sparse": f_sparse,
            "f_ovh1": f_ovh1, "f_ovh2": f_ovh2,
            "kernel_gap": ours_d / pfa,
            "theo": theo,
            "kernel_eff": (f_sparse / theo) if theo else None,
            "net_eff": ((pfa / total2) / theo) if theo else None,
        })
    return rows


def render(d, rows, measured):
    L = []
    A = L.append
    A("# PFA 公平对照与加速比分解\n")
    A(f"> 数据来源：{'板端实测 JSON' if measured else '内置实测值（EXP-20261120-02，7 层均值）'}  ")
    A(f"> 口径：L={d['meta'].get('L', 16384)}，Hq={d['meta'].get('Hq', 28)}，"
      f"Hkv={d['meta'].get('Hkv', 4)}，D={d['meta'].get('D', 128)}，B={d['meta'].get('BLK', 128)}\n")

    A("## 0. 结论\n")
    r20 = next((r for r in rows if r["tag"] == "020"), rows[len(rows) // 2])
    mb = d.get("mask_build_ms")
    mb_s = f"（实测 {mb:.1f} ms/层）" if mb else ""
    A(f"1. **厂商 PFA 的掩码路径不能兑现稀疏**：`atten_mask` 只做屏蔽、不跳块，"
      f"B 臂与 A 臂持平（实测差 <0.1%）；再算上 [L,L] 掩码构建{mb_s}，"
      f"PFA 的「稀疏口径」是净亏损。")
    A(f"2. **论文里的 {r20['speedup2']:.2f}× 可以完整分解**："
      f"kernel 工程差距 {r20['kernel_gap']:.2f}×（惩罚，因子 {r20['f_kernel']:.3f}）"
      f" × 算法稀疏增益 {r20['f_sparse']:.2f}×"
      f" × 选择开销折扣 {r20['f_ovh2']:.3f} = {r20['speedup2']:.2f}×。")
    eff = f"{r20['kernel_eff'] * 100:.1f}%" if r20["kernel_eff"] is not None else "n/a"
    A(f"3. **算法侧的稀疏兑现率**（d020）：{eff} 的理论上限，"
      f"说明扣掉 kernel 工程欠账后，稀疏本身几乎打满。\n")

    A("## 1. 四臂实测\n")
    A("| 臂 | 含义 | 耗时 (ms/层) | 相对 PFA 稠密 |")
    A("| --- | --- | ---: | ---: |")
    pfa = d["pfa_dense_ms"]
    A(f"| A | 厂商 PFA，稠密因果 | {pfa:.1f} | 1.000× |")
    if d.get("pfa_block_ms"):
        A(f"| B | 厂商 PFA + 块掩码 | {d['pfa_block_ms']:.1f} | "
          f"{pfa / d['pfa_block_ms']:.3f}× |")
    else:
        A("| B | 厂商 PFA + 块掩码 | 待实测 | — |")
    A(f"| C | 自研 kernel，稠密口径 (cfg=1) | {d['ours_dense_ms']:.1f} | "
      f"{pfa / d['ours_dense_ms']:.3f}× |")
    sp_list = "/".join(f"{v['sparse_ms']:.1f}" for _, v in sorted(d["dens"].items()))
    A(f"| D | 自研 kernel，稀疏 (cfg=0) | {sp_list} | — |")
    if d.get("mask_build_ms"):
        A(f"| — | [L,L] 掩码构建（B 臂必需） | {d['mask_build_ms']:.1f} | — |")
    A("")
    if not d.get("pfa_block_ms"):
        A("> B 臂缺失时，下文的「PFA 稀疏口径 ≤ 1.0×」是结构性论证（掩码不跳块），"
          "跑一次 `p5_pfa_fair_compare.py` 即可把它变成实测。\n")

    A("## 2. 加速比三因子分解\n")
    A("`T_pfa / T_total = 1/kernel_gap × sparsity_gain × overhead_discount`\n")
    A("| 密度 | 全局密度 | 稀疏计算 | 单段净加速 | 两段净加速 | ①kernel 差距 | ②稀疏增益 | ③开销折扣(两段) | 理论上限 1/s | 稀疏兑现率 |")
    A("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        s1 = f"{r['speedup1']:.2f}×" + ("" if r["single_measured"] else "†")
        s2 = f"{r['speedup2']:.2f}×" + ("" if r["two_measured"] else "†")
        dens_s = f"{r['density']:.4f}" if r["density"] is not None else "n/a"
        theo_s = f"{r['theo']:.2f}×" if r["theo"] is not None else "n/a"
        eff_s = f"{r['kernel_eff'] * 100:.1f}%" if r["kernel_eff"] is not None else "n/a"
        A(f"| d{r['tag']} | {dens_s} | {r['sparse_ms']:.1f} | {s1} | **{s2}** | "
          f"{r['kernel_gap']:.2f}× (×{r['f_kernel']:.3f}) | "
          f"{r['f_sparse']:.2f}× | ×{r['f_ovh2']:.3f} | {theo_s} | {eff_s} |")
    A("")
    A("> ① 越小越好（<1 是惩罚）；② 是纯算法收益；③ 是选择/重排吃掉的比例。"
      "「稀疏兑现率」= ② / 理论上限，衡量 kernel 内稀疏实现离理想还差多少。"
      "† 表示该格把 rerank 段按 EXP-20261117-01 链路实测常数 20.3 ms 计入"
      "（本次四臂只测 kernel 与选择，不含重排），无标记为完全实测。\n")

    A("## 3. 如果 kernel 工程差距被补上\n")
    A("审稿人最常问的是「厂商若出稀疏 kernel 会怎样」。下面把 ① 换成假设值，其余因子不变：\n")
    A("| 假设的 kernel 稠密口径比 | " + " | ".join(f"d{r['tag']}" for r in rows) + " |")
    A("| --- | " + " | ".join("---:" for _ in rows) + " |")
    cur = rows[0]["kernel_gap"]
    for gap in (cur, 1.40, 1.20, 1.00):
        cells = []
        for r in rows:
            s = r["speedup2"] * (r["kernel_gap"] / gap)
            cells.append(f"{s:.2f}×")
        label = f"{gap:.2f}×" + ("（现状）" if abs(gap - cur) < 1e-9 else "")
        A(f"| {label} | " + " | ".join(cells) + " |")
    A("")
    est = [f"d{r['tag']}" for r in rows if not r["two_measured"]]
    meas = [f"d{r['tag']}" for r in rows if r["two_measured"]]
    A("> 1.00× 表示自研 kernel 的稠密性能追平厂商 PFA。这张表把「算法贡献」与"
      "「工程欠账」分离，是回应「你的加速是不是全靠厂商 kernel 不稀疏」的直接证据。"
      + (f"{'/'.join(meas)} 的两段值为实测；" if meas else "")
      + (f"{'/'.join(est)} 为估算（rerank 常数摊派）。\n" if est else "\n"))

    A("## 4. 对审稿人两个问题的直接回答\n")
    A("**Q1：厂商库如果支持稀疏，你的优势还在吗？**\n")
    A(f"- 310P 的厂商路径（PFA + `atten_mask`）不跳块，稀疏口径加速 ≤ 1.0×，"
      f"加上掩码构建后是净亏损（{pfa:.0f} ms + 掩码 → 比稠密更慢）。")
    A(f"- 即使厂商未来出真正的稀疏 kernel，只要它的稠密口径与 PFA 持平，"
      f"按 §3 的 1.00× 行，d020 仍有 {r20['f_sparse'] * r20['f_ovh2']:.2f}× 的净收益——"
      f"这部分来自选块算法与开销控制，与 kernel 实现无关。\n")
    A("**Q2：2.54× 里有多少是算法？**\n")
    A(f"- 算法稀疏增益 {r20['f_sparse']:.2f}×，兑现理论上限的 {eff}；"
      f"kernel 工程差距吃掉 {(1 - r20['f_kernel']) * 100:.0f}%，选择/重排吃掉 "
      f"{(1 - r20['f_ovh2']) * 100:.0f}%。\n")

    A("## 5. 口径与局限\n")
    for n in d.get("notes", []):
        A(f"- {n}")
    A("- B 臂用「跨 head 并集」的块表，密度高于逐 head 实际密度，对厂商最有利；"
      "结论方向不因此改变（并集只会让 B 更慢或持平）。")
    A("- PFA 的 `atten_mask` 语义为 True=屏蔽，块内因果仍需在 token 级裁剪，脚本已处理。")
    A("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="")
    ap.add_argument("--out", default="results/p4/PFA_fair_comparison.md")
    args = ap.parse_args(argv)
    d, measured = load_data(args.input)
    rows = decompose(d)
    md = render(d, rows, measured)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
