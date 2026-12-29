#!/usr/bin/env python3
"""P4-D 成本模型误差分解与 OAT 敏感性（离线，不需要板卡）。

    python scripts/p4_cost_sensitivity.py

输入
    experiments/EXP-20261111-01_costmodel_p2/results/p2_blocked_constants_20261111.json
    experiments/EXP-20261121-02_len_anchor_8k32k/anchor_report.json
输出
    results/p4/cost_sensitivity.md
    results/p4/cost_sensitivity.json

三块内容
    D1-a 逐锚点残差：16K 标定的逐块模型预测 8K/16K/32K × 3 档共 9 个锚点
    D1-b 逐段残差：把总时拆成 stage1 / stage2 / compute 三段，定位误差落在哪一段
    D1-c 外推：8K 拟合 → 16K/32K，以及单锚点 16K → 8K/32K
    D2   OAT ±10/20/30%：s*_be、s=0.1862 处加速比、弹性、翻转阈值
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P2_JSON = ROOT / "experiments/EXP-20261111-01_costmodel_p2/results/p2_blocked_constants_20261111.json"
ANCHOR = ROOT / "experiments/EXP-20261121-02_len_anchor_8k32k/anchor_report.json"
OUT = ROOT / "results/p4"

TAGS = ("d010", "d020", "d030")
LENGTHS = (8192, 16384, 32768)

# 选择开销（实测，ms/层）：stage1 = BlockScoreSelect，stage2 = BlockRerankSelect
# 16K 来自 EXP-20261119-02（stage2 跨块流水版 19.76）；8K 同实验 4.00
# 32K 未测 stage2，按 stage1 的线性比例外推，仅用于分段展示并在表中标注
SEL1 = {8192: 3.93, 16384: 11.00, 32768: 34.39}
SEL2 = {8192: 4.00, 16384: 19.76, 32768: None}

# 论文 §2.1.5 的 16K 部署口径（含两段式选择）
T_PFA_16K = 521.4          # 厂商 PFA 稠密，ms/层
SEL_16K = SEL1[16384] + SEL2[16384]   # 30.76
S_FEAS_UB = 0.23           # 精度可行集上界
S_WORK = 0.1862            # d020 实测全局密度


def load_const():
    d = json.loads(P2_JSON.read_text(encoding="utf-8"))
    dim, c = d["dim"], d["constants"]
    return dim, c


def kernel_ms(L, s, dim, c, a_scale=1.0, b_scale=1.0, n_core=None):
    """逐块口径 kernel 时间（ms/层），不含选择开销。

    T = a * H_q*n_qblk/n_core + b * H_q*n_qblk*(n_qblk+1)/2*s/n_core
    """
    n_core = dim["n_core"] if n_core is None else n_core
    nq = L // dim["Bq"]
    n_tile = dim["H_q"] * nq
    n_blk = dim["H_q"] * nq * (nq + 1) / 2 * s
    a = c["a_tile_us"] * a_scale
    b = c["b_blk_us"] * b_scale
    return (a * n_tile + b * n_blk) / n_core / 1000.0


def anchor_points():
    rep = json.loads(ANCHOR.read_text(encoding="utf-8"))
    pts = []
    for L in LENGTHS:
        node = rep[str(L)]
        for tag in TAGS:
            pts.append({"L": L, "tag": tag, "s": node["density"][tag],
                        "meas_kernel_ms": node["mean"][tag]})
    return pts


# ------------------------------------------------------------------ D1-a
def d1a_anchor_residual(pts, dim, c):
    rows = []
    for p in pts:
        pred = kernel_ms(p["L"], p["s"], dim, c)
        err = (pred - p["meas_kernel_ms"]) / p["meas_kernel_ms"]
        rows.append({**p, "pred_kernel_ms": round(pred, 3), "err": round(err, 4)})
    ape = [abs(r["err"]) for r in rows]
    mape = sum(ape) / len(ape)
    mx = max(rows, key=lambda r: abs(r["err"]))
    by_len = {}
    for L in LENGTHS:
        sub = [abs(r["err"]) for r in rows if r["L"] == L]
        by_len[str(L)] = round(sum(sub) / len(sub), 4)
    return {"rows": rows, "mape": round(mape, 4), "max_err": round(abs(mx["err"]), 4),
            "max_point": f"{mx['L']}/{mx['tag']}", "mape_by_len": by_len}


# ------------------------------------------------------------------ D1-b
def d1b_segment_residual(pts, dim, c):
    """分段残差：总时 = sel1 + sel2 + kernel。

    选择段用实测值，因此选择段残差恒为 0（模型不预测它）；compute 段残差即
    D1-a 的逐锚点残差。这里显式给出三段占比与 compute 段残差，回答
    「17% 留出误差来自哪一段」。
    """
    rows = []
    for p in pts:
        L = p["L"]
        s2 = SEL2[L] if SEL2[L] is not None else SEL1[L] * (SEL2[16384] / SEL1[16384])
        sel = SEL1[L] + s2
        pred = kernel_ms(L, p["s"], dim, c)
        tot_meas = sel + p["meas_kernel_ms"]
        tot_pred = sel + pred
        rows.append({
            "L": L, "tag": p["tag"], "s": p["s"],
            "sel1_ms": round(SEL1[L], 3), "sel2_ms": round(s2, 3),
            "sel_share": round(sel / tot_meas, 4),
            "compute_meas_ms": round(p["meas_kernel_ms"], 3),
            "compute_pred_ms": round(pred, 3),
            "compute_err": round((pred - p["meas_kernel_ms"]) / p["meas_kernel_ms"], 4),
            "total_meas_ms": round(tot_meas, 3), "total_pred_ms": round(tot_pred, 3),
            "total_err": round((tot_pred - tot_meas) / tot_meas, 4),
            "sel2_extrapolated": SEL2[L] is None,
        })
    return rows


# ------------------------------------------------------------------ D1-c
def d1c_extrapolation(pts, dim, c):
    """T = A*f + B*f^2*s，f = L/16384。单锚点外推：

    - 16K：用论文 §2.1.4 的 (A=12.8, B=851.2)，复现 8.1% / 15.7%
    - 8K、32K：用逐块结构系数（A = a 项、B = b 项），检验「换锚点」是否稳健
    """
    coefs = {16384: (12.8, 851.2)}
    for L in (8192, 32768):
        A = kernel_ms(L, 0.0, dim, c)
        B = kernel_ms(L, 1.0, dim, c) - A
        coefs[L] = (round(A, 3), round(B, 3))

    out = {}
    for base_L, (A, B) in coefs.items():
        preds = []
        for p in pts:
            f = p["L"] / base_L
            pred = A * f + B * f * f * p["s"]
            err = (pred - p["meas_kernel_ms"]) / p["meas_kernel_ms"]
            if p["L"] != base_L:
                preds.append({"L": p["L"], "tag": p["tag"], "meas": p["meas_kernel_ms"],
                              "pred": round(pred, 3), "err": round(err, 4)})
        ape = [abs(x["err"]) for x in preds]
        # 含锚点自身的 9 点 MAPE（与 anchor_fit 的 8.1% 同口径）
        all_ape = []
        for p in pts:
            f = p["L"] / base_L
            pred = A * f + B * f * f * p["s"]
            all_ape.append(abs((pred - p["meas_kernel_ms"]) / p["meas_kernel_ms"]))
        out[f"train_{base_L}"] = {
            "A": round(A, 3), "B": round(B, 3),
            "rows": preds, "mape": round(sum(ape) / len(ape), 4),
            "max_err": round(max(ape), 4),
            "mape_all9": round(sum(all_ape) / len(all_ape), 4),
        }
    return out


# ------------------------------------------------------------------ D2
def s_star(sel, A, B, t_dense):
    return (t_dense - sel - A) / B


def speedup(sel, A, B, t_dense, s):
    return t_dense / (sel + A + B * s)


def _ss(p):
    return s_star(p["sel"], p["A"], p["B"], p["T_dense"])


def _sp(p, s):
    return speedup(p["sel"], p["A"], p["B"], p["T_dense"], s)


def d2_oat(dim, c):
    A0 = kernel_ms(16384, 0.0, dim, c)
    B0 = kernel_ms(16384, 1.0, dim, c) - A0
    base = {"sel": SEL_16K, "A": A0, "B": B0, "T_dense": T_PFA_16K}
    base_s = _ss(base)

    # 弹性（解析）：s* = (Td - sel - A)/B
    el = {
        "sel": -base["sel"] / (base["T_dense"] - base["sel"] - base["A"]),
        "A": -base["A"] / (base["T_dense"] - base["sel"] - base["A"]),
        "B": -1.0,
        "T_dense": base["T_dense"] / (base["T_dense"] - base["sel"] - base["A"]),
    }

    # 翻转阈值：把单个系数调到多少，s* 才落到可行上界 0.23
    s_ub = S_FEAS_UB
    flip = {
        "sel": base["T_dense"] - base["A"] - s_ub * base["B"],
        "A": base["T_dense"] - base["sel"] - s_ub * base["B"],
        "B": (base["T_dense"] - base["sel"] - base["A"]) / s_ub,
        "T_dense": base["sel"] + base["A"] + s_ub * base["B"],
    }
    flip_pct = {
        "sel": flip["sel"] / base["sel"] - 1,
        "A": flip["A"] / base["A"] - 1,
        "B": flip["B"] / base["B"] - 1,
        "T_dense": flip["T_dense"] / base["T_dense"] - 1,
    }

    rows = []
    for key in ("sel", "A", "B", "T_dense"):
        for pct in (-0.30, -0.20, -0.10, 0.10, 0.20, 0.30):
            p = dict(base)
            p[key] = base[key] * (1 + pct)
            rows.append({
                "param": key, "pct": pct,
                "value": round(p[key], 3),
                "s_star": round(_ss(p), 4),
                "speedup_at_s0186": round(_sp(p, S_WORK), 3),
            })

    # 带宽单独一段：每块 K 读 = Bq*d*2 B，t_transfer = bytes/BW，b_blk 里已摊入
    blk_bytes = dim["Bq"] * dim["d"] * 2
    bw0 = 90.9  # GB/s，P1.4 实测有效带宽
    t_xfer_us = blk_bytes / (bw0 * 1e9) * 1e6
    bw_rows = []
    for pct in (-0.30, -0.20, -0.10, 0.10, 0.20, 0.30):
        bw = bw0 * (1 + pct)
        t_new = blk_bytes / (bw * 1e9) * 1e6
        b_new = B0 + (t_new - t_xfer_us) / 1000.0 * (dim["H_q"] * (16384 // dim["Bq"]) *
                                                    ((16384 // dim["Bq"]) + 1) / 2 / dim["n_core"])
        p = dict(base, B=b_new)
        bw_rows.append({"param": "BW_gather", "pct": pct, "value": round(bw, 2),
                        "s_star": round(_ss(p), 4),
                        "speedup_at_s0186": round(_sp(p, S_WORK), 3)})

    # 核数：n_core 同时缩放 A、B
    nc_rows = []
    for nc in (7, 8, 9, 10, 11, 12, 13):
        p = dict(base, A=A0 * 10 / nc, B=B0 * 10 / nc)
        nc_rows.append({"param": "n_core", "value": nc,
                        "s_star": round(_ss(p), 4),
                        "speedup_at_s0186": round(_sp(p, S_WORK), 3)})

    return {"base": {k: round(v, 3) for k, v in base.items()},
            "base_s_star": round(base_s, 4),
            "base_speedup": round(_sp(base, S_WORK), 3),
            "elasticity": {k: round(v, 4) for k, v in el.items()},
            "flip_value": {k: round(v, 3) for k, v in flip.items()},
            "flip_pct": {k: round(v, 4) for k, v in flip_pct.items()},
            "rows": rows, "bw_rows": bw_rows, "n_core_rows": nc_rows,
            "t_xfer_us": round(t_xfer_us, 4)}


# ------------------------------------------------------------------ 输出
def fmt_table(header, rows, aligns=None):
    aligns = aligns or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(aligns) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    dim, c = load_const()
    pts = anchor_points()
    a = d1a_anchor_residual(pts, dim, c)
    b = d1b_segment_residual(pts, dim, c)
    cc = d1c_extrapolation(pts, dim, c)
    d = d2_oat(dim, c)

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"dim": dim, "constants": c, "d1a": a, "d1b": b, "d1c": cc, "d2": d}
    (OUT / "cost_sensitivity.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")

    md = ["# P4-D 成本模型误差分解与敏感性", "",
          f"常数：a={c['a_tile_us']:.2f} µs/tile，b={c['b_blk_us']:.2f} µs/块，"
          f"n_core={dim['n_core']}，H_q={dim['H_q']}，Bq={dim['Bq']}，d={dim['d']}", ""]

    md += ["## D1-a 逐锚点残差（16K 标定 → 9 锚点）", "",
           f"MAPE={a['mape']*100:.1f}%  max={a['max_err']*100:.1f}%（{a['max_point']}）  "
           f"分长度 MAPE：8K {a['mape_by_len']['8192']*100:.1f}% / "
           f"16K {a['mape_by_len']['16384']*100:.1f}% / 32K {a['mape_by_len']['32768']*100:.1f}%", ""]
    md.append(fmt_table(
        ["L", "档", "实测密度 s", "实测 SFA (ms)", "模型 (ms)", "误差"],
        [[r["L"], r["tag"], f"{r['s']:.4f}", f"{r['meas_kernel_ms']:.2f}",
          f"{r['pred_kernel_ms']:.2f}", f"{r['err']*100:+.1f}%"] for r in a["rows"]],
        ["---:", "---", "---:", "---:", "---:", "---:"]))

    md += ["", "## D1-b 逐段残差（总时 = stage1 + stage2 + compute）", "",
           "选择段用实测值，因此其残差恒为 0；总误差全部来自 compute 段。", ""]
    md.append(fmt_table(
        ["L", "档", "s", "sel1", "sel2", "选择占比", "compute 实测", "compute 模型",
         "compute 误差", "总误差"],
        [[r["L"], r["tag"], f"{r['s']:.4f}", f"{r['sel1_ms']:.2f}",
          f"{r['sel2_ms']:.2f}{'*' if r['sel2_extrapolated'] else ''}",
          f"{r['sel_share']*100:.1f}%", f"{r['compute_meas_ms']:.2f}",
          f"{r['compute_pred_ms']:.2f}", f"{r['compute_err']*100:+.1f}%",
          f"{r['total_err']*100:+.1f}%"] for r in b],
        ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]))
    md += ["", "\\* 32K 的 stage2 未实测，按 stage1 比例外推，仅用于分段展示。"]

    md += ["", "## D1-c 跨长度外推", ""]
    for k, v in cc.items():
        md += [f"### 训练长度 {k.split('_')[1]}（A={v['A']}，B={v['B']}）", "",
               f"留出 6 点 MAPE={v['mape']*100:.1f}%  max={v['max_err']*100:.1f}%；"
               f"含锚点 9 点 MAPE={v['mape_all9']*100:.1f}%", ""]
        md.append(fmt_table(["L", "档", "实测", "预测", "误差"],
                            [[r["L"], r["tag"], f"{r['meas']:.2f}", f"{r['pred']:.2f}",
                              f"{r['err']*100:+.1f}%"] for r in v["rows"]],
                            ["---:", "---", "---:", "---:", "---:"]))
        md.append("")

    md += ["## D2 OAT 敏感性（16K 部署口径）", "",
           f"基准：sel={d['base']['sel']:.2f} ms（stage1 11.00 + stage2 19.76），"
           f"A={d['base']['A']:.2f} ms，B={d['base']['B']:.2f} ms，"
           f"T_dense={d['base']['T_dense']:.1f} ms",
           f"s*_be={d['base_s_star']:.4f}，s=0.1862 处加速比={d['base_speedup']:.2f}×", "",
           "### 弹性系数 ∂ln s*/∂ln θ", ""]
    md.append(fmt_table(["系数", "弹性"], [[k, f"{v:+.3f}"] for k, v in d["elasticity"].items()],
                        ["---", "---:"]))
    md += ["", "### 翻转阈值（s* 落到可行上界 0.23 所需的变化）", ""]
    md.append(fmt_table(
        ["系数", "基准值", "翻转值", "所需变化"],
        [[k, f"{d['base'][k]:.2f}", f"{d['flip_value'][k]:.2f}",
          f"{d['flip_pct'][k]*100:+.1f}%"] for k in ("sel", "A", "B", "T_dense")],
        ["---", "---:", "---:", "---:"]))
    md += ["", "### OAT ±10/20/30%", ""]
    md.append(fmt_table(
        ["系数", "扰动", "值", "s*_be", "s=0.1862 加速比"],
        [[r["param"], f"{r['pct']*100:+.0f}%", f"{r['value']:.2f}",
          f"{r['s_star']:.4f}", f"{r['speedup_at_s0186']:.2f}×"] for r in d["rows"]],
        ["---", "---:", "---:", "---:", "---:"]))
    md += ["", f"### 带宽（每块 K 读 {d['t_xfer_us']:.3f} µs，相对 b_blk 可忽略）", ""]
    md.append(fmt_table(
        ["带宽 GB/s", "扰动", "s*_be", "s=0.1862 加速比"],
        [[f"{r['value']:.1f}", f"{r['pct']*100:+.0f}%", f"{r['s_star']:.4f}",
          f"{r['speedup_at_s0186']:.2f}×"] for r in d["bw_rows"]],
        ["---:", "---:", "---:", "---:"]))
    md += ["", "### 核数（A、B 同比例缩放）", ""]
    md.append(fmt_table(
        ["n_core", "s*_be", "s=0.1862 加速比"],
        [[r["value"], f"{r['s_star']:.4f}", f"{r['speedup_at_s0186']:.2f}×"]
         for r in d["n_core_rows"]],
        ["---:", "---:", "---:"]))
    md += ["", "## 结论", "",
           f"1. 单系数 ±30% 扰动下 s* 最小为 "
           f"{min(r['s_star'] for r in d['rows']):.3f}，仍远高于可行上界 0.23；"
           f"只有 T_dense 下降 {abs(d['flip_pct']['T_dense'])*100:.0f}%"
           f"（或 b_blk 上升 {d['flip_pct']['B']*100:.0f}%）才会翻转。",
           "2. 带宽在 b_blk 中每块仅占约 "
           f"{d['t_xfer_us']/ (d['base']['B']*1000/ (dim['H_q']*(16384//dim['Bq'])*((16384//dim['Bq'])+1)/2/dim['n_core']) )*100:.1f}%，"
           "±30% 对 s* 的影响可忽略，与「搬运不是瓶颈」一致。",
           "3. 误差集中在 compute 段（D1-b 的选择段残差为 0），且集中在 8K 低密度端"
           "（D1-a 的最大误差点），因此「约束在精度而非速度」在系数 ±30% 内成立。",
           ""]
    (OUT / "cost_sensitivity.md").write_text("\n".join(md), encoding="utf-8")

    print(f"MAPE(9 anchors)={a['mape']*100:.1f}% max={a['max_err']*100:.1f}% ({a['max_point']})")
    print(f"base s*={d['base_s_star']:.4f}  speedup@0.1862={d['base_speedup']:.2f}x")
    print(f"flip: " + "  ".join(f"{k} {v*100:+.0f}%" for k, v in d["flip_pct"].items()))
    print(f"written {OUT/'cost_sensitivity.md'}")


if __name__ == "__main__":
    main()

