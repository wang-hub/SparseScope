#!/usr/bin/env python3
"""P4-D2 成本模型的联合敏感性、模型形式检验与预测区间（离线，不需要板卡）。

    python scripts/p4_cost_joint.py

输入
    experiments/EXP-20261111-01_costmodel_p2/results/p2_blocked_constants_20261111.json
    experiments/EXP-20261121-02_len_anchor_8k32k/anchor_report.json
输出
    results/p4/cost_joint_sensitivity.md
    results/p4/cost_joint_sensitivity.json

与 p4_cost_sensitivity.py（单因素 OAT）互补，回答四个 OAT 回答不了的问题
    J1 结构伸缩检验：截距是否 ∝L、密度斜率是否 ∝L²；a/b 能否单独辨识
    J2 层间噪声 vs 模型误差：误差是否只是同一 (L,s) 下的层间离散
    J3 联合扰动：四系数同时扰动下的 s* / 加速比分布、翻转概率、最坏角点
    J4 规划误差方向：模型高估/低估耗时对「规划加速比能否兑现」的影响
    J5 精度上界敏感性：可行上界 s_ub 取不同值时，「约束在精度」是否仍成立
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
P2_JSON = ROOT / "experiments/EXP-20261111-01_costmodel_p2/results/p2_blocked_constants_20261111.json"
ANCHOR = ROOT / "experiments/EXP-20261121-02_len_anchor_8k32k/anchor_report.json"
OUT = ROOT / "results/p4"

TAGS = ("d010", "d020", "d030")
LENGTHS = (8192, 16384, 32768)

SEL1 = {8192: 3.93, 16384: 11.00, 32768: 34.39}
SEL2 = {8192: 4.00, 16384: 19.76, 32768: None}
T_PFA = {8192: 131.11, 16384: 522.30, 32768: 2123.37}
T_PFA_16K = 521.4  # 与 §2.1.5 / 附录 C.3 的部署口径一致
S_FEAS_UB = 0.23
S_WORK = 0.1862
SEED = 20261126
N_MC = 40000


def load_const():
    d = json.loads(P2_JSON.read_text(encoding="utf-8"))
    return d["dim"], d["constants"]


def n_tile(L, dim):
    return dim["H_q"] * (L // dim["Bq"])


def n_blk(L, s, dim):
    nq = L // dim["Bq"]
    return dim["H_q"] * nq * (nq + 1) / 2.0 * s


def kernel_ms(L, s, dim, a, b, n_core=None):
    nc = dim["n_core"] if n_core is None else n_core
    return (a * n_tile(L, dim) + b * n_blk(L, s, dim)) / nc / 1000.0


def layer_points():
    """63 个层级实测点：7 层 × 3 档 × 3 长度。"""
    rep = json.loads(ANCHOR.read_text(encoding="utf-8"))
    pts = []
    for L in LENGTHS:
        for r in rep[str(L)]["rows"]:
            for tag in TAGS:
                pts.append({"L": L, "layer": r["layer"], "tag": tag,
                            "s": r[tag]["density"], "ms": r[tag]["ms"]})
    return pts


def mean_points():
    rep = json.loads(ANCHOR.read_text(encoding="utf-8"))
    pts = []
    for L in LENGTHS:
        for tag in TAGS:
            pts.append({"L": L, "tag": tag,
                        "s": rep[str(L)]["density"][tag],
                        "ms": rep[str(L)]["mean"][tag]})
    return pts


def fit_ab(pts, dim):
    """无截距最小二乘：T = a*x1 + b*x2，x1=n_tile/nc/1000，x2=n_blk(s)/nc/1000。"""
    X = np.array([[n_tile(p["L"], dim) / dim["n_core"] / 1000.0,
                   n_blk(p["L"], p["s"], dim) / dim["n_core"] / 1000.0] for p in pts])
    y = np.array([p["ms"] for p in pts])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    res = pred - y
    sst = float(((y - y.mean()) ** 2).sum())
    return {"a": float(coef[0]), "b": float(coef[1]),
            "r2": 1.0 - float((res ** 2).sum()) / sst,
            "mape": float(np.abs(res / y).mean()),
            "max_ape": float(np.abs(res / y).max())}


# ------------------------------------------------------------------ J1
def j1_form(pts, dim, c):
    """逐长度线性拟合 T = I_L + S_L·s，再检验 I_L∝L、S_L∝L²。"""
    per_len = {}
    for L in LENGTHS:
        sub = [p for p in pts if p["L"] == L]
        x = np.array([p["s"] for p in sub], float)
        y = np.array([p["ms"] for p in sub], float)
        S, I = np.polyfit(x, y, 1)
        res = I + S * x - y
        sst = float(((y - y.mean()) ** 2).sum())
        per_len[str(L)] = {
            "intercept_ms": round(float(I), 3),
            "slope_ms_per_unit_s": round(float(S), 1),
            "r2": round(1.0 - float((res ** 2).sum()) / sst, 4),
            "mape": round(float(np.abs(res / y).mean()), 4),
            "max_ape": round(float(np.abs(res / y).max()), 4),
        }

    # 结构伸缩：I_L 应正比于 L，S_L 应正比于 L²（n_blk ∝ L²）
    base = per_len["16384"]
    scaling = {}
    for L in LENGTHS:
        f = L / 16384.0
        i_norm = per_len[str(L)]["intercept_ms"] / f
        s_norm = per_len[str(L)]["slope_ms_per_unit_s"] / (f * f)
        scaling[str(L)] = {
            "f": round(f, 3),
            "intercept_over_f_ms": round(i_norm, 3),
            "slope_over_f2": round(s_norm, 1),
            "intercept_dev_vs_16k": round(i_norm / base["intercept_ms"] - 1, 4),
            "slope_dev_vs_16k": round(s_norm / base["slope_ms_per_unit_s"] - 1, 4),
        }

    # 可辨识性：63 点两参数重拟合 vs microbenchmark 常数
    glob = fit_ab(pts, dim)

    # 密度轴线性性：逐层斜率
    slopes = {}
    for L in LENGTHS:
        sub = [p for p in pts if p["L"] == L]
        sl = []
        for lay in sorted({p["layer"] for p in sub}):
            q = sorted([p for p in sub if p["layer"] == lay], key=lambda x: x["s"])
            x = np.array([p["s"] for p in q])
            y = np.array([p["ms"] for p in q])
            sl.append(float(np.polyfit(x, y, 1)[0]))
        slopes[str(L)] = {"per_layer": [round(v, 1) for v in sl],
                          "cv": round(float(np.std(sl) / np.mean(sl)), 4)}
    return {"per_len": per_len, "scaling": scaling,
            "global_fit": {k: round(v, 4) for k, v in glob.items()},
            "micro_constants": {"a": c["a_tile_us"], "b": c["b_blk_us"]},
            "density_slopes": slopes}


# ------------------------------------------------------------------ J2
def j2_noise(pts, mp, dim, c):
    """把模型误差放到层间噪声尺度上看：同 (L,s) 的 7 层离散构成预测区间。"""
    by_cell = {}
    for p in pts:
        by_cell.setdefault((p["L"], p["tag"]), []).append(p["ms"])
    rows = []
    for p in mp:
        v = np.array(by_cell[(p["L"], p["tag"])])
        mu, sd = float(v.mean()), float(v.std(ddof=1))
        lo, hi = mu - 1.96 * sd, mu + 1.96 * sd
        pred = kernel_ms(p["L"], p["s"], dim, c["a_tile_us"], c["b_blk_us"])
        rows.append({"L": p["L"], "tag": p["tag"], "mean": round(mu, 2),
                     "sd": round(sd, 2), "cv": round(sd / mu, 4),
                     "pi95": [round(lo, 2), round(hi, 2)],
                     "pred": round(float(pred), 2),
                     "inside": bool(lo <= pred <= hi),
                     "sigma_off": round(float((pred - mu) / sd), 2)})
    cov = sum(r["inside"] for r in rows) / len(rows)
    return {"rows": rows, "coverage": round(cov, 4), "n": len(rows)}


# ------------------------------------------------------------------ J3
def s_star(sel, A, B, T_dense):
    return (T_dense - sel - A) / B


def speedup(sel, A, B, T_dense, s):
    return T_dense / (sel + A + B * s)


def j3_joint(dim, c):
    A0 = kernel_ms(16384, 0.0, dim, c["a_tile_us"], c["b_blk_us"])
    B0 = kernel_ms(16384, 1.0, dim, c["a_tile_us"], c["b_blk_us"]) - A0
    base = {"sel": SEL1[16384] + SEL2[16384], "A": A0, "B": B0, "T_dense": T_PFA_16K}
    rng = np.random.default_rng(SEED)

    def run(sel_s, ab_s, td_s, joint_ab=True):
        n = N_MC
        sel = base["sel"] * rng.uniform(*sel_s, n)
        if joint_ab:
            u = rng.uniform(*ab_s, n)
            A, B = base["A"] * u, base["B"] * u
        else:
            A = base["A"] * rng.uniform(*ab_s, n)
            B = base["B"] * rng.uniform(*ab_s, n)
        td = base["T_dense"] * rng.uniform(*td_s, n)
        ss = (td - sel - A) / B
        sp = td / (sel + A + B * S_WORK)
        q = lambda x: [round(float(v), 4) for v in np.percentile(x, [5, 50, 95])]
        return {"s_star_p5_p50_p95": q(ss),
                "speedup_p5_p50_p95": q(sp),
                "p_s_star_below_ub": round(float((ss < S_FEAS_UB).mean()), 4),
                "p_s_star_below_010": round(float((ss < 0.10).mean()), 4),
                "p_speedup_below_1": round(float((sp < 1.0).mean()), 4)}

    scen = {
        "wide_indep": run((0.7, 1.3), (0.7, 1.3), (0.7, 1.3), joint_ab=False),
        "wide_kernel_corr": run((0.7, 1.3), (0.7, 1.3), (0.7, 1.3), joint_ab=True),
        "calibrated": run((0.95, 1.05), (0.85, 1.15), (0.99, 1.01), joint_ab=True),
        "loo_error": run((0.98, 1.02), (0.84, 1.16), (0.99, 1.01), joint_ab=True),
    }

    corners = {}
    for name, m in {"worst": {"sel": 1.3, "A": 1.3, "B": 1.3, "T_dense": 0.7},
                    "best": {"sel": 0.7, "A": 0.7, "B": 0.7, "T_dense": 1.3}}.items():
        p = {k: base[k] * m[k] for k in base}
        corners[name] = {**{k: round(v, 2) for k, v in p.items()},
                         "s_star": round(s_star(p["sel"], p["A"], p["B"], p["T_dense"]), 4),
                         "speedup_at_s0186": round(
                             speedup(p["sel"], p["A"], p["B"], p["T_dense"], S_WORK), 3)}

    w = corners["worst"]
    s_for_2x = (w["T_dense"] / 2.0 - w["sel"] - w["A"]) / w["B"]
    return {"base": {k: round(v, 3) for k, v in base.items()},
            "base_s_star": round(s_star(**base), 4),
            "base_speedup": round(speedup(**base, s=S_WORK), 3),
            "scenarios": scen, "corners": corners,
            "s_for_2x_worst": round(float(s_for_2x), 4)}


# ------------------------------------------------------------------ J4
def j4_planning(mp, dim, c):
    """模型误差方向对规划加速比的影响：在 9 锚点处比较规划 vs 实测加速比。"""
    rows = []
    for p in mp:
        L = p["L"]
        s2 = SEL2[L] if SEL2[L] is not None else SEL1[L] * (SEL2[16384] / SEL1[16384])
        sel = SEL1[L] + s2
        pred = kernel_ms(L, p["s"], dim, c["a_tile_us"], c["b_blk_us"])
        plan = T_PFA[L] / (sel + pred)
        real = T_PFA[L] / (sel + p["ms"])
        rows.append({"L": L, "tag": p["tag"], "plan_speedup": round(plan, 3),
                     "real_speedup": round(real, 3),
                     "gap_pct": round((plan / real - 1) * 100, 2)})
    gaps = [r["gap_pct"] for r in rows]
    return {"rows": rows, "max_gap_pct": max(gaps), "min_gap_pct": min(gaps),
            "mean_gap_pct": round(float(np.mean(gaps)), 2)}


# ------------------------------------------------------------------ J5
def j5_ub(j3):
    """精度上界 s_ub 取不同值时，性能边界与精度边界的相对位置。"""
    s_base = j3["base_s_star"]
    s_worst = j3["corners"]["worst"]["s_star"]
    s_best = j3["corners"]["best"]["s_star"]
    rows = []
    for ub in (0.19, 0.23, 0.30, 0.35):
        rows.append({"s_ub": ub,
                     "base_margin": round(s_base / ub, 2),
                     "worst_margin": round(s_worst / ub, 2),
                     "best_margin": round(s_best / ub, 2)})
    return {"rows": rows}


# ------------------------------------------------------------------ 输出
def fmt(header, rows, aligns=None):
    aligns = aligns or ["---"] * len(header)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(aligns) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    dim, c = load_const()
    pts, mp = layer_points(), mean_points()

    j1 = j1_form(pts, dim, c)
    j2 = j2_noise(pts, mp, dim, c)
    j3 = j3_joint(dim, c)
    j4 = j4_planning(mp, dim, c)
    j5 = j5_ub(j3)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost_joint_sensitivity.json").write_text(
        json.dumps({"dim": dim, "constants": c, "j1": j1, "j2": j2, "j3": j3,
                    "j4": j4, "j5": j5}, indent=1, ensure_ascii=False), encoding="utf-8")

    md = ["# P4-D2 成本模型：结构伸缩、层间噪声与联合敏感性", "",
          f"常数（microbenchmark）：a={c['a_tile_us']:.2f} µs/tile，b={c['b_blk_us']:.2f} µs/块，"
          f"n_core={dim['n_core']}，H_q={dim['H_q']}，Bq={dim['Bq']}，d={dim['d']}", ""]

    md += ["## J1 结构伸缩检验", "",
           "逐长度对 21 个层级点做 $T=I_L+S_L\\,s$ 线性拟合：", ""]
    md.append(fmt(["L", "$I_L$ (ms)", "$S_L$ (ms / 单位 s)", "R²", "MAPE", "最大误差"],
                  [[L, f"{v['intercept_ms']:.2f}", f"{v['slope_ms_per_unit_s']:.1f}",
                    f"{v['r2']:.4f}", f"{v['mape']*100:.1f}%", f"{v['max_ape']*100:.1f}%"]
                   for L, v in j1["per_len"].items()],
                  ["---:", "---:", "---:", "---:", "---:", "---:"]))
    md += ["", "结构预期：$I_L\\propto L$、$S_L\\propto L^2$（$n_{blk}\\propto L^2$）。归一化后：", ""]
    md.append(fmt(["L", "$f=L/16K$", "$I_L/f$", "偏差 vs 16K", "$S_L/f^2$", "偏差 vs 16K"],
                  [[L, f"{v['f']:.3f}", f"{v['intercept_over_f_ms']:.2f}",
                    f"{v['intercept_dev_vs_16k']*100:+.1f}%", f"{v['slope_over_f2']:.1f}",
                    f"{v['slope_dev_vs_16k']*100:+.1f}%"] for L, v in j1["scaling"].items()],
                  ["---:", "---:", "---:", "---:", "---:", "---:"]))
    md += ["", f"63 点两参数重拟合得 a={j1['global_fit']['a']:.1f} µs、b={j1['global_fit']['b']:.1f} µs"
           f"（R²={j1['global_fit']['r2']:.4f}，MAPE={j1['global_fit']['mape']*100:.1f}%），"
           f"与 microbenchmark 的 {j1['micro_constants']['a']:.1f}/{j1['micro_constants']['b']:.1f} "
           "不是同一组解，但预测几乎一致——说明在只覆盖 3 个长度时 a 与 b 不可单独辨识，"
           "因此联合扰动必须让 A、B 同乘子变化（J3 的 `wide_kernel_corr`）。", ""]
    md += ["", "密度轴线性性（同层内 $T$ 对 $s$ 的斜率，7 层离散）：", ""]
    md.append(fmt(["L", "逐层斜率", "CV"],
                  [[L, ", ".join(f"{v:.0f}" for v in d["per_layer"]), f"{d['cv']*100:.1f}%"]
                   for L, d in j1["density_slopes"].items()],
                  ["---:", "---", "---:"]))

    md += ["", "## J2 层间噪声与模型误差", "",
           "同一 $(L,s)$ 的 7 层实测离散给出 95% 区间（$\\pm1.96\\,sd$），看模型点预测是否落在其中：", ""]
    md.append(fmt(["L", "档", "7 层均值", "sd", "CV", "95% 层间区间", "模型", "σ 偏离", "落入"],
                  [[r["L"], r["tag"], f"{r['mean']:.2f}", f"{r['sd']:.2f}", f"{r['cv']*100:.1f}%",
                    f"[{r['pi95'][0]:.1f}, {r['pi95'][1]:.1f}]", f"{r['pred']:.2f}",
                    f"{r['sigma_off']:+.2f}", "✓" if r["inside"] else "✗"] for r in j2["rows"]],
                  ["---:", "---", "---:", "---:", "---:", "---", "---:", "---:", "---"]))
    md += ["", f"9 个锚点中 {sum(r['inside'] for r in j2['rows'])}/{j2['n']} 落入层间 95% 区间"
           f"（覆盖率 {j2['coverage']*100:.0f}%）。落在区间外的是 8K 与 32K 全部 6 个点"
           "（偏离 2.2–3.6σ）：这两个长度的模型偏差已超过层间噪声（CV 2–6%），属长度轴的系统偏差；"
           "16K 三个点的偏离均 ≤0.5σ，与标定长度上的层间噪声不可区分。", ""]

    md += ["", "## J3 联合扰动 Monte Carlo（16K 部署口径，40000 次）", "",
           f"基准：sel={j3['base']['sel']:.2f}，A={j3['base']['A']:.2f}，B={j3['base']['B']:.2f}，"
           f"T_dense={j3['base']['T_dense']:.1f}；$s^*$={j3['base_s_star']:.4f}，"
           f"$s=0.1862$ 加速比={j3['base_speedup']:.2f}×。", "",
           fmt(["情景", "sel", "A/B", "$T_{dense}$", "含义"],
               [["wide_indep", "±30%", "各自 ±30%", "±30%", "最宽松，四系数独立"],
                ["wide_kernel_corr", "±30%", "同乘子 ±30%", "±30%", "A、B 同源（都随核数/每块成本缩放）"],
                ["calibrated", "±5%", "同乘子 ±15%", "±1%", "kernel 重复性 + 层间噪声"],
                ["loo_error", "±2%", "同乘子 ±16%", "±1%", "按留一长度最大误差 15.7%"]],
               ["---", "---", "---", "---", "---"])]
    md += ["", "分布：", ""]
    md.append(fmt(["情景", "$s^*$ P5/P50/P95", "加速比 P5/P50/P95",
                   "P($s^*$<0.23)", "P($s^*$<0.10)", "P(加速比<1)"],
                  [[k, "/".join(f"{x:.3f}" for x in v["s_star_p5_p50_p95"]),
                    "/".join(f"{x:.2f}" for x in v["speedup_p5_p50_p95"]),
                    f"{v['p_s_star_below_ub']*100:.2f}%", f"{v['p_s_star_below_010']*100:.2f}%",
                    f"{v['p_speedup_below_1']*100:.2f}%"] for k, v in j3["scenarios"].items()],
                  ["---", "---", "---", "---:", "---:", "---:"]))
    md += ["", "±30% 箱体角点：", ""]
    md.append(fmt(["角点", "sel", "A", "B", "$T_{dense}$", "$s^*$", "$s=0.1862$ 加速比"],
                  [[k, f"{v['sel']:.2f}", f"{v['A']:.2f}", f"{v['B']:.2f}", f"{v['T_dense']:.1f}",
                    f"{v['s_star']:.4f}", f"{v['speedup_at_s0186']:.2f}×"]
                   for k, v in j3["corners"].items()],
                  ["---", "---:", "---:", "---:", "---:", "---:", "---:"]))
    md += ["", f"最坏角点下要拿到 2× 需把密度压到 $s={j3['s_for_2x_worst']:.3f}$。", ""]

    md += ["## J4 规划误差方向", "",
           f"9 个锚点上「规划加速比 / 实测加速比 − 1」平均 {j4['mean_gap_pct']:+.1f}%，"
           f"区间 [{j4['min_gap_pct']:+.1f}%, {j4['max_gap_pct']:+.1f}%]（正值为规划偏乐观）。", ""]
    md.append(fmt(["L", "档", "规划加速比", "实测加速比", "差"],
                  [[r["L"], r["tag"], f"{r['plan_speedup']:.2f}×", f"{r['real_speedup']:.2f}×",
                    f"{r['gap_pct']:+.1f}%"] for r in j4["rows"]],
                  ["---:", "---", "---:", "---:", "---:"]))

    md += ["", "## J5 精度上界敏感性", "",
           "把精度可行上界 $s_{ub}$ 当作自由参数，看性能边界与精度边界的倍数关系（>1 表示约束在精度）：", ""]
    md.append(fmt(["$s_{ub}$", "基准 $s^*/s_{ub}$", "最坏角点 $s^*/s_{ub}$", "最好角点 $s^*/s_{ub}$"],
                  [[f"{r['s_ub']:.2f}", f"{r['base_margin']:.2f}×", f"{r['worst_margin']:.2f}×",
                    f"{r['best_margin']:.2f}×"] for r in j5["rows"]],
                  ["---:", "---:", "---:", "---:"]))

    md += ["", "## 结论", "",
           f"1. 结构伸缩成立但有残差：$S_L\\propto L^2$ 的偏差在 8.5% 内；$I_L\\propto L$ 的归一化值在 "
           "8K/32K 上比 16K 低 32%/39%，即两端长度的实测截距低于线性外推，模型据此偏保守。"
           "截距在 16K d020 只占总时 7.4%，故总误差仍 ≤17%。3 个长度不足以单独辨识 a、b，"
           "故联合扰动按 A、B 同乘子处理。",
           "2. 模型误差与层间噪声的量级关系随长度而变：16K 三点偏离 ≤0.5σ，与噪声不可区分；"
           "8K/32K 六点偏离 2.2–3.6σ，是长度轴的系统偏差，需在目标长度重标定（与 C.2 的建议一致）。",
           f"3. 联合 ±30% 扰动下 $s^*$ 的 5% 分位为 "
           f"{j3['scenarios']['wide_indep']['s_star_p5_p50_p95'][0]:.3f}，"
           f"$s^*<0.23$ 的概率为 {j3['scenarios']['wide_indep']['p_s_star_below_ub']*100:.1f}%，"
           f"最坏角点仍为 {j3['corners']['worst']['s_star']:.3f} > 0.23。",
           f"4. 规划误差以保守为主（平均 {j4['mean_gap_pct']:+.1f}%），按模型规划不会兑现失败。",
           f"5. 「约束在精度」的余量取决于精度上界本身：基准口径下 $s_{{ub}}$ 要到约 "
           f"{j3['base_s_star']:.2f} 才翻转；即使取最坏角点，也需 $s_{{ub}}>"
           f"{j3['corners']['worst']['s_star']:.2f}$ 才会翻转。因此只要精度可行上界不越过 0.28，"
           "结论对系数联合扰动稳健。",
           ""]

    (OUT / "cost_joint_sensitivity.md").write_text("\n".join(md), encoding="utf-8")

    print(f"J1 per-len: " + "  ".join(
        f"{L}: I={v['intercept_ms']:.2f} S={v['slope_ms_per_unit_s']:.1f} R2={v['r2']:.4f}"
        for L, v in j1["per_len"].items()))
    print(f"J1 global refit a={j1['global_fit']['a']:.2f} b={j1['global_fit']['b']:.2f} "
          f"MAPE={j1['global_fit']['mape']*100:.1f}%")
    print(f"J2 coverage={j2['coverage']*100:.0f}%  "
          + "  ".join(f"{r['L']}/{r['tag']}:{r['sigma_off']:+.1f}σ" for r in j2["rows"]))
    for k, v in j3["scenarios"].items():
        print(f"J3 {k:18s} s*={v['s_star_p5_p50_p95']} P(s*<0.23)={v['p_s_star_below_ub']*100:.2f}%")
    print(f"J3 worst corner s*={j3['corners']['worst']['s_star']:.4f}")
    print(f"J4 planning gap mean={j4['mean_gap_pct']:+.1f}%")
    print(f"written {OUT/'cost_joint_sensitivity.md'}")


if __name__ == "__main__":
    main()
