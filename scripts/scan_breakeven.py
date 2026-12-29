"""P1.7 break-even 面扫描：L × B（块大小）× 打分代理 × 密度 s。

输入：results/p1/constants_20261109.json（P1.6 标定常数）+ P0 基线（c/a/b）
输出：results/p1/breakeven_20261109.md / breakeven_20261109.json
依赖：model_cost.py（纯 Python，无需 torch / NPU）
对应：04_工作路线.md P1.7，EXP-20261109-09

口径：
- 融合实现：score / select / gather 全部融进 compute kernel，T = compute
- 分离实现：四段各自发射，T = score + select + gather + compute
- B 依赖：P1.4 搬运在 B=64/128/256 上放大率 1.00–1.05（按无关处理）；
  P1.5 计算只测了 B=64（B 增大只会更对齐 16×16 fractal，按不变处理，属保守）；
  B 只通过 select 的 n_blk 与精度粒度起作用。
- 打分代理成本：meanpool / amax 实测；minmax（aminmax 两趟）实测；
  diag 为解析估算（XAttention 融合式，未实测，P2 校准），按每块一条反对角线下界。
- L=4K/8K 为 P0 二次项外推，64K 超出实测范围，均标注。
- attention 级 break-even s* 在"计算线性于 s"的标定模型下退化到 1.00，
  故主表用等 TTFT 加速密度线，而不是 s*。
"""
import json
import math

import model_cost as mc

OUT = mc.P1
H_Q, H_KV, D, BQ, N = mc.H_Q, mc.H_KV, mc.D, mc.BQ, mc.N_LAYERS

# 必须用标定后的常数：model_cost.CONST 的模块默认值是标定前的占位值
_CAL = json.loads((OUT / "constants_20261109.json").read_text(encoding="utf-8"))
mc.CONST.update(_CAL["constants"])

L_LIST = [4096, 8192, 16384, 32768, 65536]
B_LIST = [64, 128, 256]
S_LIST = [0.05, 0.1, 0.2, 0.3, 0.5]
TARGETS = [1.3, 1.5, 2.0, 3.0]

PROXY = {
    "meanpool": {"passes": 1, "risk": "中", "note": "均值池化，易漏竖线/斜线"},
    "amax": {"passes": 1, "risk": "中", "note": "单趟 amax，峰值敏感"},
    "minmax": {"passes": 2, "risk": "低", "note": "真上界（Quest 式），两趟"},
    "diag": {"diag": True, "risk": "低-中", "note": "反对角线（XAttention），解析估算"},
}


# ---------------------------------------------------------------- 分段成本

def score_us(L, proxy, bq=BQ):
    c = mc.CONST
    kb = L * H_KV * D * 2
    if proxy == "diag":
        flops = 0.5 * 2.0 * L * L * D / bq * H_KV      # 因果半区
        t_cube = flops / (c["tflops_ref"] * 1e12) * 1e6
        t_mem = c["launch_vector_us"] + kb / (c["bw_score_gbps"] * 1e3)
        return max(t_cube, t_mem)
    return c["launch_vector_us"] + PROXY[proxy]["passes"] * kb / (c["bw_score_gbps"] * 1e3)


def select_us(L, B, method="mask", m=None):
    """m = 需要排序的分数向量数：prefill 为 n_qblk×H_q，decode 为 H_kv（或 1）。"""
    c = mc.CONST
    if method == "mask":
        return c["select_mask_us"]
    if m is None:
        m = math.ceil(L / BQ) * H_Q
    n_blk = math.ceil(L / B)
    if method == "topk":
        return c["sel_topk_c_us"] + m * n_blk * c["sel_topk_ns_per_blk"] * 1e-3
    raise ValueError(method)


def gather_us(L, s, B=64):
    c = mc.CONST
    nbytes = 2 * s * L * H_KV * D * 2
    return c["launch_gather_us"] + nbytes / (c["bw_gather_gbps"] * 1e3)


def compute_us(L, s):
    return mc.compute_us(L, s)


def layer_us(L, s, B, proxy, method="mask", fused=True):
    t = compute_us(L, s)
    if not fused:
        t += score_us(L, proxy) + select_us(L, B, method) + gather_us(L, s, B)
    return t


def breakeven_s(L, B, proxy, method="mask", fused=True):
    """T_sparse = T_dense(attention) 的密度；>1 表示无 break-even。"""
    dense_layer = mc.dense_ref_us(L) / N
    o = compute_us(L, 0.0)
    k = compute_us(L, 1.0) - o
    if not fused:
        o += score_us(L, proxy) + select_us(L, B, method) + gather_us(L, 0.0, B)
        k += gather_us(L, 1.0) - gather_us(L, 0.0)
    return (dense_layer - o) / k


def s_needed(L, target, B, proxy, method="mask", fused=True):
    """达到 TTFT 加速 target 所需的密度；None 表示不可达。"""
    td = mc.ttft_dense_us(L)
    base = td - mc.dense_ref_us(L)
    o = compute_us(L, 0.0)
    k = compute_us(L, 1.0) - o
    if not fused:
        o += score_us(L, proxy) + select_us(L, B, method) + gather_us(L, 0.0, B)
        k += gather_us(L, 1.0) - gather_us(L, 0.0)
    need = td / target - base - N * o
    if need < 0:
        return None
    s = need / (N * k)
    return None if s > 1.0 else s


def ttft_us(L, s, B, proxy, method="mask", fused=True):
    return (mc.ttft_dense_us(L) - mc.dense_ref_us(L)
            + N * layer_us(L, s, B, proxy, method, fused))


# ---------------------------------------------------------------- decode 一阶

LAUNCH_DECODE_US = 76.0      # 单算子发射地板（P1.2 vector null），decode 每层一个 attention op


def decode_us(L, s, B, proxy, method="mask", batch=1):
    """单步 decode 时间（µs）：发射地板 + 读选中块 + 元数据 + 一次整层选择。"""
    c = mc.CONST
    payload = 2 * s * L * H_KV * D * 2
    meta = (math.ceil(L / B) * 2 * D * 2) if proxy == "minmax" else 0
    per_layer = (LAUNCH_DECODE_US + (payload + meta) / (c["bw_gather_gbps"] * 1e3)
                 + select_us(L, B, method, m=H_KV))
    return per_layer * N / batch


def decode_dense_us(L, batch=1):
    c = mc.CONST
    payload = 2 * L * H_KV * D * 2
    return (LAUNCH_DECODE_US + payload / (c["bw_score_gbps"] * 1e3)) * N / batch


def decode_knee(L, B=64, method="mask"):
    """速度拐点：选择开销 + 发射地板 = 选中块搬运量时的密度。"""
    c = mc.CONST
    unit = 2 * L * H_KV * D * 2 / (c["bw_gather_gbps"] * 1e3)
    return (select_us(L, B, method, m=H_KV) + LAUNCH_DECODE_US) / unit


# ---------------------------------------------------------------- 输出

def main():
    rows = []
    for L in L_LIST:
        for B in B_LIST:
            for p in PROXY:
                rows.append({
                    "L": L, "B": B, "proxy": p,
                    "s_star_sep": breakeven_s(L, B, p, "mask", fused=False),
                    "s_star_fused": breakeven_s(L, B, p, "mask", fused=True),
                    "s_need": {t: s_needed(L, t, B, p) for t in TARGETS},
                    "score_us": score_us(L, p),
                    "select_mask_us": select_us(L, B, "mask"),
                    "select_topk_us": select_us(L, B, "topk"),
                    "gather0_us": gather_us(L, 0.0, B),
                    "compute1_us": compute_us(L, 1.0),
                    "dense_layer_us": mc.dense_ref_us(L) / N,
                })

    lines = []
    w = lines.append
    w("# P1.7 break-even 面与候选配置\n")
    w("> 由 `scripts/scan_breakeven.py` 生成；常数取自 `results/p1/constants_20261109.json`")
    w("> （标定值，不是 model_cost.py 里的占位默认值）。口径见 `scripts/metrics_schema.md` v1.4。\n")

    w("## 1. attention 级 break-even 密度 s*\n")
    w("| L | s*（四个代理的区间，分离实现） | s*（融合实现） |")
    w("|---|---|---|")
    for L in L_LIST:
        sel = [r for r in rows if r["L"] == L and r["B"] == 64]
        lo = min(r["s_star_sep"] for r in sel)
        hi = max(r["s_star_sep"] for r in sel)
        rng = "%.2f" % lo if round(lo, 2) == round(hi, 2) else "%.2f–%.2f" % (lo, hi)
        w("| %d | %s | %.2f |" % (L, rng, min(r["s_star_fused"] for r in sel)))
    w("")
    w("> **s* 退化到 1.00–1.01 是模型性质，不是结论**：P1.5 标定的计算段边际成本")
    w("> 对密度线性（η=0.97–1.00，无低密度惩罚），因此任何 s<1 在 attention 层都")
    w("> 略快于稠密。真正有约束力的是端到端 TTFT 目标，见 §2。\n")

    w("## 2. 等 TTFT 加速密度线（B=64，分离实现，阈值选择）\n")
    w("表中数字 = 达到该 TTFT 加速所需的密度 s；— 表示不可达。")
    w("代理取 amax；换 meanpool/minmax/diag 后 s 的变化 <0.01（见 §3）。\n")
    w("| L | 1.3× | 1.5× | 2.0× | 3.0× | 稠密 TTFT (s) | 物理上限 |")
    w("|---|---|---|---|---|---|---|")
    for L in L_LIST:
        cells = []
        for t in TARGETS:
            s = s_needed(L, t, 64, "amax", "mask", fused=False)
            cells.append("—" if s is None else "%.2f" % s)
        ceil_ = 1.0 / (1.0 - mc.dense_ref_us(L) / mc.ttft_dense_us(L))
        w("| %d | %s | %.1f | %.2f× |"
          % (L, " | ".join(cells), mc.ttft_dense_us(L) / 1e6, ceil_))
    w("")
    w("> 物理上限 = 1/(1−二次项占比)：4K 为 %.2f×，1.3× 已不可达；8K 上限 %.2f×，"
      "1.5× 不可达；"
      % (1 / (1 - mc.dense_ref_us(4096) / mc.ttft_dense_us(4096)),
         1 / (1 - mc.dense_ref_us(8192) / mc.ttft_dense_us(8192))))
    w("> 16K 为 %.2f×、32K 为 %.2f×。64K 的稠密 TTFT 是 P0 二次项外推值，未经实测。\n"
      % (1 / (1 - mc.dense_ref_us(16384) / mc.ttft_dense_us(16384)),
         1 / (1 - mc.dense_ref_us(32768) / mc.ttft_dense_us(32768))))

    w("## 3. 代理成本差异（B=64，µs/层）\n")
    w("| L | meanpool | amax | minmax | diag | compute(s=0.2) | score 占 compute |")
    w("|---|---|---|---|---|---|---|")
    for L in L_LIST:
        sc = {p: score_us(L, p) for p in PROXY}
        comp = compute_us(L, 0.2)
        w("| %d | %.0f | %.0f | %.0f | %.0f | %.0f | %.2f%% |"
          % (L, sc["meanpool"], sc["amax"], sc["minmax"], sc["diag"], comp,
             max(sc.values()) / comp * 100))
    w("")

    w("## 4. B 敏感性（L=32768，amax；select 成本按分离路径给出）\n")
    w("| B | select(topk) µs | 1.5× 所需 s | 精度粒度 B/L | 块粗化倍数 |")
    w("|---|---|---|---|---|")
    base = None
    for r in rows:
        if r["L"] != 32768 or r["proxy"] != "amax":
            continue
        s15 = r["s_need"][1.5]
        waste = 1.0 if base is None else r["B"] / base
        if base is None:
            base = r["B"]
        w("| %d | %.0f | %.2f | %.2f%% | %.0f× |"
          % (r["B"], r["select_topk_us"], s15, r["B"] / 32768 * 100, waste))
    w("")
    w("> 成本对 B 不敏感（select 只占 compute 的 0.1%），但块越大，同一密度下")
    w("> 被整块保留的无关 token 越多；B=64 在精度粒度上占优，且无成本代价。\n")

    w("## 5. 分段成本分解（B=64，amax，s=0.20，L=32768，µs/层）\n")
    w("| 段 | 时间 | 占稀疏层 |")
    w("|---|---|---|")
    parts = [("score", score_us(32768, "amax")), ("select(mask)", select_us(32768, 64, "mask")),
             ("gather", gather_us(32768, 0.2)), ("compute", compute_us(32768, 0.2))]
    tot = sum(v for _, v in parts)
    for name, v in parts:
        w("| %s | %.0f | %.2f%% |" % (name, v, v / tot * 100))
    w("")
    w("> prefill 长上下文下稀疏层由 compute 绝对主导，其余三段合计 <1%；")
    w("> 因此 P2 的工程重点是把 compute 效率（η、融合）做实，而不是继续压选择/搬运。\n")

    w("## 6. decode 一阶估算（单步，B=64，阈值选择，minmax 元数据）\n")
    w("| L | 稠密 (ms) | s=0.05 | s=0.10 | s=0.20 | s=0.30 | 速度拐点 s | 发射地板占比 |")
    w("|---|---|---|---|---|---|---|---|")
    dec = []
    for L in (16384, 32768, 65536):
        td = decode_dense_us(L) / 1e3
        cells = []
        for s in (0.05, 0.1, 0.2, 0.3):
            sp = decode_us(L, s, 64, "minmax", "mask") / 1e3
            cells.append("%.2f×" % (td / sp))
        knee = decode_knee(L)
        floor = LAUNCH_DECODE_US * N / (td * 1e3)
        dec.append({"L": L, "dense_ms": td, "s_knee": knee, "floor_share": floor,
                    "topk_s005": td / (decode_us(L, 0.05, 64, "minmax", "topk") / 1e3)})
        w("| %d | %.1f | %s | %.2f | %.0f%% |"
          % (L, td, " | ".join(cells), knee, floor * 100))
    w("")
    w("| L | s=0.05 阈值 | s=0.05 top-k |")
    w("|---|---|---|")
    for d in dec:
        w("| %d | %.2f× | %.2f× |" % (d["L"], d["dense_ms"] / (
            decode_us(d["L"], 0.05, 64, "minmax", "mask") / 1e3), d["topk_s005"]))
    w("")
    w("> 速度拐点 = 整层选择开销与发射地板之和与选中块搬运相等时的密度；低于该点再稀疏，时间几乎不变。")
    w("> 稠密读按 205.8 GB/s、选中块按 90.9 GB/s（gather 路径）：s→1 时稀疏反而比稠密慢 2.26×，"
      "所以 decode 必须配 s≤0.2；")
    w("> 拐点随 L 增大而下降，可用稀疏区间随 L 变宽。16K 下发射地板（76 µs×28=2.1 ms）"
      "占稠密 decode 的 %.0f%%，选择方式（阈值 vs top-k）直接决定是否划算。\n"
      % (LAUNCH_DECODE_US * N / decode_dense_us(16384) * 100))

    cands = [
        {"id": "C1", "name": "激进·池化+阈值", "B": 64, "proxy": "meanpool",
         "sel": "mask", "s": 0.10, "risk": "中"},
        {"id": "C2", "name": "均衡·amax+阈值", "B": 64, "proxy": "amax",
         "sel": "mask", "s": 0.20, "risk": "中"},
        {"id": "C3", "name": "保守·minmax 上界", "B": 64, "proxy": "minmax",
         "sel": "topk", "s": 0.30, "risk": "低"},
    ]
    w("## 7. 帕累托候选\n")
    w("| ID | 配置 | L | B | 代理 | 选择 | s | 16K TTFT | 32K TTFT | 64K TTFT | 精度风险 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cands:
        cells = []
        for L in (16384, 32768, 65536):
            cells.append("%.2f×" % (mc.ttft_dense_us(L)
                                    / ttft_us(L, c["s"], c["B"], c["proxy"], c["sel"])))
        w("| %s | %s | ≥16K | %d | %s | %s | %.2f | %s | %s |"
          % (c["id"], c["name"], c["B"], c["proxy"], c["sel"], c["s"],
             " | ".join(cells), c["risk"]))
    w("")
    w("> 三个候选在 16K 的预测 TTFT 加速分别为 1.79×/1.65×/1.52×，均 >1.3×（G1 条件 2 满足）。")
    w("> 64K 列为 P0 外推值，仅作趋势参考。")
    w("> decode 侧另配：L≥32K 时 s≤0.10 + 阈值 mask（s=0.05 预测 2.31×/3.41×）；")
    w("> 16K 必须用阈值而非 top-k，否则收益归零。\n")

    w("## 8. H2 第一版答案（精度拐点 vs 速度拐点）\n")
    w("H2 原文：decode 的精度拐点晚于速度拐点，先被选择开销卡住，而不是先掉精度。\n")
    d16 = decode_dense_us(16384) / decode_us(16384, 0.05, 64, "minmax", "mask")
    d32 = decode_dense_us(32768) / decode_us(32768, 0.05, 64, "minmax", "mask")
    d64 = decode_dense_us(65536) / decode_us(65536, 0.05, 64, "minmax", "mask")
    w("| 阶段 | 速度约束 | 精度约束（文献口径，待 P2.5/P3 实测） | 结论 |")
    w("|---|---|---|---|")
    w("| prefill | compute 线性于 s，无速度拐点（s*≈1.00） | 块稀疏 + 竖斜线检测在 s≈0.10 附近开始掉点 | "
      "速度不构成约束，精度是唯一约束；s=0.10–0.20 可拿 1.65–1.79×（16K） |")
    w("| decode 16K | 拐点 s≈%.2f；s=0.05 阈值 %.2f×、top-k %.2f× | 文献 s≈0.05 仍可接受 | "
      "区间 [0.05, %.2f]，但收益高度依赖选择方式：top-k 几乎无收益，阈值才有 %.2f× |"
      % (decode_knee(16384), d16,
         decode_dense_us(16384) / decode_us(16384, 0.05, 64, "minmax", "topk"),
         decode_knee(16384), d16))
    w("| decode 32K | 拐点 s≈%.2f；s=0.05 阈值 %.2f× | 同上 | 区间 [0.05, %.2f]，H2 成立 |"
      % (decode_knee(32768), d32, decode_knee(32768)))
    w("| decode 64K | 拐点 s≈%.2f；s=0.05 阈值 %.2f× | 同上 | 区间 [0.05, %.2f]，H2 成立且更宽 |"
      % (decode_knee(65536), d64, decode_knee(65536)))
    w("")
    w("**结论**：H2 方向成立，但成立条件比原假设更窄——不是「选择开销」单独卡住 decode，")
    w("而是 **发射地板 + 选择开销 + gather 带宽** 三者之和。16K 时发射地板已占稠密 decode 的 %.0f%%，"
      % (LAUNCH_DECODE_US * N / decode_dense_us(16384) * 100))
    w("选择若用 top-k（约 151 µs/层）几乎吃掉全部收益，必须退化为阈值 mask（58 µs/层）；")
    w("L≥32K 后带宽项占主导，H2 的「先速度后精度」才稳定成立。")
    w("这个修正本身是 P1 的可交付结论，P3 需用实测替换文献精度口径。\n")

    w("## 9. 局限与待验证\n")
    w("1. **精度轴没有实测**：候选表的「精度风险」来自文献定性排序（minmax 上界 > diag > amax ≈ meanpool），"
      "不是 310P 上的任务精度；P2.5 与 P3 必须补 RULER/长文本实测。")
    w("2. **compute 的 B 依赖未测**：P1.5 只测 B=64。若 B=128/256 的 Cube 效率显著更高，"
      "§4 的「B=64 占优」需重估；P2.3 应补一组 B 扫描。")
    w("3. **diag 为解析估算**：按每块一条反对角线建模，是 XAttention 的成本下界；"
      "实际 stride 与融合方式会改变量级，P2 必须实测。")
    w("4. **64K 为外推**：P0 基线只在 16K 附近标定，64K 的 TTFT 与 decode 数字均超出实测范围。")
    w("5. **decode 未含 batch>1**：批处理会摊薄发射地板，16K 的结论可能反转，P3 需按 batch 重扫。\n")

    w("## 10. 运行记录与复现\n")
    w("本任务纯离线，**不需要板端执行**：输入全部来自已归档的 P1.2–P1.5 原始 CSV 与 P1.6 常数 JSON。\n")
    w("```bash")
    w("cd scripts")
    w("python scan_breakeven.py          # 生成 results/p1/breakeven_20261109.md 与 .json")
    w("```\n")
    w("输入文件：")
    w("- `results/p1/constants_20261109.json`（P1.6 标定常数，扫描前显式 load 覆盖 model_cost.CONST）")
    w("- `results/p1/model_grid_20261109.md`（P1.6 的 L×s 网格，用于交叉核对 §2 的 16K/32K 行）\n")
    w("踩坑记录：")
    w("1. **`model_cost.CONST` 是标定前的占位默认值**（top-k 斜率 0.4 而非 0.248 ns、截距 165 而非 150.8 µs）。"
      "直接 `import model_cost` 用 CONST 会让选择成本高估 60%，必须先读 `constants_20261109.json` 覆盖。")
    w("2. **选择成本的 M 口径分阶段**：prefill 是 `n_qblk × H_q`（32K 下 7168 个向量），"
      "decode 是 `H_kv`（4 个）。用 prefill 的 M 去算 decode，会把选择成本放大 1800×，"
      "得出「稀疏 decode 慢 3×」的错误结论。")
    w("3. **attention 级 s* 在标定模型下必然退化**：计算段边际成本线性于 s，"
      "所以 s*≈1.00。这不是 bug，说明「break-even 面」必须画在端到端指标上。")
    w("4. **gather 带宽只有连续读的 44%**（90.9 vs 205.8 GB/s）：高密度下稀疏反而更慢，"
      "所以 decode 候选必须限定 s≤0.2，不能只看 FLOPs 省了多少。\n")

    md = OUT / "breakeven_20261109.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print("md -> %s" % md)

    data = {"generated": "2026-11-09", "exp_id": "EXP-20261109-09",
            "dim": {"H_q": H_Q, "H_kv": H_KV, "d": D, "Bq": BQ, "n_layers": N},
            "constants": mc.CONST, "scan": rows, "decode": dec, "candidates": cands}
    js = OUT / "breakeven_20261109.json"
    js.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("json -> %s" % js)


if __name__ == "__main__":
    main()
