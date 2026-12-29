"""P1.5 计算 bench 分析：块稀疏 attention 的密度扫描、Cube 效率与融合代价。

用法: python p1_analyze_compute.py compute_<ts>.csv [summary.md]

口径（metrics_schema v1.3）：
  - t_eff = t - t_null（pfa 行扣 tiny PFA 基线，cube/vector 行扣对应基线）；
  - TFLOPS = flops / t_eff；launch_bound 行（t <= 1.5·t_null）不报 TFLOPS；
  - eta(s) = TFLOPS(s) / TFLOPS(1.0)，同 L 下相对稠密点的 Cube 效率；
  - 线性理想: t(s) ≈ s·t(1.0)；实际/理想 > 1 说明低密度下效率下降。
"""
import csv
import sys

P = sys.argv[1]
if len(sys.argv) > 2:
    sys.stdout = open(sys.argv[2], "w", encoding="utf-8")

ROWS = list(csv.DictReader(open(P, encoding="utf-8-sig")))


def f(r, k):
    return float(r[k])


def sel(variant, L=None):
    out = [r for r in ROWS if r["variant"] == variant and f(r, "t_us") > 0]
    if L is not None:
        out = [r for r in out if int(r["L"]) == L]
    return sorted(out, key=lambda r: (int(r["L"]), f(r, "density")))


def eff(r):
    return max(f(r, "t_us") - f(r, "t_null_us"), 0.0)


def lb(r):
    return f(r, "t_us") <= 1.5 * f(r, "t_null_us")


def tflops(r):
    if lb(r) or f(r, "flops") <= 0 or eff(r) <= 0:
        return -1.0
    return f(r, "flops") / (eff(r) * 1e-6) / 1e12


def fmt(x, nd=2):
    return "-" if x is None or x < 0 else ("%.*f" % (nd, x))


def at(variant, L, dens):
    for r in sel(variant, L):
        if abs(f(r, "density") - dens) < 1e-3:
            return r
    return None


nulls = {r["variant"]: f(r, "t_us") for r in ROWS if r["variant"].startswith("null")}
print("## 0. 空载基线\n")
print("| 基线 | t (µs) | 说明 |")
print("|---|---|---|")
print("| tiny PFA（1×64×H×D） | %s | 单次融合 attention 的发射+host 开销 |"
      % fmt(nulls.get("null_pfa"), 1))
print("| tiny bmm（64×128×64） | %s | Cube 单算子基线 |" % fmt(nulls.get("null_cube"), 1))
print()

Ls = sorted({int(r["L"]) for r in sel("pfa_gathered")})
print("## 1. 融合路径：gather 后走 PromptFlashAttention（H=%s，MHA）\n"
      % (sel("pfa_gathered")[0]["n_heads"] if sel("pfa_gathered") else "-"))
print("| L | 密度 s | n_sel | t (µs) | t_eff (µs) | TFLOPS | eta(s) | 实际/线性理想 |")
print("|---|---|---|---|---|---|---|---|")
for L in Ls:
    dense = at("pfa_gathered", L, 1.0)
    tf1 = tflops(dense) if dense else -1
    for r in sel("pfa_gathered", L):
        s = f(r, "density")
        tf = tflops(r)
        eta = tf / tf1 if (tf > 0 and tf1 > 0) else -1
        ideal = s * f(dense, "t_us") if dense else -1
        ratio = f(r, "t_us") / ideal if ideal > 0 else -1
        print("| %d | %.3f | %d | %.1f | %s | %s | %s | %s |"
              % (L, s, int(r["n_sel_tokens"]), f(r, "t_us"), fmt(eff(r), 1),
                 fmt(tf, 1), fmt(eta, 3), ("%.2fx" % ratio) if ratio > 0 else "-"))
print()

print("## 1b. 边际成本拟合（t = c + k·n_sel，剥离发射地板）\n")
print("| 变体 | L | 截距 c (µs) | 斜率 k (µs/token) | 边际 TFLOPS | 点数 |")
print("|---|---|---|---|---|---|")
for variant in ("pfa_gathered", "gemm_qk", "bmm_qk_qblocks", "attn_unfused"):
    for L in Ls:
        rs = sel(variant, L)
        if len(rs) < 2:
            continue
        xs = [float(r["n_sel_tokens"]) for r in rs]
        ys = [f(r, "t_us") for r in rs]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 0:
            continue
        k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        c = my - k * mx
        h = int(rs[0]["n_heads"])
        d = int(rs[0]["head_dim"])
        tf_marg = (4 * L * h * d) / (k * 1e-6) / 1e12 if k > 0 else -1
        print("| %s | %d | %s | %s | %s | %d |"
              % (variant, L, fmt(c, 1), fmt(k, 3), fmt(tf_marg, 1), n))
print()

print("## 1c. 局部斜率（相邻密度点之间的边际 TFLOPS）\n")
print("| L | s 区间 | Δn_sel | Δt (µs) | µs/token | 边际 TFLOPS |")
print("|---|---|---|---|---|---|")
for L in Ls:
    rs = sel("pfa_gathered", L)
    for a, b in zip(rs, rs[1:]):
        dn = float(b["n_sel_tokens"]) - float(a["n_sel_tokens"])
        dt = f(b, "t_us") - f(a, "t_us")
        if dn <= 0:
            continue
        h = int(a["n_heads"])
        d = int(a["head_dim"])
        tf = (4 * L * h * d) / (dt / dn * 1e-6) / 1e12 if dt > 0 else -1
        print("| %d | %.2f→%.2f | %d | %.1f | %s | %s |"
              % (L, f(a, "density"), f(b, "density"), int(dn), dt,
                 fmt(dt / dn, 3), fmt(tf, 1)))
print()

print("## 2. 纯 QK GEMM：扁平 gather vs 按 q 块分批\n")
print("| L | s | n_sel | 扁平 bmm t (µs) | TFLOPS | 按 q 块 bmm t (µs) | TFLOPS | 分批/扁平 |")
print("|---|---|---|---|---|---|---|---|")
for L in Ls:
    for r in sel("gemm_qk", L):
        s = f(r, "density")
        b = at("bmm_qk_qblocks", L, s)
        ratio = (f(b, "t_us") / f(r, "t_us")) if b else -1
        print("| %d | %.3f | %d | %.1f | %s | %s | %s | %s |"
              % (L, s, int(r["n_sel_tokens"]), f(r, "t_us"), fmt(tflops(r), 1),
                 fmt(f(b, "t_us"), 1) if b else "-", fmt(tflops(b), 1) if b else "-",
                 ("%.2fx" % ratio) if ratio > 0 else "-"))
print()

print("## 3. 融合 vs 不融合（QK+softmax+PV，score 矩阵物化到 HBM）\n")
print("| L | s | n_sel | PFA 融合 t (µs) | 不融合 t (µs) | 放大 | 其中 softmax t (µs) | softmax 占比 |")
print("|---|---|---|---|---|---|---|---|")
for L in Ls:
    for r in sel("attn_unfused", L):
        s = f(r, "density")
        p = at("pfa_gathered", L, s)
        sm = at("softmax_score", L, s)
        ratio = (f(r, "t_us") / f(p, "t_us")) if p else -1
        share = (f(sm, "t_us") / f(r, "t_us") * 100) if sm else -1
        print("| %d | %.3f | %d | %s | %.1f | %s | %s | %s |"
              % (L, s, int(r["n_sel_tokens"]), fmt(f(p, "t_us"), 1) if p else "-",
                 f(r, "t_us"), ("%.2fx" % ratio) if ratio > 0 else "-",
                 fmt(f(sm, "t_us"), 1) if sm else "-",
                 ("%.1f%%" % share) if share >= 0 else "-"))
print()

gqa = sel("pfa_gqa28")
if gqa:
    print("## 4. GQA 校验（28 Q head / 4 KV head，s=0.50）\n")
    print("| L | n_sel | t (µs) | t_eff (µs) | TFLOPS | 同 L 同密度 MHA 的 TFLOPS |")
    print("|---|---|---|---|---|---|")
    for r in gqa:
        L = int(r["L"])
        p = at("pfa_gathered", L, 0.5)
        print("| %d | %d | %.1f | %s | %s | %s |"
              % (L, int(r["n_sel_tokens"]), f(r, "t_us"), fmt(eff(r), 1),
                 fmt(tflops(r), 1), fmt(tflops(p), 1) if p else "-"))
    print()

print("## 5. 外推：每层 / 28 层 / 端到端\n")
print("| 场景 | 每层 attention | 28 层 | 对照 dense 层 | 占 dense 二次项 |")
print("|---|---|---|---|---|")
for L in Ls:
    dense = at("pfa_gathered", L, 1.0)
    if not dense:
        continue
    h = int(dense["n_heads"])
    k = 28.0 / h   # 外推到 Qwen2.5-7B 的 28 个 Q head（H=4 时 ×7，H=28 时 ×1）
    per_layer_ms = k * f(dense, "t_us") / 1000.0
    print("| %dK dense（校验点） | %.2f ms | %.1f ms | %.1f ms | %.1f%% |"
          % (L // 1024, per_layer_ms, per_layer_ms * 28, 5440.0 / 28 * (L / 16384.0) ** 2,
             100.0 * per_layer_ms / (5440.0 / 28 * (L / 16384.0) ** 2)))
    for s in (0.5, 0.3, 0.1):
        r = at("pfa_gathered", L, s)
        if not r:
            continue
        t_ms = k * f(r, "t_us") / 1000.0
        print("| %dK s=%.1f | %.2f ms | %.1f ms | %.1f ms | %.1f%% |"
              % (L // 1024, s, t_ms, t_ms * 28, 5440.0 / 28 * (L / 16384.0) ** 2,
                 100.0 * t_ms / (5440.0 / 28 * (L / 16384.0) ** 2)))
print()
print("> 放大口径：实测 head 数见各行 `n_heads`；Qwen2.5-7B 为 28 Q head / 4 KV head，"
      "QK/PV 的 FLOPs 随 Q head 数线性增长，按 28/H 外推（H=4 时 ×7）。")
print("> dense 层对照 = 5.44 s / 28 层，按 L² 缩放（P0 拟合 b=2.267e-8 s/token²）。")
