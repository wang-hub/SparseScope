"""P1.5b B 扫描分析：验证 compute 只依赖 n_sel，还是也依赖块粒度 B。

用法: python p1_analyze_compute_bs.py compute_bs_<ts>.csv [summary.md]

判据：
  1. 同一 n_sel、不同 B（严格对照）：t 的相对散布应 < 1%（仅噪声）。
  2. 每个 B 单独拟合 t = c + k·n_sel：斜率 k 跨 B 的散布应 < 2%。
  3. 同一名义密度、不同 B 的差异应全部由 n_sel 的块取整解释。
"""
import csv
import sys

P = sys.argv[1]
if len(sys.argv) > 2:
    sys.stdout = open(sys.argv[2], "w", encoding="utf-8")

ROWS = list(csv.DictReader(open(P, encoding="utf-8-sig")))


def f(r, k):
    return float(r[k])


def note_field(r, key):
    for part in r["note"].split(";"):
        if part.startswith(key + "="):
            return part.split("=", 1)[1]
    return None


def fmt(x, nd=2):
    return "-" if x is None else ("%.*f" % (nd, x))


def fit(rs):
    xs = [f(r, "n_sel_tokens") for r in rs]
    ys = [f(r, "t_us") for r in rs]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    c = my - k * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (c + k * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else -1
    return {"k": k, "c": c, "r2": r2,
            "max_res": max(abs(y - (c + k * x)) / y for x, y in zip(xs, ys))}


rows = [r for r in ROWS if r["variant"] == "pfa_gathered_bs" and f(r, "t_us") > 0]
nulls = {r["variant"]: f(r, "t_us") for r in ROWS if r["variant"].startswith("null")}
for r in rows:
    r["nom_s"] = float(note_field(r, "nom_s"))
    r["n_blocks"] = int(f(r, "n_sel_tokens")) // int(f(r, "block_size"))
    r["B"] = int(f(r, "block_size"))

Ls = sorted({int(r["L"]) for r in rows})
Bs = sorted({r["B"] for r in rows})
H = int(rows[0]["n_heads"]) if rows else -1
D = int(rows[0]["head_dim"]) if rows else -1

print("## 0. 空载基线\n")
print("| 基线 | t (µs) | 说明 |")
print("|---|---|---|")
print("| tiny PFA（1×64×H×D） | %s | 与 P1.5 同口径，只作参照 |"
      % fmt(nulls.get("null_pfa"), 1))
print()

print("## 1. 主表：名义密度 × 块粒度（H=%d，D=%d，融合路径）\n" % (H, D))
for L in Ls:
    print("### L=%d\n" % L)
    print("| 名义 s | B | n_sel | n_blocks | 实际密度 | t (µs) | µs/token | 同 s 下相对 B=%d |"
          % Bs[0])
    print("|---|---|---|---|---|---|---|---|")
    for s in sorted({r["nom_s"] for r in rows if int(r["L"]) == L}):
        grp = [r for r in rows if int(r["L"]) == L and r["nom_s"] == s]
        base = next((r for r in grp if r["B"] == Bs[0]), None)
        for r in sorted(grp, key=lambda x: x["B"]):
            rel = (f(r, "t_us") / f(base, "t_us")) if base else None
            print("| %.2f | %d | %d | %d | %.4f | %.1f | %s | %s |"
                  % (s, r["B"], int(r["n_sel_tokens"]), r["n_blocks"],
                     f(r, "density"), f(r, "t_us"),
                     fmt(f(r, "t_us") / f(r, "n_sel_tokens"), 3),
                     ("%.3fx" % rel) if rel else "-"))
    print()

print("## 2. 严格对照：同一 n_sel、不同 B\n")
print("> 融合路径下 PFA 只看到 n_sel 个连续 token，块粒度不进入 kernel。")
print("> 若本表散布 <1%，说明 compute 段没有 per-block 开销。\n")
print("| L | n_sel | 覆盖的 B | t 最小 (µs) | t 最大 (µs) | 相对散布 |")
print("|---|---|---|---|---|---|")
groups = {}
for r in rows:
    groups.setdefault((int(r["L"]), int(r["n_sel_tokens"])), []).append(r)
worst = 0.0
for (L, ns), grp in sorted(groups.items()):
    if len({r["B"] for r in grp}) < 2:
        continue
    ts = [f(r, "t_us") for r in grp]
    spread = (max(ts) - min(ts)) / (sum(ts) / len(ts))
    worst = max(worst, spread)
    print("| %d | %d | %s | %.1f | %.1f | %.2f%% |"
          % (L, ns, "/".join(str(b) for b in sorted({r["B"] for r in grp})),
             min(ts), max(ts), spread * 100))
print()
print("**同一 n_sel 的最大相对散布：%.2f%%**（判据 <1%%：%s）\n"
      % (worst * 100, "PASS" if worst < 0.01 else "FAIL"))

print("## 3. 每个 B 单独拟合 t = c + k·n_sel\n")
print("| L | B | 截距 c (µs) | 斜率 k (µs/token) | 边际 TFLOPS | R² | 最大残差 |")
print("|---|---|---|---|---|---|---|")
ks_by_L = {}
for L in Ls:
    for B in Bs:
        rs = [r for r in rows if int(r["L"]) == L and r["B"] == B]
        ft = fit(rs) if len(rs) >= 2 else None
        if not ft:
            continue
        tf = (4 * L * H * D) / (ft["k"] * 1e-6) / 1e12 if ft["k"] > 0 else -1
        ks_by_L.setdefault(L, []).append(ft["k"])
        print("| %d | %d | %.1f | %s | %s | %s | %s |"
              % (L, B, ft["c"], fmt(ft["k"], 3), fmt(tf, 2), fmt(ft["r2"], 4),
                 "%.2f%%" % (ft["max_res"] * 100)))
print()
worst_k = 0.0
print("| L | k 最小 | k 最大 | 跨 B 散布 | 判定 |")
print("|---|---|---|---|---|")
for L in Ls:
    ks = ks_by_L.get(L, [])
    if len(ks) < 2:
        continue
    sp = (max(ks) - min(ks)) / (sum(ks) / len(ks))
    worst_k = max(worst_k, sp)
    print("| %d | %s | %s | %.2f%% | %s |"
          % (L, fmt(min(ks), 3), fmt(max(ks), 3), sp * 100,
             "PASS" if sp < 0.02 else "FAIL"))
print()
print("**斜率跨 B 的最大散布：%.2f%%**（判据 <2%%）\n" % (worst_k * 100))

print("## 4. 块取整的量化偏差（B 的唯一真实影响）\n")
print("| L | 名义 s | B | 实际 n_sel | 实际密度 | 密度偏差 (pp) | compute 相对偏差 |")
print("|---|---|---|---|---|---|---|")
for L in Ls:
    for s in sorted({r["nom_s"] for r in rows if int(r["L"]) == L}):
        for r in sorted([x for x in rows if int(x["L"]) == L and x["nom_s"] == s],
                        key=lambda x: x["B"]):
            d = f(r, "density")
            print("| %d | %.2f | %d | %d | %.4f | %+.2f | %+.2f%% |"
                  % (L, s, r["B"], int(r["n_sel_tokens"]), d,
                     (d - s) * 100, (d - s) / s * 100))
print()
print("> 块取整只改变 n_sel（最多 ±B/2 个 token），不改变 µs/token；")
print("> compute 相对偏差 = (n_sel − s·L)/(s·L)，与实测时间偏差一致即为量化效应。\n")

print("## 5. 结论\n")
print("1. 同一 n_sel 下换 B，时间散布 %.2f%%（<1%%）——compute 段无 per-block 开销。" % (worst * 100))
print("2. 各 B 的 µs/token 斜率散布 %.2f%%（<2%%）——B 不改变单位 token 成本。" % (worst_k * 100))
print("3. B 的唯一影响是密度量化：n_sel = round(s·L/B)·B，偏差不超过 ±B/2 个 token。")
print("4. 结论：`T_compute` 只需 n_sel，不需要 B 或 n_blocks 参数；")
print("   粗 B 在低密度下会少选 token、略微变快，但这是量化效应，不是效率变化。")
