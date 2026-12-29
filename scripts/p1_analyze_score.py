"""P1.2 打分 bench 分析：16K / 32K / 64K 三档对比，输出代理成本表。

用法: python p1_analyze_score.py score_16k.csv score_32k.csv score_64k.csv

口径说明：
  - 单算子发射地板 ~76 µs（vector）。16K 用例（16 MB）的实测耗时贴近地板，
    无法分辨真实带宽，一律标记 launch_bound，不参与带宽结论。
  - 32K 用例（32 MB）受缓存部分命中影响偏乐观；64K 用例（64 MB）为稳态，
    作为 HBM 读带宽口径。
  - 全量 QK 与反对角线需物化 L×L score 矩阵，只在 16K 测，标注 isolated。
"""
import csv
import sys

P16, P32, P64 = sys.argv[1], sys.argv[2], sys.argv[3]
P0_QUAD_16K_S = 5.44  # P0 拟合：16K(15491 tok) prefill 二次项耗时，见 05 报告 §3.1


def load(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


R = {"16K": load(P16), "32K": load(P32), "64K": load(P64)}


def row(rows, variant, B=None):
    for r in rows:
        if r["variant"] == variant and (B is None or int(r["block_size"]) == B):
            return r
    return None


def qk(rows, prefill):
    """qk_exact 的 prefill/decode 共用 variant，用 block_size 与 flops 区分。"""
    for r in rows:
        if r["variant"] != "qk_exact":
            continue
        is_pref = int(r["block_size"]) > 0 and float(r["flops"]) > 0
        if is_pref == prefill:
            return r
    return None


def f(r, k):
    return float(r[k])


def null_of(rows, unit="vector"):
    return f(row(rows, "null"), "t_us")


def eff(r):
    """t_eff = t - 同 unit 空载基线，下界 0。"""
    return max(f(r, "t_us") - f(r, "t_null_us"), 0.0)


def launch_bound(r):
    return f(r, "t_us") <= 1.5 * f(r, "t_null_us")


def bw(r):
    t = eff(r)
    return -1 if (t <= 0 or launch_bound(r)) else f(r, "logical_bytes") / (t * 1e-6) / 1e9


def ns_tok(r, L):
    t = eff(r)
    return -1 if (t <= 0 or launch_bound(r)) else t * 1000.0 / L


def ns_blk(r):
    t = eff(r)
    n = int(r["n_blocks"])
    return -1 if (t <= 0 or launch_bound(r) or n <= 0) else t * 1000.0 / n


def fmt(x, nd=1):
    return "-" if x is None or x < 0 else ("%.*f" % (nd, x))


print("## 1. 发射地板（空载基线，vector unit）\n")
print("| L | null (µs) |")
print("|---|---|")
for k in ("16K", "32K", "64K"):
    print("| %s | %.1f |" % (k, null_of(R[k])))
print()

print("## 2. 内存受限代理（t_eff 已扣发射地板）\n")
print("| 代理 | L | B | t (µs) | t_eff (µs) | 读带宽 (GB/s) | ns/token | ns/block | 判定 |")
print("|---|---|---|---|---|---|---|---|---|")
for v, name in (("minmax", "min-max(aminmax)"), ("amax_only", "amax 单趟"),
                ("meanpool", "均值池化")):
    for k in ("16K", "32K", "64K"):
        L = int(row(R[k], "null")["L"])
        for B in (64, 128, 256):
            r = row(R[k], v, B)
            if not r:
                continue
            flag = "launch_bound" if launch_bound(r) else ("稳态" if k == "64K" else "缓存偏乐观")
            print("| %s | %s | %d | %.1f | %.1f | %s | %s | %s | %s |"
                  % (name, k, B, f(r, "t_us"), eff(r), fmt(bw(r), 0),
                     fmt(ns_tok(r, L), 2), fmt(ns_blk(r), 0), flag))
print()

print("## 3. 元数据后处理（apply，读 n_blk×C 的小张量）\n")
print("| 变体 | L | B | t (µs) | t_eff (µs) | ns/block | 判定 |")
print("|---|---|---|---|---|---|---|")
for v, name in (("minmax_apply", "minmax_apply"), ("meanpool_apply", "meanpool_apply")):
    for k in ("16K", "32K", "64K"):
        for B in (64, 128, 256):
            r = row(R[k], v, B)
            if not r:
                continue
            flag = "launch_bound" if launch_bound(r) else "可测"
            print("| %s | %s | %d | %.1f | %.1f | %s | %s |"
                  % (name, k, B, f(r, "t_us"), eff(r), fmt(ns_blk(r), 0), flag))
print()

print("## 4. 16K 物化 score 的代理（isolated，不代表融合内核）\n")
print("| 变体 | B | t (µs) | 逻辑字节 | 物理字节 | 物理带宽 (GB/s) | 相对全量 QK |")
print("|---|---|---|---|---|---|---|")
qk_pref = qk(R["16K"], prefill=True)
for B in (64, 128, 256):
    r = row(R["16K"], "diag", B)
    if not r:
        continue
    pb = f(r, "physical_bytes")
    phys_bw = pb / (f(r, "t_us") * 1e-6) / 1e9
    print("| diag | %d | %.0f | %d | %d | %.1f | %.0f%% |"
          % (B, f(r, "t_us"), int(f(r, "logical_bytes")), int(pb), phys_bw,
             100.0 * f(r, "t_us") / f(qk_pref, "t_us")))
print("| qk_prefill | - | %.0f | %d | - | - | 100%% (%.2f TFLOPS) |"
      % (f(qk_pref, "t_us"), int(f(qk_pref, "logical_bytes")),
         f(qk_pref, "flops") / (f(qk_pref, "t_us") * 1e-6) / 1e12))
qd = qk(R["16K"], prefill=False)
print("| qk_decode(1 query) | - | %.0f | %d | - | - | %.0f%% |"
      % (f(qd, "t_us"), int(f(qd, "logical_bytes")), 100.0 * f(qd, "t_us") / f(qk_pref, "t_us")))
print()

print("## 5. 规模缩放（B=64，t_eff，µs）\n")
print("| 代理 | 16K | 32K | 64K | 64K/32K | 说明 |")
print("|---|---|---|---|---|---|")
for v, name in (("minmax", "minmax"), ("amax_only", "amax"), ("meanpool", "meanpool"),
                ("qk_exact", "qk_decode")):
    if v == "qk_exact":
        a, b, c = (qk(R["16K"], False), qk(R["32K"], False), qk(R["64K"], False))
    else:
        a, b, c = row(R["16K"], v, 64), row(R["32K"], v, 64), row(R["64K"], v, 64)
    if a and b and c:
        note = "16K/32K 均触发射地板，比值无意义" if v == "qk_exact" else "64K/32K≈2，线性"
        print("| %s | %.1f | %.1f | %.1f | %.2f | %s |"
              % (name, eff(a), eff(b), eff(c), eff(c) / max(eff(b), 0.001), note))
print()

print("## 6. 打分成本相对 attention 的占比（16K，按 64K 稳态带宽外推）\n")
a64 = row(R["64K"], "amax_only", 64)
steady_bw = f(a64, "logical_bytes") / (eff(a64) * 1e-6) / 1e9
null_v = null_of(R["64K"])
kbytes_16k = 16384 * 512 * 2
t_score = kbytes_16k / (steady_bw * 1e9) * 1e6 + null_v
print("| 项 | 数值 | 说明 |")
print("|---|---|---|")
print("| 稳态读带宽 | %.0f GB/s | 64K amax 单趟 |" % steady_bw)
print("| 单层打分(16K) | %.0f µs | 16 MB / 带宽 + %.0f µs 发射 |" % (t_score, null_v))
print("| 单层全量 QK(16K) | %.0f µs | 实测物化矩阵，%.2f TFLOPS |"
      % (f(qk_pref, "t_us"), f(qk_pref, "flops") / (f(qk_pref, "t_us") * 1e-6) / 1e12))
print("| 打分/全量QK | %.1f%% | 单层单 head |" % (100.0 * t_score / f(qk_pref, "t_us")))
print("| 32 层外推打分 | %.1f ms | 单层 %.0f µs × 32 |" % (t_score * 32 / 1000.0, t_score))
print("| 占 16K prefill 二次项 | %.2f%% | 二次项合计 %.2f s |"
      % (100.0 * t_score * 32 / 1e6 / P0_QUAD_16K_S, P0_QUAD_16K_S))
print()
print("> 单层打分 ~%.0f µs，32 层合计 ~%.1f ms，仅占 16K prefill 二次项(%.2f s)的 %.2f%%。"
      % (t_score, t_score * 32 / 1000.0, P0_QUAD_16K_S,
         100.0 * t_score * 32 / 1e6 / P0_QUAD_16K_S))
