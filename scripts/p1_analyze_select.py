"""P1.3 选择 bench 分析：CPU vs NPU、top-k vs 阈值、逐次 vs 批量。

用法: python p1_analyze_select.py select_cpu_<ts>.csv select_npu_<ts>.csv

口径（metrics_schema v1.2）：
  - host 侧空载基线 = 一次 tiny 张量 roundtrip（含同步），~225-240 µs；
  - npu 侧空载基线 = 一个 tiny elementwise kernel，~84 µs；
  - t_eff = t - t_null；t_eff <= 0.5·t_null 记为 launch_bound，成本不可分辨；
  - ns/call = t_eff / M（每次选择 = 一个 (1, n_blk) 分数向量）；
  - ns/blk = ns/call / n_blk。
"""
import csv
import sys

PC, PN = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3:
    sys.stdout = open(sys.argv[3], "w", encoding="utf-8")


def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


CPU, NPU = load(PC), load(PN)


def rows(rs, variant, n_blk=None, M=None, k=None):
    out = []
    for r in rs:
        if r["variant"] != variant:
            continue
        if n_blk and int(r["n_blocks"]) != n_blk:
            continue
        if M and int(r["batch"]) != M:
            continue
        if k and int(r["k"]) != k:
            continue
        out.append(r)
    return out


def one(rs, variant, n_blk=None, M=None, k=None):
    r = rows(rs, variant, n_blk, M, k)
    return r[0] if r else None


def f(r, k):
    return float(r[k])


def eff(r):
    return f(r, "t_us") - f(r, "t_null_us")


def launch_bound(r):
    return eff(r) <= 0.5 * f(r, "t_null_us")


def ns_call(r):
    M = int(r["batch"])
    return eff(r) * 1000.0 / M if eff(r) > 0 else -1


def ns_blk(r):
    n = int(r["n_blocks"])
    x = ns_call(r)
    return x / n if x > 0 else -1


def fmt(x, nd=2):
    return "-" if x is None or x < 0 else ("%.*f" % (nd, x))


def dump_variant_table(rs, title, specs):
    print("### %s\n" % title)
    print("| 变体 | n_blk | M | t (µs) | t_eff (µs) | ns/call | ns/blk | 判定 |")
    print("|---|---|---|---|---|---|---|---|")
    for v, name in specs:
        for n_blk in (256, 512, 1024):
            for M in (1, 128, 512):
                r = one(rs, v, n_blk, M)
                if not r:
                    continue
                if launch_bound(r):
                    judge = "launch_bound"
                elif M == 1:
                    judge = "发射主导"
                else:
                    judge = "批量可测"
                print("| %s | %d | %d | %.1f | %s | %s | %s | %s |"
                      % (name, n_blk, M, f(r, "t_us"), fmt(eff(r), 1),
                         fmt(ns_call(r), 0), fmt(ns_blk(r), 2), judge))
    print()


null_c = one(CPU, "null_host")
null_n = one(NPU, "null_npu")
print("## 0. 空载基线\n")
print("| 侧 | 基线 | 含义 |")
print("|---|---|---|")
print("| CPU(host) | %.1f µs | 一次 tiny roundtrip（含同步） |" % f(null_c, "t_us"))
print("| NPU | %.1f µs | 一个 tiny elementwise kernel |" % f(null_n, "t_us"))
print()

print("## 1. 统一对照表（M=512 批量，可测区）\n")
print("| 路径 | 变体 | n_blk | t (µs) | t_eff (µs) | ns/call | ns/blk |")
print("|---|---|---|---|---|---|---|")
for rs, side, specs in (
    (CPU, "CPU", [("cpu_topk", "topk(argpartition)"), ("cpu_thresh_eq", "阈值(同密度)")]),
    (NPU, "NPU", [("npu_topk_sorted", "topk(sorted=True)"), ("npu_thresh_cnt", "阈值计数"),
                  ("npu_thresh_mask_eq", "阈值掩码")]),
):
    for v, name in specs:
        for n_blk in (256, 512, 1024):
            r = one(rs, v, n_blk, 512)
            if not r:
                continue
            print("| %s | %s | %d | %.1f | %s | %s | %s |"
                  % (side, name, n_blk, f(r, "t_us"), fmt(eff(r), 1),
                     fmt(ns_call(r), 0), fmt(ns_blk(r), 2)))
print()

print("## 2. 逐次 vs 批量（top-k，n_blk=512）\n")
print("| 侧 | 变体 | M | t (µs) | t_eff (µs) | ns/call | ns/blk | 倍数(vs M=512) |")
print("|---|---|---|---|---|---|---|---|")
for rs, side, v, name in ((CPU, "CPU", "cpu_topk", "topk"),
                          (NPU, "NPU", "npu_topk_sorted", "topk")):
    base = ns_call(one(rs, v, 512, 512))
    for M in (1, 128, 512):
        r = one(rs, v, 512, M)
        if not r:
            continue
        x = ns_call(r)
        ratio = x / base if (base > 0 and x > 0) else -1
        print("| %s | %s | %d | %.1f | %s | %s | %s | %s |"
              % (side, name, M, f(r, "t_us"), fmt(eff(r), 1), fmt(x, 0),
                 fmt(ns_blk(r), 2), ("%.1fx" % ratio) if ratio > 0 else "-"))
print()

print("## 3. CPU 路径的 D2H 代价（top-k，n_blk=512）\n")
print("| M | 含D2H t (µs) | 仅H2D t (µs) | 差 = D2H (µs) |")
print("|---|---|---|---|")
for M in (128, 512):
    a = one(CPU, "cpu_topk", 512, M)
    b = one(CPU, "cpu_topk_nod2h", 512, M)
    if a and b:
        print("| %d | %.1f | %.1f | %.1f |" % (M, f(a, "t_us"), f(b, "t_us"),
                                              f(a, "t_us") - f(b, "t_us")))
print()

print("## 4. k 扫描（n_blk=512）\n")
print("| 侧 | k | M=1 t_eff | M=128 ns/call |")
print("|---|---|---|---|")
for rs, side in ((CPU, "CPU"), (NPU, "NPU")):
    for k in (8, 16, 32):
        a = one(rs, "cpu_topk" if side == "CPU" else "npu_topk_sorted", 512, 1, k)
        b = one(rs, "cpu_topk" if side == "CPU" else "npu_topk_sorted", 512, 128, k)
        ta = fmt(eff(a), 1) if a else "-"
        tb = fmt(ns_call(b), 0) if b else "-"
        print("| %s | %d | %s | %s |" % (side, k, ta, tb))
print()

print("## 5. top-k sorted vs unsorted（NPU，n_blk=1024）\n")
print("| M | sorted t (µs) | unsorted t (µs) | 倍数 |")
print("|---|---|---|---|")
for M in (1, 128, 512):
    a = one(NPU, "npu_topk_sorted", 1024, M)
    b = one(NPU, "npu_topk_unsorted", 1024, M)
    if a and b:
        print("| %d | %.1f | %.1f | %.1fx |"
              % (M, f(a, "t_us"), f(b, "t_us"), f(b, "t_us") / f(a, "t_us")))
print()

print("## 6. 相对 dense prefill 二次项（16K=5.44 s，28 层）的占比\n")
print("| 路径 | 上下文 | 每层选择 | 28 层合计 | 占单层 dense | 占二次项 |")
print("|---|---|---|---|---|---|")
# 每层分数向量数 = n_qblk × H = n_blk × 4（Bq=B=64, H=4）；
# 用 M=512 实测的 per-row 成本外推到每层行数。阈值掩码是单次发射，成本与 M 无关。
for side, variant, name, flat in (
    ("NPU", "npu_topk_sorted", "NPU topk(sorted)", False),
    ("CPU", "cpu_topk", "CPU topk", False),
    ("NPU", "npu_thresh_mask_eq", "NPU 阈值掩码", True),
):
    rs = NPU if side == "NPU" else CPU
    for L in (16384, 32768):
        n_blk = L // 64
        r = one(rs, variant, n_blk, 512)
        if not r:
            continue
        # 用原始 t（含一次批量发射），不外推发射地板
        per_call = f(r, "t_us")
        per_layer = per_call / 1000.0 if flat else per_call * (n_blk * 4) / 512 / 1000.0
        total = per_layer * 28
        dense_layer = 5440.0 / 28 * (L / 16384.0) ** 2
        print("| %s | %dK | %.2f ms | %.1f ms | %.2f%% | %.2f%% |"
              % (name, L // 1024, per_layer, total,
                 100.0 * per_layer / dense_layer, 100.0 * total / (5440.0 * (L / 16384.0) ** 2)))
print()
print("> 每层行数按 n_blk×4（4 个 KV head，查询块与 KV 块同粒度 B=64）估算；"
      "dense 单层耗时 = 5.44 s / 28 层，随 L 平方缩放。\n")
