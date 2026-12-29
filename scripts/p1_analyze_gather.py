"""P1.4 搬运 bench 分析：拟合固定开销与有效带宽，输出汇总表。

用法: python p1_analyze_gather.py results/gather_YYYYMMDD_HHMMSS.csv
口径见 scripts/metrics_schema.md v1.1。只使用 >=16 MB 的点做拟合：
8 MB 点的耗时与空载基线同量级，被主机发射速率限制，不参与带宽拟合。
"""
import csv
import sys

PATH = sys.argv[1]
ROWS = list(csv.DictReader(open(PATH, encoding="utf-8-sig")))
MB = 2 ** 20


def pick(variant, nbytes, pattern=None):
    for r in ROWS:
        if (r["variant"] == variant and int(r["logical_bytes"]) == nbytes
                and (pattern is None or r["gather_pattern"] == pattern)):
            return float(r["t_us"])
    return None


def fit(points):
    """最小二乘 t = c + S/BW，返回 (c_us, bw_gbps)。"""
    n = len(points)
    sx = sum(s for s, _ in points)
    sy = sum(t for _, t in points)
    sxx = sum(s * s for s, _ in points)
    sxy = sum(s * t for s, t in points)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    intercept = (sy - slope * sx) / n
    return intercept, 1e-9 * 1e6 / slope  # slope: us/byte -> GB/s


def amp(t_case, t_ref):
    return round(t_case / t_ref, 3) if t_case and t_ref else -1


sizes = [16 * MB, 32 * MB]
copy_pts = [(s, pick("contig_dma", s)) for s in sizes]
contig_pts = [(s, pick("token_gather", s, "contig")) for s in sizes]

c_copy, bw_copy = fit(copy_pts)
c_contig, bw_contig = fit(contig_pts)

print("## 拟合（16/32 MB 两点）\n")
print("| 路径 | 固定开销 c (µs) | 有效带宽 (GB/s) |")
print("|---|---|---|")
print("| copy_ 连续拷贝 | %.1f | %.1f |" % (c_copy, bw_copy))
print("| index_select 连续 gather | %.1f | %.1f |" % (c_contig, bw_contig))
print()
print("## 放大率（相对同字节连续 gather）\n")
print("| 场景 | 16 MB t (µs) | amp | 32 MB t (µs) | amp |")
print("|---|---|---|---|---|")
cases = [
    ("token uniform_unsorted", "token_gather", "uniform_unsorted", None),
    ("token cluster16", "token_gather", "cluster16", None),
    ("block B=64 random", "block_gather", "random", 64),
    ("block B=128 random", "block_gather", "random", 128),
    ("block B=256 random", "block_gather", "random", 256),
]
for name, variant, pattern, blk in cases:
    t16 = t32 = None
    for r in ROWS:
        if r["variant"] != variant or r["gather_pattern"] != pattern:
            continue
        if blk and int(r["block_size"]) != blk:
            continue
        nb = int(r["logical_bytes"])
        if nb == 16 * MB:
            t16 = float(r["t_us"])
        elif nb == 32 * MB:
            t32 = float(r["t_us"])
    print("| %s | %.1f | %s | %.1f | %s |"
          % (name, t16 or -1, amp(t16, pick("token_gather", 16 * MB, "contig")),
             t32 or -1, amp(t32, pick("token_gather", 32 * MB, "contig"))))
print()
print("> 8 MB 点的 t 与空载基线（%.1f µs）同量级，被主机发射速率限制，不参与拟合。"
      % float(ROWS[0]["t_null_us"]))
