"""P1.2 打分代理 bench v2：min-max / 均值池化 / 反对角线 / 精确 QK。

口径：scripts/metrics_schema.md v1.1。CSV 直写容器内文件，由宿主脚本 docker cp 取出。

测量策略（沿用 P1.4 的教训）：
  - 单算子固定开销 ~100 µs，小算子测不出差异；因此内存受限的代理（minmax/meanpool/qk_decode）
    在 L=16384 与 L=32768 两个规模各测一次，离线用两点拟合剥离截距；
  - 耗时 <= 1.5×空载基线的行标记 launch_bound，bw_eff 填 -1，不参与带宽结论；
  - 反对角线与全量 QK 需要物化 L×L score 矩阵（16K → 512 MB），只在 L=16384 测，
    标注 isolated：真实融合 kernel 中 tile 在片上，数值会显著偏大。
"""
import os
import statistics
import sys

import torch
import torch_npu  # noqa: F401

L = int(os.environ.get("L", "16384"))
H = int(os.environ.get("H", "4"))
D = int(os.environ.get("D", "128"))
C = H * D
DTYPE = torch.float16
ITERS = int(os.environ.get("ITERS", "20"))
ROUNDS = int(os.environ.get("ROUNDS", "5"))
WARMUP = int(os.environ.get("WARMUP", "5"))
OUT_CSV = os.environ.get("OUT_CSV", "")
BLOCKS = tuple(int(x) for x in os.environ.get("BLOCKS", "64,128,256").split(","))
fout = open(OUT_CSV, "w") if OUT_CSV else sys.stdout

torch.npu.set_device(0)
torch.manual_seed(0)

COLS = ["schema_version", "exp_id", "component", "variant", "device", "dtype", "repeat",
        "t_us", "t_p90_us", "t_null_us", "logical_bytes", "physical_bytes", "flops",
        "bw_eff_gbps", "amp_vs_contig", "unit", "sync",
        "L", "batch", "n_heads", "head_dim", "block_size", "n_blocks", "k", "density",
        "align_bytes", "gather_pattern", "n_sel_tokens", "note"]

NULL = {"vector": 0.0, "cube": 0.0, "stride": 0.0}


def emit(**kw):
    row = {c: -1 for c in COLS}
    row.update({"schema_version": "p1.1", "exp_id": "EXP-20261108-05",
                "device": "Ascend310P1", "dtype": "fp16", "physical_bytes": -1,
                "flops": 0, "bw_eff_gbps": -1, "amp_vs_contig": -1,
                "sync": 0, "L": L, "batch": 1, "n_heads": H, "head_dim": D,
                "density": -1, "align_bytes": -1, "gather_pattern": "none",
                "n_sel_tokens": -1, "k": -1, "note": ""})
    row.update(kw)
    print(",".join(str(row[c]) for c in COLS), file=fout, flush=True)


def timeit(fn):
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    per = []
    for _ in range(ROUNDS):
        s.record()
        for _ in range(ITERS):
            fn()
        e.record()
        torch.npu.synchronize()
        per.append(s.elapsed_time(e) * 1000.0 / ITERS)
    per.sort()
    return statistics.median(per), per[int(len(per) * 0.9) - 1]


def run(case, fn, logical_bytes, component, variant, unit, n_blocks=-1,
        block_size=-1, flops=0, physical_bytes=-1, **kw):
    note = kw.pop("note", "")
    try:
        t_med, t_p90 = timeit(fn)
    except Exception as exc:
        emit(component=component, variant=variant, repeat=0, t_us=-1, t_p90_us=-1,
             t_null_us=NULL[unit], logical_bytes=logical_bytes, unit=unit,
             n_blocks=n_blocks, block_size=block_size,
             note="FAILED:%s" % type(exc).__name__, **kw)
        print("  FAIL %s: %r" % (case, exc), file=sys.stderr)
        return None
    launch_bound = t_med <= 1.5 * NULL[unit]
    t_eff = max(t_med - NULL[unit], 0.001)
    gbps = -1 if launch_bound else logical_bytes / (t_eff * 1e-6) / 1e9
    ns_blk = t_eff * 1000.0 / n_blocks if (n_blocks > 0 and not launch_bound) else -1
    if launch_bound:
        note = (note + ";launch_bound").lstrip(";")
    emit(component=component, variant=variant, repeat=ITERS * ROUNDS,
         t_us=round(t_med, 3), t_p90_us=round(t_p90, 3), t_null_us=round(NULL[unit], 3),
         logical_bytes=logical_bytes, physical_bytes=physical_bytes, flops=flops,
         bw_eff_gbps=round(gbps, 2) if gbps > 0 else -1, unit=unit,
         n_blocks=n_blocks, block_size=block_size, note=note)
    print("  %-40s t=%9.2fus eff=%8.2fus %8s GB/s ns/blk=%9s"
          % (case, t_med, t_eff, "%.1f" % gbps if gbps > 0 else "-",
             "%.1f" % ns_blk if ns_blk > 0 else "-"), file=sys.stderr)
    return t_med


print("L=%d H=%d D=%d C=%d, blocks=%s, iters=%d rounds=%d"
      % (L, H, D, C, BLOCKS, ITERS, ROUNDS), file=sys.stderr)
print(",".join(COLS), file=fout, flush=True)

kv = torch.randn(L, C, dtype=DTYPE).npu()          # K 单份，L×512 fp16
q = torch.randn(C, dtype=DTYPE).npu()
kbytes = L * C * 2

# ---------- 0. 空载基线 ----------
tiny = torch.randn(1, 8, C, dtype=DTYPE).npu()
NULL["vector"] = timeit(lambda: torch.aminmax(tiny, dim=1))[0]
qt = torch.randn(16, D, dtype=DTYPE).npu()
kt = torch.randn(16, D, dtype=DTYPE).npu()
NULL["cube"] = timeit(lambda: qt @ kt.t())[0]
s_tiny = torch.empty(64, 64, dtype=DTYPE, device="npu")
NULL["stride"] = timeit(lambda: s_tiny.as_strided((1, 64), (64, 1), 63).sum(-1))[0]
print("  null: vector=%.2fus cube=%.2fus stride=%.2fus"
      % (NULL["vector"], NULL["cube"], NULL["stride"]), file=sys.stderr)
emit(component="score", variant="null", repeat=ITERS * ROUNDS,
     t_us=round(NULL["vector"], 3), t_p90_us=round(NULL["vector"], 3),
     t_null_us=round(NULL["vector"], 3), logical_bytes=8 * C * 2, unit="vector",
     note="overhead_baseline")

# ---------- 1. min-max 上界（Quest / decode 元数据） ----------
for B in BLOCKS:
    n_blk = L // B
    x = kv[: n_blk * B].view(n_blk, B, C)
    try:
        torch.aminmax(x, dim=1)
        mm = lambda t=x: torch.aminmax(t, dim=1)
        note = "single_pass"
    except Exception:
        mm = lambda t=x: (t.amin(dim=1), t.amax(dim=1))
        note = "two_pass_fallback"
    run("minmax B=%d" % B, mm, kbytes, "score", "minmax", "vector",
        n_blocks=n_blk, block_size=B, note=note)

    # 单趟对照：确认 aminmax 是否在 310P 上退化为两趟归约
    run("amax_only B=%d" % B, lambda t=x: t.amax(dim=1), kbytes, "score",
        "amax_only", "vector", n_blocks=n_blk, block_size=B, note="single_pass")

    lo, hi = mm()
    run("minmax_apply B=%d" % B,
        lambda lo=lo, hi=hi: torch.maximum(q * lo, q * hi).sum(-1),
        n_blk * C * 2 * 2, "score", "minmax_apply", "vector",
        n_blocks=n_blk, block_size=B, note="metadata_read")

# ---------- 2. 均值池化（SnapKV 式） ----------
for B in BLOCKS:
    n_blk = L // B
    x = kv[: n_blk * B].view(n_blk, B, C)
    run("meanpool B=%d" % B, lambda t=x: t.mean(dim=1), kbytes, "score", "meanpool",
        "vector", n_blocks=n_blk, block_size=B)
    pooled = x.mean(dim=1)
    run("meanpool_apply B=%d" % B, lambda p=pooled: (p * q).sum(-1),
        n_blk * C * 2, "score", "meanpool_apply", "vector",
        n_blocks=n_blk, block_size=B, note="metadata_read")

# ---------- 3. 反对角线（XAttention 式，孤立上界；仅 16K） ----------
if L <= 16384:
    # score 矩阵常驻 HBM；反对角线相邻元素相距 L-1，几乎每个元素独占一条 128B cache line。
    try:
        S = torch.empty(L, L, dtype=DTYPE, device="npu")
        for B in BLOCKS:
            n_blk = L // B
            diag = S.as_strided((n_blk, n_blk, B), (B * L, B, L - 1), B - 1)
            logical = n_blk * n_blk * B * 2
            physical = n_blk * n_blk * B * 128
            run("diag B=%d" % B, lambda d=diag: d.sum(-1), logical, "score", "diag",
                "stride", n_blocks=n_blk, block_size=B, physical_bytes=physical,
                note="isolated_HBM_score_matrix")
        del S
        torch.npu.empty_cache()
    except Exception as exc:
        print("  SKIP diag: %r" % exc, file=sys.stderr)

# ---------- 4. 精确 QK ----------
# 预先转成 (D, L) 连续布局，避免 aclnnMatmul 走非连续 B 的慢路径。
k1t = kv.view(L, H, D)[:, 0, :].t().contiguous()
qd = torch.randn(1, D, dtype=DTYPE).npu()
run("qk_decode L=%d" % L, lambda: qd @ k1t, kbytes, "score", "qk_exact",
    "cube", note="single_query")

if L <= 16384:
    qk = torch.randn(L, D, dtype=DTYPE).npu()
    run("qk_prefill L=%d" % L, lambda: qk @ k1t, 2 * L * L * D,
        "score", "qk_exact", "cube", n_blocks=L // 64, block_size=64,
        flops=2 * L * L * D, note="full_score_matrix_isolated")

print("DONE", file=sys.stderr)
