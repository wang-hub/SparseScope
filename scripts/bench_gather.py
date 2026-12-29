"""P1.4 搬运 bench v2：连续拷贝 vs token gather vs 块 gather。

关键修正（相对 v1）：
  1. 先测空载基线（1KB），所有带宽按 t_eff = t - t_null 计算，剥离 ~250us 的逐算子固定开销；
  2. 搬运量放大到 2/8/16 MB，使传输时间不被固定开销淹没；
  3. 连续拷贝与 gather 用同一 index_select 内核对照，另附 copy_ 变体，避免内核差异污染结论；
  4. CSV 直写容器内文件，由宿主脚本 docker cp 取出，避免 stdout 混入杂字符。

在 MindIE 容器内执行（torch_npu）。张量 ≤ 16 MB，不触发长序列复位问题。
logical_bytes 只计 K 单份；真实设计需再乘 2。
"""
import os
import statistics
import sys

import torch
import torch_npu  # noqa: F401

L = int(os.environ.get("L", "32768"))
H = int(os.environ.get("H", "4"))
D = int(os.environ.get("D", "128"))
DTYPE = torch.float16
ROW_BYTES = H * D * 2
ITERS = int(os.environ.get("ITERS", "100"))
ROUNDS = int(os.environ.get("ROUNDS", "7"))
WARMUP = int(os.environ.get("WARMUP", "20"))
OUT_CSV = os.environ.get("OUT_CSV", "")
fout = open(OUT_CSV, "w") if OUT_CSV else sys.stdout

torch.npu.set_device(0)
torch.manual_seed(0)

# 张量在 CPU 生成后一次性搬上 NPU：310P 的 randperm/sort 走 AICPU，与 MindIE 常驻进程冲突（507018）。
kv = torch.randn(L, H, D, dtype=DTYPE).npu()
flat = kv.view(-1)

COLS = ["schema_version", "exp_id", "component", "variant", "device", "dtype", "repeat",
        "t_us", "t_p90_us", "t_null_us", "logical_bytes", "physical_bytes", "flops",
        "bw_eff_gbps", "amp_vs_contig", "unit", "sync",
        "L", "batch", "n_heads", "head_dim", "block_size", "n_blocks", "k", "density",
        "align_bytes", "gather_pattern", "n_sel_tokens", "note"]

NULL_US = {"gather": 0.0, "copy": 0.0}
CONTIG_EFF = {}  # logical_bytes -> t_eff(us)，用于放大率


def idx_npu(t):
    """CPU 构造 int64 索引再搬到 NPU（AICPU 的 randperm/sort 与 MindIE 常驻进程冲突）。"""
    return t.to(torch.int64).npu()


def emit(**kw):
    row = {c: -1 for c in COLS}
    row.update({"schema_version": "p1.1", "exp_id": "EXP-20261108-04",
                "device": "Ascend310P1", "dtype": "fp16", "physical_bytes": -1,
                "flops": 0, "sync": 0, "L": L, "batch": 1, "n_heads": H,
                "head_dim": D, "density": -1, "align_bytes": -1,
                "gather_pattern": "none", "n_sel_tokens": -1,
                "block_size": -1, "n_blocks": -1, "k": -1, "note": ""})
    row.update(kw)
    print(",".join(str(row[c]) for c in COLS), file=fout, flush=True)


def timeit(fn):
    """批量发射 + 每轮一次同步，避免逐次 synchronize 的固定开销。"""
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    per_iter = []
    for _ in range(ROUNDS):
        s.record()
        for _ in range(ITERS):
            fn()
        e.record()
        torch.npu.synchronize()
        per_iter.append(s.elapsed_time(e) * 1000.0 / ITERS)  # ms -> us
    per_iter.sort()
    return statistics.median(per_iter), per_iter[int(len(per_iter) * 0.9) - 1]


def run(case, fn, logical_bytes, component, variant, unit="dma", null_kind="gather", **kw):
    try:
        t_med, t_p90 = timeit(fn)
    except Exception as exc:
        emit(component=component, variant=variant, repeat=0, t_us=-1, t_p90_us=-1,
             t_null_us=NULL_US[null_kind], logical_bytes=logical_bytes,
             note="FAILED:" + type(exc).__name__, **kw)
        print("  FAIL %s: %r" % (case, exc), file=sys.stderr)
        return None

    t_null = NULL_US[null_kind]
    t_eff = max(t_med - t_null, 0.001)
    gbps = logical_bytes / (t_eff * 1e-6) / 1e9
    amp = -1
    if logical_bytes in CONTIG_EFF and CONTIG_EFF[logical_bytes] > 0:
        amp = round(t_eff / CONTIG_EFF[logical_bytes], 3)
    if kw.get("variant") == "contig_dma" or kw.get("gather_pattern") == "contig":
        if logical_bytes not in CONTIG_EFF:
            CONTIG_EFF[logical_bytes] = t_eff

    emit(component=component, variant=variant, repeat=ITERS * ROUNDS,
         t_us=round(t_med, 3), t_p90_us=round(t_p90, 3), t_null_us=round(t_null, 3),
         logical_bytes=logical_bytes, bw_eff_gbps=round(gbps, 2), amp_vs_contig=amp,
         unit=unit, **kw)
    print("  %-38s t=%9.2fus eff=%8.2fus %7.1f GB/s amp=%s"
          % (case, t_med, t_eff, gbps, amp), file=sys.stderr)
    return t_med


print("kv=(%d,%d,%d) %.1f MB, iters=%d rounds=%d"
      % (L, H, D, L * ROW_BYTES / 2**20, ITERS, ROUNDS), file=sys.stderr)
print(",".join(COLS), file=fout, flush=True)

# ---------- 0. 空载基线 ----------
tiny_idx = idx_npu(torch.arange(1))
tiny_dst = torch.empty(512, dtype=DTYPE, device="npu")
NULL_US["gather"] = timeit(lambda: torch.index_select(kv, 0, tiny_idx))[0]
NULL_US["copy"] = timeit(lambda: tiny_dst.copy_(flat[:512]))[0]
print("  null: gather=%.2fus copy=%.2fus" % (NULL_US["gather"], NULL_US["copy"]),
      file=sys.stderr)
emit(component="gather", variant="null", repeat=ITERS * ROUNDS,
     t_us=round(NULL_US["gather"], 3), t_p90_us=round(NULL_US["gather"], 3),
     t_null_us=round(NULL_US["gather"], 3), logical_bytes=1 * ROW_BYTES,
     bw_eff_gbps=-1, n_sel_tokens=1, note="overhead_baseline_gather")

# ---------- A. 连续拷贝（copy_ 变体，测 DMA 上限） ----------
for n_tok in (8192, 16384, 32768):
    nbytes = n_tok * ROW_BYTES
    dst = torch.empty(n_tok * H * D, dtype=DTYPE, device="npu")
    run("copy_ %dMB" % (nbytes // 2**20), lambda d=dst, n=n_tok * H * D: d.copy_(flat[:n]),
        nbytes, component="gather", variant="contig_dma", null_kind="copy",
        align_bytes=2048, n_sel_tokens=n_tok, note="K_only;copy_")

# ---------- B. token gather ----------
def make_idx(n, pattern):
    if pattern == "contig":
        start = (L - n) // 2
        return idx_npu(torch.arange(start, start + n))
    if pattern == "uniform_sorted":
        return idx_npu(torch.sort(torch.randperm(L)[:n]).values)
    if pattern == "uniform_unsorted":
        return idx_npu(torch.randperm(L)[:n])
    if pattern.startswith("cluster"):
        run_len = int(pattern.replace("cluster", ""))
        n_runs = n // run_len
        starts = torch.randperm(L - run_len)[:n_runs]
        idx = (starts[:, None] + torch.arange(run_len)[None, :]).reshape(-1)
        return idx_npu(idx[:n])
    raise ValueError(pattern)


for n_tok in (8192, 16384, 32768):
    lb = n_tok * ROW_BYTES
    for pattern in ("contig", "uniform_unsorted", "cluster16"):
        idx = make_idx(n_tok, pattern)
        run("token_gather n=%d %s" % (n_tok, pattern),
            lambda i=idx: torch.index_select(kv, 0, i), lb,
            component="gather", variant="token_gather",
            gather_pattern=pattern, n_sel_tokens=n_tok, note="K_only")

# ---------- C. 块 gather（真实选块场景） ----------
for B in (64, 128, 256):
    n_blk = L // B
    view = kv[: n_blk * B].view(n_blk, B, H, D)
    for k in (8192 // B, 16384 // B, 32768 // B):
        if k > n_blk:
            continue
        for pattern in ("contig", "random"):
            if pattern == "contig":
                sel = idx_npu(torch.arange(k))
            else:
                sel = idx_npu(torch.sort(torch.randperm(n_blk)[:k]).values)
            lb = k * B * ROW_BYTES
            run("block_gather B=%d k=%d %s" % (B, k, pattern),
                lambda v=view, s=sel: torch.index_select(v, 0, s), lb,
                component="gather", variant="block_gather", gather_pattern=pattern,
                block_size=B, n_blocks=n_blk, k=k, n_sel_tokens=k * B, note="K_only")

print("DONE", file=sys.stderr)
