"""P1.3 选择 bench：top-k vs 阈值，NPU 侧 vs CPU 侧。

口径：scripts/metrics_schema.md v1.2。

测量对象：给定 M 个块分数向量（每个 n_blk 个块），选出 k 个块（或按阈值过滤）。
关键问题不是算法复杂度，而是 310P 的固定开销：
  - 单次选择只有 n_blk×4 字节输入，远小于 ~76 µs 发射地板；
  - CPU 路径还要多一次 D2H/H2D 往返与同步。
因此同时测 M=1（逐次调用）与 M=512（整层批量），用两者之差说明"必须批量"。

AICPU 风险：310P 的 topk/nonzero 可能走 AICPU，与 MindIE 常驻进程冲突（507018）。
因此分 MODE=cpu / MODE=npu 两次独立进程运行；CPU 先跑，NPU 失败不污染 CPU 数据。
另：分数必须在 CPU 用 numpy 生成后 H2D——NPU 上的 randn/quantile 会走 AICPU 并触发 507018。
"""
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

MODE = os.environ.get("MODE", "cpu")            # cpu / npu
NBLK = [int(x) for x in os.environ.get("NBLK", "256,512,1024").split(",")]
MS = [int(x) for x in os.environ.get("MS", "1,128,512").split(",")]
K = int(os.environ.get("K", "32"))
KSWEEP = [int(x) for x in os.environ.get("KSWEEP", "8,16,32").split(",")]
TAU_Q = float(os.environ.get("TAU_Q", "0.75"))
ITERS = int(os.environ.get("ITERS", "20"))
ROUNDS = int(os.environ.get("ROUNDS", "5"))
WARMUP = int(os.environ.get("WARMUP", "5"))
OUT_CSV = os.environ.get("OUT_CSV", "")
fout = open(OUT_CSV, "w") if OUT_CSV else sys.stdout

torch.npu.set_device(0)

COLS = ["schema_version", "exp_id", "component", "variant", "device", "dtype", "repeat",
        "t_us", "t_p90_us", "t_null_us", "logical_bytes", "physical_bytes", "flops",
        "bw_eff_gbps", "amp_vs_contig", "unit", "sync",
        "L", "batch", "n_heads", "head_dim", "block_size", "n_blocks", "k", "density",
        "align_bytes", "gather_pattern", "n_sel_tokens", "note"]

NULL = {"npu": 0.0, "host": 0.0}


def emit(**kw):
    row = {c: -1 for c in COLS}
    row.update({"schema_version": "p1.2", "exp_id": "EXP-20261109-06",
                "component": "select", "device": "Ascend310P1", "dtype": "fp32",
                "physical_bytes": -1, "flops": 0, "bw_eff_gbps": -1, "amp_vs_contig": -1,
                "L": -1, "batch": 1, "n_heads": -1, "head_dim": -1, "block_size": -1,
                "density": -1, "align_bytes": -1, "gather_pattern": "none",
                "n_sel_tokens": -1, "note": ""})
    row.update(kw)
    print(",".join(str(row[c]) for c in COLS), file=fout, flush=True)


def timeit_npu(fn):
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


def timeit_host(fn):
    """CPU 路径每次都要同步，只能逐次计时；空载基线同样含一次同步。"""
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    per = []
    for _ in range(ITERS * ROUNDS):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        per.append((time.perf_counter() - t0) * 1e6)
    per.sort()
    return statistics.median(per), per[int(len(per) * 0.9) - 1]


def run(case, fn, variant, unit, n_blk, M, k, sync, logical_bytes, **kw):
    note = kw.pop("note", "")
    try:
        if unit == "host":
            t_med, t_p90 = timeit_host(fn)
        else:
            t_med, t_p90 = timeit_npu(fn)
    except Exception as exc:
        emit(variant=variant, repeat=0, t_us=-1, t_p90_us=-1, t_null_us=round(NULL[unit], 3),
             logical_bytes=logical_bytes, unit=unit, sync=sync, n_blocks=n_blk, k=k,
             note="FAILED:%s" % type(exc).__name__, **kw)
        print("  FAIL %-34s %r" % (case, exc), file=sys.stderr, flush=True)
        return None
    launch_bound = t_med <= 1.5 * NULL[unit]
    t_eff = max(t_med - NULL[unit], 0.001)
    ns_call = t_eff * 1000.0 / M
    ns_blk = ns_call / n_blk
    if launch_bound:
        note = (note + ";launch_bound").lstrip(";")
    emit(variant=variant, repeat=ITERS * ROUNDS, t_us=round(t_med, 3),
         t_p90_us=round(t_p90, 3), t_null_us=round(NULL[unit], 3),
         logical_bytes=logical_bytes, unit=unit, sync=sync, n_blocks=n_blk, k=k,
         batch=M, note=note, **kw)
    print("  %-34s t=%9.2fus eff=%8.2fus ns/call=%9.1f ns/blk=%7.2f%s"
          % (case, t_med, t_eff, ns_call, ns_blk, "  [launch_bound]" if launch_bound else ""),
          file=sys.stderr, flush=True)
    return t_med


def make_scores(M, n_blk):
    """CPU 生成：高斯底 + 少量高分块，模拟注意力分数集中。"""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((M, n_blk)).astype(np.float32)
    n_hot = max(1, n_blk // 16)
    for m in range(M):
        hot = rng.choice(n_blk, n_hot, replace=False)
        x[m, hot] += 2.5
    return x


CACHE = {}


def get_scores(M, n_blk):
    key = (M, n_blk)
    if key not in CACHE:
        x = make_scores(M, n_blk)
        tau = np.quantile(x, TAU_Q, axis=1, keepdims=True).astype(np.float32)
        # 与 top-k 同密度：选中比例 = K/n_blk
        tau_eq = np.quantile(x, 1.0 - K / float(n_blk), axis=1, keepdims=True).astype(np.float32)
        CACHE[key] = {
            "npu": torch.from_numpy(x).npu(),
            "tau_npu": torch.from_numpy(tau).npu(),
            "tau_eq_npu": torch.from_numpy(tau_eq).npu(),
            "cpu": x,
            "tau_cpu": tau,
            "tau_eq_cpu": tau_eq,
        }
    return CACHE[key]


print("MODE=%s NBLK=%s MS=%s K=%d KSWEEP=%s TAU_Q=%.2f iters=%d rounds=%d"
      % (MODE, NBLK, MS, K, KSWEEP, TAU_Q, ITERS, ROUNDS), file=sys.stderr)
print(",".join(COLS), file=fout, flush=True)

tiny = torch.zeros(1, 8, dtype=torch.float32).npu()
NULL["npu"] = timeit_npu(lambda: tiny + 1)[0]
NULL["host"] = timeit_host(lambda: tiny.cpu().npu())[0]
print("  null: npu=%.2fus host_roundtrip=%.2fus" % (NULL["npu"], NULL["host"]),
      file=sys.stderr, flush=True)
emit(variant="null_npu", repeat=ITERS * ROUNDS, t_us=round(NULL["npu"], 3),
     t_p90_us=round(NULL["npu"], 3), t_null_us=round(NULL["npu"], 3),
     logical_bytes=8 * 4, unit="npu", sync=0, n_blocks=1, k=-1, note="overhead_baseline")
emit(variant="null_host", repeat=ITERS * ROUNDS, t_us=round(NULL["host"], 3),
     t_p90_us=round(NULL["host"], 3), t_null_us=round(NULL["host"], 3),
     logical_bytes=8 * 4, unit="host", sync=1, n_blocks=1, k=-1, note="roundtrip_baseline")

for n_blk in NBLK:
    for M in MS:
        sc = get_scores(M, n_blk)
        tag = "n=%d M=%d" % (n_blk, M)
        kbytes = M * n_blk * 4

        if MODE == "cpu":
            idx_bytes = M * K * 8

            def cpu_topk(sc=sc, k=K):
                # 真实路径：分数在 NPU 上，CPU 选择必须先 D2H，再把索引 H2D 回去
                a = sc["npu"].cpu().numpy()
                idx = np.argpartition(a, -k, axis=1)[:, -k:]
                return torch.from_numpy(np.ascontiguousarray(idx)).npu()

            def cpu_topk_nod2h(sc=sc, k=K):
                # 对照：假设分数已在 host，仅测 CPU 计算 + H2D，两者之差即 D2H 成本
                a = sc["cpu"]
                idx = np.argpartition(a, -k, axis=1)[:, -k:]
                return torch.from_numpy(np.ascontiguousarray(idx)).npu()

            def cpu_thresh(sc=sc):
                a = sc["npu"].cpu().numpy()
                m = a > sc["tau_cpu"]
                return torch.from_numpy(np.stack(np.nonzero(m), axis=1)).npu()

            def cpu_thresh_eq(sc=sc):
                a = sc["npu"].cpu().numpy()
                m = a > sc["tau_eq_cpu"]
                return torch.from_numpy(np.stack(np.nonzero(m), axis=1)).npu()

            run("cpu_topk %s k=%d" % (tag, K), cpu_topk, "cpu_topk", "host", n_blk, M, K, 1,
                kbytes + idx_bytes, note="argpartition;includes_D2H_H2D")
            run("cpu_topk_nod2h %s k=%d" % (tag, K), cpu_topk_nod2h, "cpu_topk_nod2h", "host",
                n_blk, M, K, 1, kbytes + idx_bytes, note="control;H2D_only")
            run("cpu_thresh %s" % tag, cpu_thresh, "cpu_thresh", "host", n_blk, M, -1, 1,
                kbytes + M * (n_blk // 4) * 8, note="tau_q=%.2f;includes_D2H_H2D" % TAU_Q)
            run("cpu_thresh_eq %s" % tag, cpu_thresh_eq, "cpu_thresh_eq", "host", n_blk, M, K, 1,
                kbytes + idx_bytes, note="same_density_as_topk;includes_D2H_H2D")
        else:
            def npu_thresh_cnt(sc=sc):
                return (sc["npu"] > sc["tau_npu"]).sum(dim=1)

            def npu_thresh_idx(sc=sc):
                return torch.nonzero(sc["npu"] > sc["tau_npu"])

            def npu_thresh_mask(sc=sc):
                return sc["npu"] > sc["tau_npu"]

            def npu_thresh_mask_eq(sc=sc):
                return sc["npu"] > sc["tau_eq_npu"]

            def npu_topk_unsorted(sc=sc, k=K):
                return torch.topk(sc["npu"], k, dim=1, sorted=False)

            def npu_topk_sorted(sc=sc, k=K):
                return torch.topk(sc["npu"], k, dim=1, sorted=True)

            run("npu_thresh_cnt %s" % tag, npu_thresh_cnt, "npu_thresh_cnt", "npu", n_blk, M, -1, 0,
                kbytes, note="compare+sum_only")
            run("npu_thresh_idx %s" % tag, npu_thresh_idx, "npu_thresh_idx", "npu", n_blk, M, -1, 0,
                kbytes + M * (n_blk // 4) * 8, note="nonzero_suspected_aicpu")
            run("npu_thresh_mask %s" % tag, npu_thresh_mask, "npu_thresh_mask", "npu", n_blk, M, -1, 0,
                kbytes + M * n_blk, note="bool_mask_out;tau_q=%.2f" % TAU_Q)
            run("npu_thresh_mask_eq %s" % tag, npu_thresh_mask_eq, "npu_thresh_mask_eq", "npu",
                n_blk, M, K, 0, kbytes + M * n_blk, note="same_density_as_topk")
            run("npu_topk_unsorted %s k=%d" % (tag, K), npu_topk_unsorted, "npu_topk_unsorted",
                "npu", n_blk, M, K, 0, kbytes + M * K * 8, note="sorted=False;slow_path")
            run("npu_topk_sorted %s k=%d" % (tag, K), npu_topk_sorted, "npu_topk_sorted",
                "npu", n_blk, M, K, 0, kbytes + M * K * 8, note="sorted=True;fast_path")

# k 扫描：固定 n_blk=512，M ∈ {1,128}
if 512 in NBLK:
    for M in [m for m in (1, 128) if m in MS]:
        sc = get_scores(M, 512)
        for k in KSWEEP:
            if MODE == "cpu":
                def cpu_topk_k(sc=sc, k=k):
                    idx = np.argpartition(sc["npu"].cpu().numpy(), -k, axis=1)[:, -k:]
                    return torch.from_numpy(np.ascontiguousarray(idx)).npu()
                run("cpu_topk n=512 M=%d k=%d" % (M, k), cpu_topk_k, "cpu_topk", "host",
                    512, M, k, 1, M * 512 * 4 + M * k * 8, note="k_sweep;includes_D2H_H2D")
            else:
                def npu_topk_k(sc=sc, k=k):
                    return torch.topk(sc["npu"], k, dim=1, sorted=True)
                run("npu_topk n=512 M=%d k=%d" % (M, k), npu_topk_k, "npu_topk_sorted",
                    "npu", 512, M, k, 0, M * 512 * 4 + M * k * 8, note="k_sweep;fast_path")

print("DONE", file=sys.stderr, flush=True)
