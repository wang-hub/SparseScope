"""P1.3 复核：topk(sorted=False) 异常慢是稳态还是冷启动/编译假象。

检查项：
  1. sorted=True / False 返回的索引集合是否一致、数值是否正确；
  2. 首次调用（冷）与预热后（热）的耗时差；
  3. 加大 warmup 后两者是否仍差一个数量级；
  4. 对照：torch.sort 全排序、nonzero、compare+sum 的成本。
"""
import statistics
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

torch.npu.set_device(0)
M, N, K = 512, 1024, 32

# 数据必须在 CPU 生成：NPU 上的 randn/quantile 走 AICPU，会与常驻 MindIE 冲突（507018）
x_cpu = np.random.default_rng(0).standard_normal((M, N)).astype(np.float32)


def timeit(fn, warmup=20, iters=50, rounds=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    per = []
    for _ in range(rounds):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.npu.synchronize()
        per.append(s.elapsed_time(e) * 1000.0 / iters)
    per.sort()
    return statistics.median(per)


x = torch.from_numpy(x_cpu).npu()
tau = torch.from_numpy(np.quantile(x_cpu, 0.75, axis=1, keepdims=True).astype(np.float32)).npu()

# 冷启动：每个变体的第一次调用单独计时
for name, fn in (("topk_sorted_cold", lambda: torch.topk(x, K, dim=1, sorted=True)),
                 ("topk_unsorted_cold", lambda: torch.topk(x, K, dim=1, sorted=False))):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.npu.synchronize()
    print("%-24s %.1f us" % (name, (time.perf_counter() - t0) * 1e6))

vs, is_ = torch.topk(x, K, dim=1, sorted=True)
vu, iu = torch.topk(x, K, dim=1, sorted=False)
ref = torch.sort(x, dim=1, descending=True).values[:, :K]
set_eq = all(set(is_[i].cpu().tolist()) == set(iu[i].cpu().tolist()) for i in range(M))
print("index_set_equal          %s" % set_eq)
print("sorted_values_match      %s" % torch.allclose(vs, ref, atol=1e-5))
print("unsorted_values_match    %s"
      % torch.allclose(torch.sort(vu, dim=1, descending=True).values, ref, atol=1e-5))
print("sorted_values_sorted     %s" % bool((vs[:, 1:] <= vs[:, :-1]).all().item()))

print("--- warm timing (M=%d N=%d K=%d) ---" % (M, N, K))
for name, fn in (("null", lambda: x[:1, :8] + 1),
                 ("topk_sorted", lambda: torch.topk(x, K, dim=1, sorted=True)),
                 ("topk_unsorted", lambda: torch.topk(x, K, dim=1, sorted=False)),
                 ("sort_full", lambda: torch.sort(x, dim=1, descending=True)),
                 ("nonzero", lambda: torch.nonzero(x > tau)),
                 ("cmp_sum", lambda: (x > tau).sum(dim=1))):
    print("%-24s %.1f us" % (name, timeit(fn)))

xh = x.half()
print("%-24s %.1f us" % ("topk_sorted_fp16", timeit(lambda: torch.topk(xh, K, dim=1, sorted=True))))
