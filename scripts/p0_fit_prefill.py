"""P0.3 后处理：用 TTFT(L) 拟合 prefill 双项模型 T = c + a*L + b*L^2，
二次项视为 attention 部分，估算 16K 时 attention 耗时占比（G0 判据 1）。"""
import csv
import os
import statistics
import numpy as np

PATH = os.environ.get("PREFILL_CSV", "results/baseline_20261108.csv")

rows = list(csv.DictReader(open(PATH, encoding="utf-8")))
by_len = {}
for r in rows:
    by_len.setdefault(int(r["L_actual"]), []).append(float(r["ttft_s"]))

L = np.array(sorted(by_len), dtype=float)
T = np.array([statistics.median(by_len[int(x)]) for x in L])

X = np.column_stack([np.ones_like(L), L, L ** 2])
coef, *_ = np.linalg.lstsq(X, T, rcond=None)
c, a, b = coef
pred = X @ coef
ss_res = np.sum((T - pred) ** 2)
ss_tot = np.sum((T - T.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

print("model: T(L) = %.6f + %.6e*L + %.6e*L^2" % (c, a, b))
print("R^2 = %.5f, max_abs_err = %.4fs" % (r2, np.max(np.abs(T - pred))))
print()
print("L_actual  ttft_obs  ttft_pred  attn_s  attn_share")
for x, t, p in zip(L, T, pred):
    attn = b * x * x
    print("%8.0f  %8.4f  %9.4f  %6.3f  %8.1f%%" % (x, t, p, attn, 100 * attn / p))

for target in (8032, 15491):
    p = c + a * target + b * target ** 2
    attn = b * target ** 2
    print("\n@L=%d: pred=%.3fs, attention=%.3fs, share=%.1f%%" % (target, p, attn, 100 * attn / p))
