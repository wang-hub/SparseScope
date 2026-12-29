#!/usr/bin/env python3
"""E1 结果分析：读 e1_results.csv，输出加速比 / 有效算力表（markdown）。

FLOPs 口径：块稀疏因果注意力，每个被保留的 128x128 块做两次 matmul
(QK^T: BLK*BLK*D, PV: BLK*D*BLK)，即 4*BLK^2*D flops/块。
  total_blocks_per_head = nblk*(nblk+1)/2
  nnz_per_head = dens_real * total_blocks_per_head
  FLOPs = Hq * nnz_per_head * 4 * BLK^2 * D
"""
import csv
import os
import sys

BLK, D = 128, 128
HERE = os.path.dirname(os.path.abspath(__file__))


def main(path):
    rows = list(csv.DictReader(open(path)))
    base = {}
    for r in rows:
        if int(r["cfg"]) == 1:
            base[(int(r["L"]), int(r["Hq"]), int(r["Hkv"]))] = float(r["avg_ms"])

    print("| L | Hq/Hkv | dens_real | ms | 加速比 | GFLOP | GFLOP/s | 理想加速比 | 稀疏效率 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L, Hq, Hkv = int(r["L"]), int(r["Hq"]), int(r["Hkv"])
        cfg, dens = int(r["cfg"]), float(r["dens_real"])
        ms = float(r["avg_ms"])
        nblk = L // BLK
        total = nblk * (nblk + 1) // 2
        nnz = dens * total
        gflop = Hq * nnz * 4 * BLK * BLK * D / 1e9
        gflops = gflop / (ms / 1e3)
        b = base[(L, Hq, Hkv)]
        spd = b / ms
        ideal = 1.0 / dens
        eff = spd / ideal
        tag = "dense(cfg=1)" if cfg == 1 else f"sparse(dens={r['dens_target']})"
        print(f"| {L} | {Hq}/{Hkv} | {dens:.3f} | {ms:.1f} | {spd:.2f}x | "
              f"{gflop:.1f} | {gflops:.0f} | {ideal:.2f}x | {eff*100:.0f}% | <!-- {tag} -->")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "e1_results.csv")
    main(p)
