#!/usr/bin/env python3
"""P5-A：PFA 公平对照 —— 四臂测量与加速比分解（板端容器内运行）

为什么需要这个脚本
    论文里的 2.54× 是「自研稀疏 kernel vs 厂商 PFA 稠密」。审稿人会问两个问题：
      Q1  厂商库如果也能吃稀疏，你的优势还剩多少？
      Q2  你的加速里，有多少来自算法稀疏，多少来自 kernel 工程差距？
    本脚本用同一份输入、同一套计时口径，测四个臂：

      A  pfa_dense     厂商 PFA，稠密因果（sparse_mode=1，[L,L] 因果掩码）
      B  pfa_block     厂商 PFA，喂入与自研 kernel 相同的块掩码
      C  ours_dense    自研 SparseFlashAttn，cfg=1（忽略 keep，稠密因果）
      D  ours_sparse   自研 SparseFlashAttn，cfg=0（按 keep 跳块）

    A/B 回答 Q1：PFA 的 atten_mask 只做屏蔽、不做跳块，B 的耗时不会低于 A。
    C/A 回答 Q2：这是 kernel 工程差距（稠密口径比）。
    C/D 回答 Q2：这是纯算法稀疏增益（以自研 kernel 自身稠密为基准）。

用法
    # 有模型 dump（推荐，掩码与论文完全一致）
    python3 p5_pfa_fair_compare.py \
        --work /root/p2_e2e/L16384 --layers 0,4,9,13,18,22,27 \
        --dens 010,020,030 --sfa-bin /root/p2_ascendc/sfa_test \
        --out /root/p5_pfa_fair.json

    # 没有 dump 时的纯计时模式（合成输入，固定密度）
    python3 p5_pfa_fair_compare.py --mode synth --length 16384 \
        --dens-tokens 0.10,0.20,0.30 --sfa-bin /root/p2_ascendc/sfa_test

前置
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export ASCEND_CUSTOM_OPP_PATH=/root/p2_ascendc/install/vendors/customize
    export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH
    跑之前先停 MindIE（16K 的 [L,L] 掩码要 ~270 MB，设备内存余量不足会 OOM）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

BLK = 128


# ---------------------------------------------------------------- 计时工具
def bench_torch(fn, warmup=3, iters=10):
    """返回 {mean, min, median, p90} ms。warmup 吸收首次 TBE 编译。"""
    for _ in range(warmup):
        fn()
    import torch
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {
        "mean_ms": round(sum(ts) / len(ts), 3),
        "min_ms": round(ts[0], 3),
        "median_ms": round(statistics.median(ts), 3),
        "p90_ms": round(ts[min(len(ts) - 1, int(0.9 * len(ts)))], 3),
        "n": len(ts),
    }


def bench_callable(fn, reps=3):
    """CPU 侧构图类开销（如掩码展开），NPU 同步后计时。"""
    import torch
    fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(min(ts), 3)


# ---------------------------------------------------------------- 数据
def load_bin(path, shape, dtype=np.float16):
    n = int(np.prod(shape))
    a = np.fromfile(path, dtype=dtype, count=n)
    if a.size != n:
        raise RuntimeError(f"{path}: got {a.size} want {n}")
    return a.reshape(shape)


def synth_inputs(L, Hq, Hkv, D, density, seed=0):
    """合成 q/k/v 与块表。计时与数据分布无关，这里只保证密度精确。"""
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(D)
    q = (rng.standard_normal((Hq, L, D)) * scale).astype(np.float16)
    k = (rng.standard_normal((Hkv, L, D)) * scale).astype(np.float16)
    v = rng.standard_normal((Hkv, L, D)).astype(np.float16)
    nb = L // BLK
    keep = np.zeros((Hq, nb, nb), np.float16)
    for h in range(Hq):
        for i in range(nb):
            cand = np.arange(i + 1)
            n_keep = max(2, int(round(density * cand.size)))
            # 恒保对角与 sink，其余按确定性伪随机填满到目标密度
            sel = set([i, 0])
            order = np.array([(h * 7 + i * 13 + j * 17) % 997 for j in cand])
            for j in cand[np.argsort(order)]:
                if len(sel) >= n_keep:
                    break
                sel.add(int(j))
            for j in sel:
                if j <= i:
                    keep[h, i, j] = 1.0
    return q, k, v, keep


# ---------------------------------------------------------------- 掩码
def keep_density(keep_h):
    """全局密度 = 选中块数 / 因果候选块数（跨 head 汇总，非行均值）。"""
    nb = keep_h.shape[-1]
    causal = np.tril(np.ones((nb, nb), dtype=bool))
    sel = (keep_h > 0.5) & causal[None, :, :]
    return round(float(sel.sum()) / float(causal.sum() * keep_h.shape[0]), 4)


def keep_to_token_mask(keep_h, L):
    """单头块表 -> [L,L] bool 的 token 级保留区（True=保留）。"""
    import torch
    nb = keep_h.shape[0]
    t = torch.from_numpy(keep_h.astype(bool))
    m = t[:, None, :, None].expand(nb, BLK, nb, BLK).reshape(L, L)
    # 块内仍需因果裁剪
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool))
    return m & causal


# ---------------------------------------------------------------- 自研 kernel
def run_sfa(sfa_bin, work, layer_dir, keep_name, cfg, Hq, Hkv, L, D, bench):
    """调 C++ 测试程序，返回 avg_ms。"""
    os.makedirs(work, exist_ok=True)
    out_bin = os.path.join(layer_dir, f"_p5_out_cfg{cfg}.bin")
    cfg_bin = os.path.join(work, f"_p5_cfg{cfg}.bin")
    np.array([cfg], np.int32).tofile(cfg_bin)
    mask_bin = os.path.join(work, "mask.bin")
    if not os.path.isfile(mask_bin):
        r = np.arange(BLK)
        np.where(r[:, None] >= r[None, :], 0.0, -3.0e38).astype(np.float32).tofile(mask_bin)

    cmd = [sfa_bin,
           os.path.join(layer_dir, "q.bin"), os.path.join(layer_dir, "k.bin"),
           os.path.join(layer_dir, "v.bin"), os.path.join(layer_dir, keep_name),
           mask_bin, cfg_bin, out_bin,
           str(Hq), str(Hkv), str(L), str(D)]
    env = dict(os.environ, BENCH=str(bench))
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=layer_dir)
    txt = p.stdout + p.stderr
    m = re.search(r"bench iters=\d+ total_ms=[\d.]+ avg_ms=([\d.]+)", txt)
    if p.returncode != 0 or not m:
        raise RuntimeError(f"sfa_test failed rc={p.returncode}: {txt[-400:]}")
    if os.path.isfile(out_bin):
        os.remove(out_bin)
    return float(m.group(1))


# ---------------------------------------------------------------- 单层测量
def measure_layer(args, L, Hq, Hkv, D, layer, dens_tags, layer_dir, keep_arrays):
    import torch

    dev = torch.device("npu:0")
    scale = D ** -0.5
    res = {"layer": layer, "arms": {}, "dens": {}}

    if args.mode == "dump":
        q = load_bin(os.path.join(layer_dir, "q.bin"), (Hq, L, D))
        k = load_bin(os.path.join(layer_dir, "k.bin"), (Hkv, L, D))
        v = load_bin(os.path.join(layer_dir, "v.bin"), (Hkv, L, D))
    else:
        # 合成模式：q/k/v 与逐密度 keep 落盘，让 C/D 臂也能走同一套 sfa_test 入口
        os.makedirs(layer_dir, exist_ok=True)
        q, k, v, _ = synth_inputs(L, Hq, Hkv, D, 0.0, seed=layer)
        keep_arrays = {}
        for idx, tag in enumerate(dens_tags):
            dt = args.dens_tokens[idx] if idx < len(args.dens_tokens) else args.dens_tokens[-1]
            keep_arrays[tag] = synth_inputs(L, Hq, Hkv, D, dt, seed=layer * 100 + idx)[3]
        for name, arr in (("q.bin", q), ("k.bin", k), ("v.bin", v)):
            arr.tofile(os.path.join(layer_dir, name))
        for tag, kh in keep_arrays.items():
            kh.tofile(os.path.join(layer_dir, f"keep_d{tag}.bin"))

    tq = torch.from_numpy(q).to(dev).unsqueeze(0).transpose(1, 2).contiguous()
    tk = torch.from_numpy(k).to(dev).unsqueeze(0).transpose(1, 2).contiguous()
    tv = torch.from_numpy(v).to(dev).unsqueeze(0).transpose(1, 2).contiguous()

    def pfa(mask):
        return torch_npu.npu_prompt_flash_attention(
            tq, tk, tv, atten_mask=mask, num_heads=Hq, num_key_value_heads=Hkv,
            input_layout="BSND", scale_value=scale, pre_tokens=L, sparse_mode=1)

    causal = torch.from_numpy(np.triu(np.ones((L, L), dtype=bool), 1)).to(dev)
    res["arms"]["A_pfa_dense"] = bench_torch(lambda: pfa(causal), iters=args.iters)

    # ---- B: 同一 keep 展开成 token 掩码。union 口径对厂商最有利（保留块更多）
    nb = L // BLK
    keep_h = keep_arrays[dens_tags[0]]               # [Hq,nb,nb]
    keep_u = (keep_h > 0.5).any(0)                   # 跨 head 取并集
    kt = torch.from_numpy(keep_u)
    res["mask_build_ms"] = bench_callable(
        lambda: kt[:, None, :, None].expand(nb, BLK, nb, BLK).reshape(L, L).clone(), reps=3)
    tok_keep = keep_to_token_mask(keep_u.astype(np.float16), L).to(dev)
    blk_mask = ~tok_keep
    res["arms"]["B_pfa_block"] = bench_torch(lambda: pfa(blk_mask), iters=args.iters)
    res["b_union_density"] = round(float(tok_keep.sum().item()) /
                                   float(torch.tril(torch.ones((L, L), dtype=torch.bool,
                                                               device=dev)).sum().item()), 4)
    del tok_keep, blk_mask
    torch.npu.empty_cache()

    # ---- C/D: 自研 kernel
    if args.sfa_bin and os.path.isfile(args.sfa_bin):
        cfg1_keep = f"keep_d{dens_tags[0]}.bin"
        try:
            res["arms"]["C_ours_dense"] = run_sfa(
                args.sfa_bin, args.work, layer_dir, cfg1_keep, 1, Hq, Hkv, L, D, args.iters)
        except Exception as e:                                    # noqa: BLE001
            res["arms"]["C_ours_dense"] = {"error": str(e)[:200]}
        for tag in dens_tags:
            kk = keep_arrays.get(tag)
            den = keep_density(kk) if kk is not None else None
            try:
                ms = run_sfa(args.sfa_bin, args.work, layer_dir, f"keep_d{tag}.bin",
                             0, Hq, Hkv, L, D, args.iters)
                res["dens"][tag] = {"ours_sparse_ms": ms, "density": den}
            except Exception as e:                                # noqa: BLE001
                res["dens"][tag] = {"error": str(e)[:200], "density": den}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dump", "synth"], default="dump")
    ap.add_argument("--work", default="")
    ap.add_argument("--layers", default="0,4,9,13,18,22,27")
    ap.add_argument("--dens", default="010,020,030")
    ap.add_argument("--dens-tokens", type=lambda s: [float(x) for x in s.split(",")],
                    default=[0.10, 0.20, 0.30])
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--Hq", type=int, default=28)
    ap.add_argument("--Hkv", type=int, default=4)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--sfa-bin", default="/root/p2_ascendc/sfa_test")
    ap.add_argument("--out", default="pfa_fair.json")
    args = ap.parse_args(argv)
    if not args.work:
        args.work = "/root/p2_e2e/L16384" if args.mode == "dump" else "/root/p5_synth"

    global torch_npu
    import torch_npu  # noqa: F811

    L, Hq, Hkv, D = args.length, args.Hq, args.Hkv, args.D
    dens_tags = [x.strip() for x in args.dens.split(",") if x.strip()]
    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    out = {
        "meta": {
            "mode": args.mode, "L": L, "Hq": Hq, "Hkv": Hkv, "D": D, "BLK": BLK,
            "iters": args.iters, "dens_tags": dens_tags,
            "pfa_mask_scope": "union_over_heads",
            "note": "A/B 同一 atten_mask 调用路径；C/D 走 aclnn 自研算子",
        },
        "layers": [],
    }

    for L_ in layers:
        layer_dir = os.path.join(args.work, f"layer{L_:02d}")
        if args.mode == "dump" and not os.path.isdir(layer_dir):
            print(f"SKIP layer {L_} (no {layer_dir})", flush=True)
            continue
        keep_arrays = {}
        if args.mode == "dump":
            for tag in dens_tags:
                p = os.path.join(layer_dir, f"keep_d{tag}.bin")
                if os.path.isfile(p):
                    keep_arrays[tag] = load_bin(p, (Hq, L // BLK, L // BLK))
            if not keep_arrays:
                print(f"SKIP layer {L_} (no keep_d*.bin)", flush=True)
                continue
            tags = [t for t in dens_tags if t in keep_arrays]
        else:
            tags = dens_tags
        r = measure_layer(args, L, Hq, Hkv, D, L_, tags, layer_dir, keep_arrays)
        out["layers"].append(r)
        print(json.dumps(r), flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
