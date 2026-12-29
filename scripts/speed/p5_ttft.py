#!/usr/bin/env python3
"""W5 阶段 B（SparseFlashAttn 安装态）：逐任务真实 prompt 测 TTFT。

口径
  - dense 臂：np_prompt_flash_attention（与归档 26.05 s 同一条代码路径），形状只取决于
    (模型, L)，与文本内容无关，因此每个模型只测一次，作为该模型全部任务的公共分母；
  - 稀疏臂：SFA 读阶段 A 生成的块表，逐样本测，任务内取中位；
  - 选择段成本不在这里测（进程内没有 BRS），按 kernel 实测叠加：
    BlockScoreSelect 11.0 ms/层 + BlockRerankSelect 19.76 ms/层。

用法（容器内，SFA 安装态）
  python3 p5_ttft.py --models /models/Qwen2.5-14B-Instruct,... \
      --L 16384 --keep-root /root/p5_speed --iters 2 --warmup 1 --out /root/p5_speed/ttft_all.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "/root/p3_src")
import p3_model_run as P  # noqa: E402
import p3_ttft_sfa as T  # noqa: E402

BLK = 128
TASKS = ("ruler", "longbench2", "ppl")
SEL_MS = 11.0 + 19.76


def mark(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def mem(tag):
    f, t = torch.npu.mem_get_info()
    print(f"[mem] {tag}: free={f/2**30:.1f}GiB total={t/2**30:.1f}GiB "
          f"alloc={torch.npu.memory_allocated(0)/2**30:.1f}GiB", flush=True)


def tag_of(p):
    return os.path.basename(p.rstrip("/"))


def _noop():
    pass


def warm_forkserver():
    """在模型上设备之前把 forkserver 建好。

    Ascend 的编译池用 multiprocessing forkserver 起 worker。若首次编译发生在模型
    已驻留设备之后，fork 出的子进程会继承并复制一份设备显存（14B 下等于 +28GiB），
    把 14B 从 25GiB 余量直接挤到 1GiB，前向慢 3 倍以上。先在空进程里 join 一次
    dummy 子进程，后续 worker 都从这个"空" server 派生。
    """
    import multiprocessing as mp
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload([])
    p = ctx.Process(target=_noop)
    p.start()
    p.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--L", type=int, default=16384)
    ap.add_argument("--keep-root", default="/root/p5_speed")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default="/root/p5_speed/ttft_all.json")
    a = ap.parse_args()

    nb = (a.L + BLK - 1) // BLK
    warm_forkserver()
    mem("after forkserver warmup")
    recs = []
    for mp in [x.strip() for x in a.models.split(",") if x.strip()]:
        tag = tag_of(mp)
        mark(f"=== model {tag}")
        P.MODEL = mp
        model, cfg = P.load_model(mp)
        mem("after load")
        nl = len(model.model.layers)
        nh = cfg.num_attention_heads

        dirs = []
        for task in TASKS:
            for k in range(16):
                d = os.path.join(a.keep_root, tag, f"{task}_{k}")
                if os.path.isdir(d):
                    dirs.append((task, k, d))
        if not dirs:
            raise RuntimeError(f"{tag} 没有块表，先跑 p5_keep.py")
        mark(f"{tag}: {len(dirs)} 个样本块表")

        ids0 = np.fromfile(os.path.join(dirs[0][2], "ids.bin"), np.int64)
        if ids0.size != a.L:
            raise RuntimeError(f"ids 长度 {ids0.size} != L={a.L}")

        # ---- dense 臂（每模型一次）
        P.install(model, "dense", None, a.L, 4, False, reuse_qkv_buf=True)
        mem("after install dense")
        dense_ts, _ = T.run_ttft(model, ids0, a.warmup, a.iters)
        mem("after dense fwd")
        P.AttnState.attn_bench = True
        T.run_ttft(model, ids0, 0, 1)
        mem("after dense bench")
        attn_dense = [round(float(v), 2) for v in P.AttnState.t_attn]
        P.AttnState.attn_bench = False
        P.AttnState.reuse_qkv_buf = False
        P.AttnState.b_q4 = P.AttnState.b_k4 = P.AttnState.b_v4 = None
        P.AttnState.kv = [None] * nl
        d_med = float(np.median(dense_ts))
        mark(f"{tag} dense TTFT med={d_med:.0f}ms attn={sum(attn_dense):.0f}ms")
        recs.append({"model": tag, "arm": "dense", "L": a.L, "n_layers": nl,
                     "ttft_ms": round(d_med, 1),
                     "ttft_runs": [round(x, 1) for x in dense_ts],
                     "attn_ms_total": round(float(sum(attn_dense)), 1),
                     "attn_ms_per_layer": round(float(np.mean(attn_dense)), 2),
                     "npu_peak_GiB": round(torch.npu.max_memory_allocated(0) / 2**30, 1)})
        torch.npu.empty_cache()

        # ---- 稀疏臂（逐样本）
        for task, k, d in dirs:
            keeps = []
            for li in range(nl):
                arr = np.fromfile(os.path.join(d, f"keep_layer{li:02d}.bin"), np.float16)
                keeps.append(torch.from_numpy(arr.reshape(nh, nb, nb)).npu())
            valid = P.causal_valid(a.L)
            dens = [float((x.cpu().numpy() > 0.5)[:, valid].sum()) / float(valid.sum() * nh)
                    for x in keeps]
            ids = np.fromfile(os.path.join(d, "ids.bin"), np.int64)
            T.install_sfa(model, keeps, a.L, attn_bench=False)
            ts, _ = T.run_ttft(model, ids, a.warmup, a.iters)
            mem(f"after sfa {task}_{k}")
            s_med = float(np.median(ts))
            rec = {"model": tag, "arm": "sfa", "task": task, "k": k, "L": a.L,
                   "n_layers": nl, "dens": round(float(np.mean(dens)), 4),
                   "ttft_ms": round(s_med, 1), "ttft_runs": [round(x, 1) for x in ts],
                   "ttft_plus_sel_ms": round(s_med + SEL_MS * nl, 1),
                   "speedup_model_only": round(d_med / s_med, 3),
                   "speedup_with_selection": round(d_med / (s_med + SEL_MS * nl), 3)}
            if k == 0:
                P.AttnState.attn_bench = True
                T.run_ttft(model, ids, 0, 1)
                attn_sfa = [round(float(v), 2) for v in P.AttnState.t_attn]
                P.AttnState.attn_bench = False
                rec["attn_ms_total"] = round(float(sum(attn_sfa)), 1)
                rec["attn_ms_per_layer"] = round(float(np.mean(attn_sfa)), 2)
                rec["attn_share_dense"] = round(float(sum(attn_dense)) / d_med, 4)
                rec["attn_share_sfa"] = round(float(sum(attn_sfa)) / s_med, 4)
            recs.append(rec)
            mark(f"{tag} {task}_{k} dens={rec['dens']:.4f} sfa={s_med:.0f}ms "
                 f"x{d_med/s_med:.2f} (含选择 x{d_med/(s_med+SEL_MS*nl):.2f})")
            del keeps
            torch.npu.empty_cache()
        del model
        torch.npu.empty_cache()

    json.dump(recs, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps([r for r in recs if r["arm"] == "dense"], indent=1), flush=True)
    mark(f"written {a.out}")


if __name__ == "__main__":
    main()
