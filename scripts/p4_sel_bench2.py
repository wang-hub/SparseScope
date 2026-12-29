#!/usr/bin/env python3
"""W4 选择开销微基准 v2：相位分解 + 去掉 per-kv-head / per-stride 的 Python 循环。

为什么要 v2
  p4_sel_bench.py 直接给 p4_selectors.py 的参考实现计时，而参考实现为了可读性把
  kv-head 与反对角线 stride 展开成 Python 循环（xattn 每层 16×8=128 次小 matmul），
  16K 下这部分解释器+小算子启动开销会盖过算法本身，导致「XAttention 选择最贵」这类
  结论混入了实现风格差异，不能直接当作算法开销写进论文。

v2 的做法
  - 每个方法拆成两段分别计时：
      score  : 只算块分数 s(nh,nqb,nb)（NPU 侧，同步后计时）
      select : 公共的 top-k 填充（CPU numpy，所有方法完全相同，`_fill_topk_batch`）
      total  : score + select
  - 对 quest / moba / infllm / xattn 给出等价但批量化（bmm / repeat_interleave）的
    v2 实现，去掉 Python 循环；与 v1 做 keep 一致性对拍，确认「同一算法」后才计时。
  - static / random / oracle 不参与「kernel 可实现性」对比，直接沿用 v1。

口径说明
  - 所有耗时都是 Python/torch 参考链路，不是部署 kernel；部署侧只有 BlockScoreSelect
    (11.0 ms/层) 与 BlockRerankSelect (20.5 ms/层) 有 kernel 级实测。
  - 因此 v2 表用于「同硬件、同数据、同预算下的算法选择开销」横向排序，绝对值需注明口径。

用法（板端容器内）
  python3 p4_sel_bench2.py --L 8192,16384 --nh 40 --hkv 8 --dens 2000 --iters 5 \
      --out /root/p3/sel_bench2.json
"""
import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

import p3_model_run as P
import p4_selectors as SEL

torch.npu.set_device(0)


# ---------------------------------------------------------------- 公共准备
def prep(q4, k4, L):
    """把 (1,L,H,D) fp16 拆成块视图，全程视图不复制。"""
    nh, hkv = q4.shape[2], k4.shape[2]
    nqb, nb = L // P.BQ, L // P.BLK
    qf = q4[0, :L].permute(1, 0, 2)                    # (nh,L,D)
    kf = k4[0, :L].permute(1, 0, 2)                    # (hkv,L,D)
    return qf.unflatten(1, (nqb, P.BQ)), kf.unflatten(1, (nb, P.BLK)), nh, hkv, nqb, nb


def ctx(st, L):
    nqb, nb = L // P.BQ, L // P.BLK
    valid, forced = P.causal_valid(L), SEL._forced(L, nqb, nb)
    k_rows = SEL._budget_rows(st.densI, nqb, st.k_min)
    return valid, forced, k_rows


def finish(s_all, st, L):
    """公共选块：device 分数 → keep[nh,nqb,nb] bool。"""
    valid, forced, k_rows = ctx(st, L)
    if isinstance(s_all, torch.Tensor):
        s_all = s_all.cpu().numpy()
    return SEL._fill_topk_batch(s_all, valid, forced, k_rows)


def rep_kv(t, g):
    """(hkv,...) → (nh,...)，每个 kv-head 连续重复 g 次。
    用 expand+reshape 而不是 repeat_interleave：后者在 310P 上退化为逐元素 gather，
    实测比等价实现慢约 3 个数量级（见项目记忆），会直接污染选择开销测量。"""
    hkv = t.shape[0]
    return t[:, None].expand(hkv, g, *t.shape[1:]).reshape(hkv * g, *t.shape[1:])


# ---------------------------------------------------------------- v2 score 实现
def quest_score(q4, k4, st, L):
    """Σ_c max(qmax·lo, qmax·hi)。因为 hi ≥ lo，故 qmax ≥ 0 时取 qmax·hi，qmax < 0 时取 qmax·lo；
    按符号拆成两个 bmm，避免物化 (nh,nqb,nb,D) 的逐元素大张量（v1 里就是它在 16K 下吃满开销）。"""
    qb, kb, nh, hkv, nqb, nb = prep(q4, k4, L)
    g = nh // hkv
    qmax = qb.amax(2).float()                                # (nh,nqb,D)
    lo = rep_kv(kb.amin(2).float(), g)                       # (nh,nb,D)
    hi = rep_kv(kb.amax(2).float(), g)                       # (nh,nb,D)
    pos = (qmax >= 0).to(qmax.dtype)
    return (torch.bmm(qmax * pos, hi.transpose(1, 2))
            + torch.bmm(qmax * (1.0 - pos), lo.transpose(1, 2)))


def moba_score(q4, k4, st, L):
    """qbar·kbar：一次 bmm，把 kv-head 循环消掉。"""
    qb, kb, nh, hkv, nqb, nb = prep(q4, k4, L)
    g = nh // hkv
    qbar = qb.sum(2, dtype=torch.float32) / P.BQ             # (nh,nqb,D)
    kbar = kb.sum(2, dtype=torch.float32) / P.BLK            # (hkv,nb,D)
    return torch.bmm(qbar, rep_kv(kbar, g).transpose(1, 2))


def infllm_score(q4, k4, st, L, nrep=4, nrow=8):
    """块内代表 token（近质心 nrep 个）× query 块末 nrow 行取 max。
    representative token 的选取与 v1 逐位一致，只是把 (hkv,nb) 合并成一批 topk。"""
    qb, kb, nh, hkv, nqb, nb = prep(q4, k4, L)
    g = nh // hkv
    kf = kb.float().reshape(hkv * nb, P.BLK, -1)             # (hkv*nb,BLK,D)
    mean = kf.mean(1, keepdim=True)
    idx = torch.topk(-((kf - mean) ** 2).sum(-1), nrep, dim=1).indices
    krep = torch.gather(kf, 1, idx[..., None].expand(-1, -1, kf.shape[-1]))
    krep = krep.reshape(hkv, nb * nrep, -1)                  # (hkv,nb*nrep,D)
    krep_e = rep_kv(krep, g)                                 # (nh,nb*nrep,D)

    last = np.minimum((np.arange(nqb) + 1) * P.BQ, L) - 1
    off = np.arange(nrow)
    rid = (np.maximum(0, last - nrow + 1)[:, None] + off[None, :]).clip(max=last[:, None])
    rid = rid.reshape(-1)
    qsel = q4[0, rid].permute(1, 0, 2).float()               # (nh,nqb*nrow,D)
    m = torch.bmm(qsel, krep_e.transpose(1, 2))              # (nh,nqb*nrow,nb*nrep)
    m = m.view(nh, nqb, nrow, nb, nrep)
    return m.amax(2).amax(-1)                                # (nh,nqb,nb)


def xattn_score(q4, k4, st, L, stride=8):
    """反对角线采样求和。对 t 与 d 的求和可合并成一次大 bmm（K = T·D），
    既去掉 v1 的 16×8 次小 matmul，也避免 16 次顺序 bmm 的发射开销。"""
    qb, kb, nh, hkv, nqb, nb = prep(q4, k4, L)
    g = nh // hkv
    ts = list(range(0, P.BLK, stride))
    qd = qb[:, :, ts, :].float().reshape(nh, nqb, -1)                     # (nh,nqb,T*D)
    kd = rep_kv(kb[:, :, [P.BLK - 1 - t for t in ts], :].float(), g)      # (nh,nb,T,D)
    kd = kd.reshape(nh, nb, -1)                                          # (nh,nb,T*D)
    return torch.bmm(qd, kd.transpose(1, 2))


V2 = {"quest": quest_score, "moba": moba_score, "infllm": infllm_score, "xattn": xattn_score}


# ---------------------------------------------------------------- 计时
def timed(fn, iters):
    """perf_counter + 同步，与 p4_sel_bench / harness 的 sel_ms 口径一致
    （含 Python 派发开销，因此 v2 的收益本身就是「去掉解释器循环」的收益）。"""
    fn()                                    # warmup（含首次 TBE 编译）
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), out


def bench_one(name, q4, k4, st, L, iters):
    """返回 {score, select, total, keep}。score/select 分开计时。"""
    row = {"selector": name, "L": L}

    v1 = SEL.SELECTORS[name]

    def run_v1():
        return v1(q4, k4, None, 0, st.mod, st)

    t_total, keep = timed(run_v1, iters)
    row["v1_total_ms"] = round(t_total, 3)

    if name in V2:
        sc = V2[name]
        # score 段（NPU 侧分数）
        t_score, s_all = timed(lambda: sc(q4, k4, st, L), iters)
        # select 段：回传 + 公共 top-k 填充（含 device→host 同步，v1_total 也含这一段）
        t_sel, keep2 = timed(lambda: finish(s_all, st, L), iters)
        row["v2_score_ms"] = round(t_score, 3)
        row["v2_select_ms"] = round(t_sel, 3)
        row["v2_total_ms"] = round(t_score + t_sel, 3)
        row["keep_match"] = bool((keep == keep2).all())
        row["keep_diff"] = int((keep != keep2).sum())
        # v1/v2 数学等价但求和顺序不同（v1 逐 kv-head 小 bmm + elementwise max，
        # v2 合并成大 bmm + 符号分支），浮点尾差会让 top-k 边界上的并列块互换。
        # 这里量化「被换掉的两个块分数差」：若相对差 < 1e-5 即判定为并列，而非算法差异。
        if not row["keep_match"]:
            s_np = s_all.detach().cpu().numpy() if isinstance(s_all, torch.Tensor) else np.asarray(s_all)
            scale = float(np.abs(s_np).max()) + 1e-12
            gap = 0.0
            for h, i in np.argwhere((keep != keep2).any(2)):
                o1 = np.flatnonzero(keep[h, i] & ~keep2[h, i])
                i2 = np.flatnonzero(keep2[h, i] & ~keep[h, i])
                if len(o1) == len(i2) and len(o1):
                    gap = max(gap, float(np.abs(s_np[h, i, o1] - s_np[h, i, i2]).max()))
                else:
                    gap = float("inf")
            row["keep_diff_gap_abs"] = gap
            row["keep_diff_gap_rel"] = gap / scale
            row["keep_match_tie"] = bool(row["keep_diff_gap_rel"] < 1e-5)
    else:
        row["v2_score_ms"] = None
        row["v2_select_ms"] = None
        row["v2_total_ms"] = None
        row["keep_match"] = None
        row["keep_diff"] = None

    row["dens"] = round(float(keep.sum()) / max(1, keep.shape[0] * P.causal_valid(L).sum()), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="8192,16384")
    ap.add_argument("--nh", type=int, default=40)
    ap.add_argument("--hkv", type=int, default=8)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--dens", type=int, default=2000)
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selectors", default="quest infllm moba xattn static random oracle")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    sels = a.selectors.split()
    out = []
    for L in [int(x) for x in a.L.split(",")]:
        print(f"\n=== L={L} nh={a.nh} hkv={a.hkv} dens={a.dens} iters={a.iters} ===", flush=True)
        # 310P 上 torch.randn 依赖的 StatelessRandomNormalV2(aicpu) 不可用，必须在 CPU 生成再 .npu()
        torch.manual_seed(a.seed)
        q4 = torch.randn(1, L, a.nh, a.D).half().npu()
        k4 = torch.randn(1, L, a.hkv, a.D).half().npu()
        st = SimpleNamespace(L=L, densI=a.dens, densI_layer=None, k_min=a.k_min, nh=a.nh,
                             mod=SimpleNamespace(config=SimpleNamespace(
                                 num_attention_heads=a.nh, num_key_value_heads=a.hkv)))
        for name in sels:
            row = bench_one(name, q4, k4, st, L, a.iters)
            out.append(row)
            if row["v2_total_ms"] is not None:
                print(f"  {name:8s} score={row['v2_score_ms']:8.2f}  select={row['v2_select_ms']:8.2f}"
                      f"  total={row['v2_total_ms']:8.2f}  (v1 {row['v1_total_ms']:8.2f})"
                      f"  keep_match={row['keep_match']} diff={row['keep_diff']}"
                      f"  dens={row['dens']}", flush=True)
            else:
                print(f"  {name:8s} v1_total={row['v1_total_ms']:8.2f}  dens={row['dens']}", flush=True)
        del q4, k4
        torch.npu.empty_cache()

    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\n[out] {a.out}")
    else:
        print("\n" + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
