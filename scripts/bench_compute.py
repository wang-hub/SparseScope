"""P1.5 计算 bench：块稀疏 GEMM / attention 的密度扫描（10%/30%/50%/100%）。

口径：scripts/metrics_schema.md v1.3。CSV 直写容器内文件，由宿主脚本 docker cp 取出。

要回答的问题：
  1. 选中 s 比例的块后，稠密 compute 的 TFLOPS 是否还保持？降到多少？
     （成本模型里的 eta(s) = TFLOPS(s)/TFLOPS(1.0)，决定加速是否线性）
  2. 310P 上"把选中块 gather 成连续 KV + 一次大 GEMM/FA" 与 "按 q 块分批 bmm"
     哪个 Cube 效率高？（决定 P2.3 kernel 的循环结构）
  3. 不融合 softmax（物化 L×n_sel score 矩阵）要多付多少？——用于论证 P2 必须融合。

测量策略（沿用 P1.2/P1.3 的教训）：
  - 输入一律 CPU 生成后 H2D：NPU 上 randn 会走 AICPU，与常驻 MindIE 冲突（507018）；
  - 空载基线用 tiny PFA / tiny matmul，t <= 1.5×t_null 标 launch_bound；
  - compute 段只报 TFLOPS，bw_eff_gbps 一律 -1（schema v1.2）；
  - 物化 score 矩阵的变体受显存限制（MindIE 常驻已占 78/89 GB），
    超过 MEM_BUDGET_MB 的组合直接跳过并记 SKIP，不冒险 OOM。
"""
import os
import statistics
import sys

import numpy as np
import torch
import torch_npu  # noqa: F401

H = int(os.environ.get("H", "4"))            # Q/KV head 数（MHA 形式，见 note）
D = int(os.environ.get("D", "128"))
BQ = int(os.environ.get("BQ", "128"))        # q 块大小
KVBLK = int(os.environ.get("KVBLK", "64"))   # kv 块大小（块稀疏粒度）
LS = [int(x) for x in os.environ.get("LS", "4096,8192,16384").split(",")]
DENS = [float(x) for x in os.environ.get("DENS", "0.1,0.3,0.5,1.0").split(",")]
ITERS = int(os.environ.get("ITERS", "20"))
ROUNDS = int(os.environ.get("ROUNDS", "5"))
WARMUP = int(os.environ.get("WARMUP", "5"))
MEM_BUDGET_MB = int(os.environ.get("MEM_BUDGET_MB", "768"))
VERIFY = int(os.environ.get("VERIFY", "0"))
ONLY_PFA = int(os.environ.get("ONLY_PFA", "0"))   # 1 = 只跑融合路径（大 head 数时物化 score 会 OOM）
BS = [int(x) for x in os.environ.get("BS", "").split(",") if x.strip()]  # 非空则只跑 B 扫描
OUT_CSV = os.environ.get("OUT_CSV", "")
fout = open(OUT_CSV, "w") if OUT_CSV else sys.stdout

torch.npu.set_device(0)
SCALE = 1.0 / (D ** 0.5)

COLS = ["schema_version", "exp_id", "component", "variant", "device", "dtype", "repeat",
        "t_us", "t_p90_us", "t_null_us", "logical_bytes", "physical_bytes", "flops",
        "bw_eff_gbps", "amp_vs_contig", "unit", "sync",
        "L", "batch", "n_heads", "head_dim", "block_size", "n_blocks", "k", "density",
        "align_bytes", "gather_pattern", "n_sel_tokens", "note"]

NULL = {"cube": 0.0, "pfa": 0.0, "vector": 0.0}


def emit(**kw):
    row = {c: -1 for c in COLS}
    row.update({"schema_version": "p1.3", "exp_id": "EXP-20261109-07",
                "component": "compute", "device": "Ascend310P1", "dtype": "fp16",
                "physical_bytes": -1, "bw_eff_gbps": -1, "amp_vs_contig": -1,
                "sync": 0, "batch": 1, "n_heads": H, "head_dim": D,
                "block_size": KVBLK, "n_blocks": -1, "k": -1, "density": -1,
                "align_bytes": -1, "gather_pattern": "none", "n_sel_tokens": -1,
                "note": ""})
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


def run(case, fn, unit, L, n_sel, density, flops, logical_bytes, variant,
        block_size=KVBLK, note="", n_heads=None, null_key=None):
    null_key = null_key or unit
    try:
        t_med, t_p90 = timeit(fn)
    except Exception as exc:
        emit(variant=variant, repeat=0, t_us=-1, t_p90_us=-1,
             t_null_us=round(NULL[null_key], 3),
             logical_bytes=logical_bytes, flops=flops, unit=unit, L=L,
             n_sel_tokens=n_sel, density=round(density, 4),
             block_size=block_size, n_heads=n_heads or H,
             note="FAILED:%s" % type(exc).__name__)
        print("  FAIL %-40s %r" % (case, exc), file=sys.stderr, flush=True)
        return None
    launch_bound = t_med <= 1.5 * NULL[null_key]
    t_eff = max(t_med - NULL[null_key], 0.001)
    tflops = flops / (t_eff * 1e-6) / 1e12 if flops > 0 else -1
    if launch_bound:
        tflops = -1
        note = (note + ";launch_bound").lstrip(";")
    emit(variant=variant, repeat=ITERS * ROUNDS, t_us=round(t_med, 3),
         t_p90_us=round(t_p90, 3), t_null_us=round(NULL[null_key], 3),
         logical_bytes=logical_bytes, flops=flops, unit=unit, L=L,
         n_sel_tokens=n_sel, density=round(density, 4), block_size=block_size,
         n_heads=n_heads or H, note=note)
    print("  %-40s t=%9.2fus eff=%9.2fus TFLOPS=%6.1f%s"
          % (case, t_med, t_eff, tflops if tflops > 0 else 0.0,
             "  [launch_bound]" if launch_bound else ""), file=sys.stderr, flush=True)
    return t_med


def nsel_of(L, dens):
    n = int(round(L * dens / KVBLK)) * KVBLK
    return max(KVBLK, min(L, n))


def nsel_of_b(L, dens, B):
    """按块粒度 B 把密度量化为整数个块，n_sel 是 PFA 实际看到的 token 数。"""
    n = int(round(L * dens / B)) * B
    return max(B, min(L, n))


def bytes_of(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def mem_ok(mb):
    return mb <= MEM_BUDGET_MB


_SEED = [0]


def cpu_rand(*shape):
    _SEED[0] += 1
    x = np.random.default_rng(_SEED[0]).standard_normal(shape).astype(np.float16)
    return torch.from_numpy(x).npu()


def verify():
    """小规模正确性：PFA 在 gather 后的 KV 上，应等于对选中块做稠密 attention。"""
    global H, D
    Lv, Hv, Dv, dv = 512, 2, 64, 0.5
    q = cpu_rand(1, Lv, Hv, Dv)
    k = cpu_rand(1, Lv, Hv, Dv)
    v = cpu_rand(1, Lv, Hv, Dv)
    ns = nsel_of(Lv, dv)
    out = torch_npu.npu_prompt_flash_attention(q, k[:, :ns], v[:, :ns], num_heads=Hv,
                                               scale_value=1.0 / (Dv ** 0.5),
                                               input_layout="BSND")
    qh = q.view(Lv, Hv, Dv).transpose(0, 1).float()
    kh = k.view(Lv, Hv, Dv)[:ns].transpose(0, 1).float()
    vh = v.view(Lv, Hv, Dv)[:ns].transpose(0, 1).float()
    s = torch.bmm(qh, kh.transpose(1, 2)) * (1.0 / (Dv ** 0.5))
    p = torch.softmax(s, dim=-1)
    ref = torch.bmm(p, vh)
    got = out.view(Lv, Hv, Dv).transpose(0, 1).float()
    err = float((got - ref).abs().max())
    print("VERIFY pfa_gathered L=%d n_sel=%d max_abs_err=%.6f %s"
          % (Lv, ns, err, "PASS" if err < 5e-2 else "FAIL"), file=sys.stderr, flush=True)
    return err < 5e-2


print("H=%d D=%d BQ=%d KVBLK=%d LS=%s DENS=%s iters=%d rounds=%d mem_budget=%dMB verify=%d"
      % (H, D, BQ, KVBLK, LS, DENS, ITERS, ROUNDS, MEM_BUDGET_MB, VERIFY),
      file=sys.stderr, flush=True)
print(",".join(COLS), file=fout, flush=True)

if VERIFY:
    ok = verify()
    print("DONE verify=%s" % ok, file=sys.stderr, flush=True)
    sys.exit(0 if ok else 1)

# ---------- 0. 空载基线 ----------
tq = cpu_rand(1, 64, H, D)
NULL["pfa"] = timeit(lambda: torch_npu.npu_prompt_flash_attention(
    tq, tq, tq, num_heads=H, scale_value=SCALE, input_layout="BSND"))[0]
tc = cpu_rand(64, D)
NULL["cube"] = timeit(lambda: torch.bmm(tc.unsqueeze(0), tc.unsqueeze(0).transpose(1, 2)))[0]
tv = cpu_rand(1, 64, 256)
NULL["vector"] = timeit(lambda: torch.softmax(tv, dim=-1))[0]
NULL["mixed"] = NULL["cube"]
print("  null: pfa=%.2fus cube=%.2fus vector=%.2fus"
      % (NULL["pfa"], NULL["cube"], NULL["vector"]), file=sys.stderr, flush=True)
emit(variant="null_pfa", repeat=ITERS * ROUNDS, t_us=round(NULL["pfa"], 3),
     t_p90_us=round(NULL["pfa"], 3), t_null_us=round(NULL["pfa"], 3),
     logical_bytes=0, flops=0, unit="mixed", L=64, n_sel_tokens=64, density=1.0,
     note="overhead_baseline;pfa")
emit(variant="null_cube", repeat=ITERS * ROUNDS, t_us=round(NULL["cube"], 3),
     t_p90_us=round(NULL["cube"], 3), t_null_us=round(NULL["cube"], 3),
     logical_bytes=0, flops=0, unit="cube", L=64, n_sel_tokens=64, density=1.0,
     note="overhead_baseline")

# ---------- 0b. B 扫描：compute 只依赖 n_sel，还是也依赖块粒度 B？ ----------
# 设计要点：融合路径把选中块 gather 成连续 KV，PFA 只看到 n_sel 个 token。
# 因此 (a) 同一 n_sel、不同 B 是严格对照（应完全一致）；
#       (b) 同一名义密度、不同 B 会因块取整得到不同 n_sel（B 的唯一真实影响）。
if BS:
    for L in LS:
        q = cpu_rand(1, L, H, D)
        kfull = cpu_rand(1, L, H, D)
        vfull = cpu_rand(1, L, H, D)
        for dens in DENS:
            for B in BS:
                ns = nsel_of_b(L, dens, B)
                nblk = ns // B
                d_act = ns / float(L)
                flops = 4 * L * ns * H * D
                io_bytes = (L + 2 * ns) * H * D * 2 + L * H * D * 2
                run("pfa_gathered B=%d s=%.2f n=%d" % (B, dens, ns),
                    lambda ns=ns: torch_npu.npu_prompt_flash_attention(
                        q, kfull[:, :ns], vfull[:, :ns], num_heads=H,
                        scale_value=SCALE, input_layout="BSND"),
                    "cube", L, ns, d_act, flops, io_bytes, "pfa_gathered_bs",
                    block_size=B,
                    note="fused;contiguous_kv;MHA_H%d;n_blocks=%d;nom_s=%.2f"
                         % (H, nblk, dens),
                    null_key="pfa")
        del q, kfull, vfull
        torch.npu.empty_cache()
    print("DONE", file=sys.stderr, flush=True)
    sys.exit(0)

# ---------- 1. 主扫描 ----------
for L in LS:
    q = cpu_rand(1, L, H, D)
    kfull = cpu_rand(1, L, H, D)
    vfull = cpu_rand(1, L, H, D)
    qh = q.view(L, H, D).transpose(0, 1).contiguous()            # (H, L, D)
    qb4 = q.view(L // BQ, BQ, H, D).permute(2, 0, 1, 3).contiguous()  # (H, nq, BQ, D)
    nq = L // BQ

    for dens in DENS:
        ns = nsel_of(L, dens)
        d_act = ns / float(L)
        tag = "L=%d s=%.2f n=%d" % (L, d_act, ns)
        kt = kfull.view(L, H, D)[:ns].transpose(0, 1).transpose(1, 2).contiguous()  # (H, D, ns)
        vh = vfull.view(L, H, D)[:ns].transpose(0, 1).contiguous()                 # (H, ns, D)
        flops = 4 * L * ns * H * D
        io_bytes = (L + 2 * ns) * H * D * 2 + L * H * D * 2

        # 1.1 融合路径：gather 成连续 KV + PromptFlashAttention（P2 的目标路径）
        run("pfa_gathered %s" % tag,
            lambda ns=ns: torch_npu.npu_prompt_flash_attention(
                q, kfull[:, :ns], vfull[:, :ns], num_heads=H,
                scale_value=SCALE, input_layout="BSND"),
            "cube", L, ns, d_act, flops, io_bytes, "pfa_gathered",
            note="fused;contiguous_kv;MHA_H%d" % H, null_key="pfa")

        # 1.2 纯 QK GEMM：Cube 效率曲线（不含 softmax / PV）
        if ONLY_PFA:
            pass
        elif mem_ok(H * L * ns * 2 / 1e6 + bytes_of([qh, kt]) / 1e6):
            run("gemm_qk %s" % tag, lambda: torch.bmm(qh, kt), "cube", L, ns, d_act,
                2 * L * ns * H * D, (L + ns) * H * D * 2, "gemm_qk",
                note="qk_only;flat_gather")
        else:
            print("  SKIP gemm_qk %s (score %.0fMB > %dMB)"
                  % (tag, H * L * ns * 2 / 1e6, MEM_BUDGET_MB), file=sys.stderr, flush=True)

        # 1.3 按 q 块分批 QK：模拟每个 q 块选不同块（块稀疏的真实循环结构）
        if ONLY_PFA:
            pass
        elif mem_ok(H * L * ns * 2 / 1e6 + bytes_of([qb4, kt]) / 1e6):
            kt4 = kt.unsqueeze(1)  # (H,1,D,ns) 广播，不物化
            run("bmm_qk_qblocks %s" % tag, lambda: torch.matmul(qb4, kt4), "cube", L, ns,
                d_act, 2 * L * ns * H * D, (L + ns) * H * D * 2, "bmm_qk_qblocks",
                block_size=BQ, note="qk_only;per_qblock;nq=%d" % nq)
        else:
            print("  SKIP bmm_qk_qblocks %s (%.0fMB > %dMB)"
                  % (tag, H * L * ns * 2 / 1e6, MEM_BUDGET_MB), file=sys.stderr, flush=True)

        # 1.4 不融合：QK + softmax + PV，score 矩阵物化到 HBM
        if ONLY_PFA:
            pass
        elif mem_ok(2 * H * L * ns * 2 / 1e6 + bytes_of([qh, kt, vh]) / 1e6):
            def unfused(qh=qh, kt=kt, vh=vh):
                s = torch.bmm(qh, kt)
                p = torch.softmax(s, dim=-1)
                return torch.bmm(p, vh)
            run("attn_unfused %s" % tag, unfused, "mixed", L, ns, d_act, flops,
                3 * H * L * ns * 2, "attn_unfused",
                note="score_matrix_materialized;3x_rw")
            s_pre = torch.bmm(qh, kt)
            run("softmax_score %s" % tag, lambda: torch.softmax(s_pre, dim=-1), "vector",
                L, ns, d_act, 0, 2 * H * L * ns * 2, "softmax_score",
                note="vector_only;score_precomputed")
            del s_pre
        else:
            print("  SKIP unfused %s (%.0fMB > %dMB)"
                  % (tag, 2 * H * L * ns * 2 / 1e6, MEM_BUDGET_MB), file=sys.stderr, flush=True)

    # 1.5 GQA 校验点：Qwen2.5-7B 真实配比（28 Q head / 4 KV head），只测 50% 密度
    if L >= 8192 and H != 28:
        ns = nsel_of(L, 0.5)
        hq = 28
        qg = cpu_rand(1, L, hq, D)
        try:
            run("pfa_gqa28 %d" % L,
                lambda: torch_npu.npu_prompt_flash_attention(
                    qg, kfull[:, :ns], vfull[:, :ns], num_heads=hq,
                    num_key_value_heads=H, scale_value=SCALE, input_layout="BSND"),
                "cube", L, ns, ns / float(L), 4 * L * ns * hq * D,
                (L * hq + 2 * ns * H) * D * 2, "pfa_gqa28", n_heads=hq,
                note="gqa_28q_4kv;s=0.50", null_key="pfa")
        except Exception as exc:
            print("  FAIL pfa_gqa28 %d: %r" % (L, exc), file=sys.stderr, flush=True)

    del q, kfull, vfull, qh, qb4
    torch.npu.empty_cache()

print("DONE", file=sys.stderr, flush=True)
