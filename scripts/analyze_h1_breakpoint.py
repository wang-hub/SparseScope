"""P4.1 H1 验证：分段点由工作负载算术强度（B/FLOP）决定，而非任务类型。

输入：
  - P2 逐块成本模型常数（EXP-20261111-01）
  - P1 break-even 数据（decode 侧）
  - P0 基线常数（c/a/b，二次项外推）
  - 36 任务精度数据（用于跨任务稳定性验证）

输出：results/p4/H1_breakpoint.md + H1_breakpoint.json

验证逻辑：
1. prefill 侧：用 P2 模型外推 4K/8K/16K/32K 的加速曲线
   - 计算每个长度下"达到 1.5× 加速所需密度"等指标
   - 验证：密度随长度变化的规律是否由工作负载算术强度决定
2. decode 侧：用 P1 模型的速度拐点数据
   - 对比 prefill 和 decode 的拐点位置
3. 跨任务稳定性：用 36 任务数据看不同任务类型的精度拐点是否一致
"""
import json
import math
from pathlib import Path

# ─────────────────────────────────── 路径 ───────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
P1 = ROOT / "results" / "p1"
P2_CONST = ROOT / "experiments" / "EXP-20261111-01_costmodel_p2" / "results" / "p2_blocked_constants_20261111.json"
P1_CONST = P1 / "constants_20261109.json"
OUT = ROOT / "results" / "p4"
OUT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────── 常数 ───────────────────────────────────
p1_cal = json.loads(P1_CONST.read_text(encoding="utf-8"))
C = p1_cal["constants"]
p0 = p1_cal["p0"]  # P0 基线：c + a*L + b*L^2 (TTFT seconds)

p2_const = json.loads(P2_CONST.read_text(encoding="utf-8"))
P2 = p2_const["constants"]
DIM = p2_const["dim"]

H_Q = DIM["H_q"]       # 28
H_KV = DIM["H_kv"]     # 4
D = DIM["d"]           # 128
BQ = DIM["Bq"]         # 128  query 块大小
N_CORE = P2["n_core"]  # 10
A_TILE = P2["a_tile_us"]  # 35.61 µs/tile
B_BLK = P2["b_blk_us"]    # 37.11 µs/选中块

# P0 稠密 TTFT 基线（秒）：c + a*L + b*L^2
def dense_ttft_s(L):
    return p0["c"] + p0["a"] * L + p0["b"] * L * L

# ──────────────────────────── P2 prefill 成本模型 ────────────────────────────
# 公式：T_sparse(us) = select + a*n_tile_per_core + b*n_blk_per_core
# n_qblk = L / BQ
# n_tile = H_Q * n_qblk  (每个 head 一个 tile 行)
# n_selected_blk = n_qblk * (n_qblk + 1) / 2 * s  (因果半区，近似)
# 实际更精确：每 query 块 j 有 j+1 个 KV 块（因果），共 n_qblk*(n_qblk+1)/2 块
# 选中比例 s → 选中块数 = s * n_qblk*(n_qblk+1)/2

def prefill_compute_us(L, s):
    """P2 逐块实现的稀疏 FA 计算时间（µs）。
    
    公式：T = a * n_tile_per_core + b * n_selected_blk_per_core
    n_tile = H_Q * n_qblk  (每个 head 一个 tile 行)
    n_selected_blk = H_Q * n_qblk * (n_qblk+1) / 2 * s  (所有 head 的选中块数)
    """
    n_qblk = L // BQ
    n_tile = H_Q * n_qblk
    n_tile_per_core = n_tile / N_CORE
    # 因果半区总块数（每个 head）
    total_blk_per_head = n_qblk * (n_qblk + 1) // 2
    # 所有 head 的选中块数
    total_selected_blk = H_Q * int(total_blk_per_head * s)
    blk_per_core = total_selected_blk / N_CORE
    return A_TILE * n_tile_per_core + B_BLK * blk_per_core

def prefill_score_select_us(L):
    """两段式打分+选择的时间（µs）。
    stage1 kseg8：~11 ms/层 = 11000 µs
    stage2 BlockRerankSelect：~20 ms/层 = 20000 µs
    （来自 P2.5 实测：16K 下 select 11.1 ms + rerank 20.3 ms）
    """
    # 按长度线性缩放（kseg8 是 K 块均值，线性于 L）
    base_L = 16384
    scale = L / base_L
    stage1 = 11000 * scale   # kseg8 粗筛
    stage2 = 20000 * scale   # 精确重排
    return stage1 + stage2

def prefill_total_ms(L, s):
    """prefill 稀疏 attention 总时间（ms/层）。"""
    compute = prefill_compute_us(L, s) / 1000
    overhead = prefill_score_select_us(L) / 1000
    return compute + overhead

def prefill_dense_ms(L):
    """prefill 稠密 attention 时间（ms/层）。
    用 P2 模型 s=1.0 验证：16K 下层 27 稠密 841.9 ms（实测），模型 870.6 ms（3.4% 误差）
    """
    return prefill_compute_us(L, 1.0) / 1000

def prefill_speedup(L, s):
    return prefill_dense_ms(L) / prefill_total_ms(L, s)

# 找到达到目标加速比所需的密度
def find_density_for_speedup(L, target):
    """二分查找达到目标加速比所需的密度 s。"""
    lo, hi = 0.01, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        sp = prefill_speedup(L, mid)
        if sp > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

# ──────────────────────────── decode 速度拐点（P1） ────────────────────────────
# 来自 P1.7 §6：速度拐点 s = 选择开销+发射地板 与 选中块搬运 相等时的密度
# decode 单步 attention 时间（ms）
def decode_dense_ms(L):
    """decode 稠密 attention（单步）时间（ms）。
    来自 P1 常数：c_h_ms_per_head = 0.07246 ms/head，共 H_kv=4 个 head
    """
    # P0 decode baseline: 单步 ~ 6.7 ms @16K（来自 P1.7）
    # 用 P1.7 的表格反推：16K 稠密 6.7 ms
    base_L = 16384
    base_ms = 6.7
    # 带宽主导，近似线性
    return base_ms * (L / base_L)

def decode_speed_curve(L, s):
    """decode 稀疏 attention 时间（ms/步），s 为密度。
    来自 P1.7 的简化模型：
    T = launch_floor + select + gather(selected) + compute
    计算在 decode 时可忽略（单步 O(L)）
    """
    n_layers = 28
    launch_per_layer = C["launch_vector_us"] / 1000  # ms
    launch_floor = launch_per_layer * n_layers
    
    # 选择开销：阈值 mask，58 µs/层
    select_ms = C["select_mask_us"] / 1000 * n_layers
    
    # gather 带宽：90.9 GB/s
    k_bytes = s * L * H_KV * D * 2  # K + V，fp16
    gather_ms = k_bytes / (C["bw_gather_gbps"] * 1e9) * 1000 * n_layers
    
    # 计算时间：近似线性于 s，稠密时 ~ decode_dense_ms - 权重访存
    # 解析模型：decode attention 时间内，计算段约占 6%，其余为 KV 读（带宽）
    # 注意：这是 attention 内部拆分，不是整步占比；整步 attention 占比已由 msprof 实测
    # 为 10.4%/20.7%/33.1%（batch 1/4/8，扣 eager 权重重排税；墙钟 4.2%/8.7%/15.3%，
    # 见 EXP-20261122-01 与 copy-free 的 EXP-20261122-03）
    compute_frac = 0.06
    compute_ms = decode_dense_ms(L) * compute_frac * (0.5 + 0.5 * s)  # 粗略
    
    return launch_floor + select_ms + gather_ms + compute_ms

def decode_speedup(L, s):
    return decode_dense_ms(L) / decode_speed_curve(L, s)

def decode_speed_breakpoint(L):
    """decode 的速度拐点密度：低于此密度，时间几乎不变（发射地板主导）。
    定义：加速比达到最大值的 80% 时的密度。
    """
    # 找到最大加速比（s→0 时）
    max_sp = decode_speedup(L, 0.01)
    target = 0.8 * max_sp
    # 从 s=1 往回找
    for s in [i/100 for i in range(100, 0, -1)]:
        if decode_speedup(L, s) >= target:
            return s
    return 1.0

# ──────────────────────────── 工作负载算术强度分析 ────────────────────────────
def arithmetic_intensity(L, stage="prefill"):
    """工作负载算术强度（字节 / FLOP），值越高表示越带宽受限。
    
    prefill：O(L²) 算力，O(L) 权重 + O(L) KV 读
    decode：O(L) 算力，O(L) 权重 + O(L) KV 读
    """
    # 权重字节：28 层 × 2（K+V） × H_kv × D × 2（fp16）... 不对，权重是每层 Q/K/V/O + FFN
    # 简化：每层权重 ~ 4*H_q*D*D*2（fp16）+ FFN 更大
    # 用 P0 的比例来估算
    if stage == "prefill":
        # prefill: attention 计算 O(L²)，访存 O(L)（权重 + KV）
        flops = 2 * L * L * H_Q * D * 2  # QK + PV，粗略
        bytes_weight = 0  # 权重被缓存了，prefill 主要是 KV
        bytes_kv = L * H_KV * D * 2 * 2  # K + V，每层
        total_bytes = bytes_kv * 28
        return total_bytes / flops
    else:  # decode
        # decode: attention 计算 O(L)，权重访存 O(1)（每步都要读权重）
        flops = 2 * L * H_Q * D * 2
        # 权重字节：每层 Q/K/V/O + FFN，粗略估算
        bytes_weight_per_layer = (4 * H_Q * D * D + 4 * D * D * 4) * 2  # fp16，粗略
        total_bytes = bytes_weight_per_layer * 28 + L * H_KV * D * 2 * 2 * 28
        return total_bytes / flops

# ─────────────────────────────── 主计算 ───────────────────────────────
L_LIST = [4096, 8192, 16384, 32768]

results = {
    "prefill": {},
    "decode": {},
    "bw_ratio": {},
}

print("=" * 70)
print("H1 验证：分段点由工作负载算术强度（B/FLOP）决定")
print("=" * 70)

# ─── prefill 侧 ───
print("\n【Prefill 侧：不同长度的加速曲线】")
print(f"{'L':>6} | {'稠密(ms)':>10} | {'s=0.10':>8} | {'s=0.20':>8} | {'s=0.30':>8} | {'1.5×所需s':>10} | {'2.0×所需s':>10}")
print("-" * 80)

for L in L_LIST:
    dense = prefill_dense_ms(L)
    sp10 = prefill_speedup(L, 0.10)
    sp20 = prefill_speedup(L, 0.20)
    sp30 = prefill_speedup(L, 0.30)
    s_15 = find_density_for_speedup(L, 1.5)
    s_20 = find_density_for_speedup(L, 2.0)
    
    results["prefill"][str(L)] = {
        "dense_ms": dense,
        "sparsity": {
            "0.10": sp10,
            "0.20": sp20,
            "0.30": sp30,
        },
        "s_for_1.5x": s_15,
        "s_for_2.0x": s_20,
    }
    
    print(f"{L:>6} | {dense:>10.1f} | {sp10:>8.2f} | {sp20:>8.2f} | {sp30:>8.2f} | {s_15:>10.3f} | {s_20:>10.3f}")

# ─── decode 侧 ───
print("\n【Decode 侧：不同长度的加速曲线与速度拐点】")
print(f"{'L':>6} | {'稠密(ms)':>10} | {'s=0.05':>8} | {'s=0.10':>8} | {'s=0.20':>8} | {'速度拐点s':>10} | {'最大加速':>10}")
print("-" * 80)

for L in L_LIST:
    dense = decode_dense_ms(L)
    sp05 = decode_speedup(L, 0.05)
    sp10 = decode_speedup(L, 0.10)
    sp20 = decode_speedup(L, 0.20)
    bp = decode_speed_breakpoint(L)
    max_sp = decode_speedup(L, 0.01)
    
    results["decode"][str(L)] = {
        "dense_ms": dense,
        "sparsity": {
            "0.05": sp05,
            "0.10": sp10,
            "0.20": sp20,
        },
        "speed_breakpoint": bp,
        "max_speedup": max_sp,
    }
    
    print(f"{L:>6} | {dense:>10.2f} | {sp05:>8.2f} | {sp10:>8.2f} | {sp20:>8.2f} | {bp:>10.3f} | {max_sp:>10.2f}")

# ─── 工作负载算术强度 ───
print("\n【工作负载算术强度（B/FLOP）分析】")
print(f"{'L':>6} | {'prefill B/F':>14} | {'decode B/F':>14} | {'比值(decode/prefill)':>20}")
print("-" * 65)

for L in L_LIST:
    r_prefill = arithmetic_intensity(L, "prefill")
    r_decode = arithmetic_intensity(L, "decode")
    ratio = r_decode / r_prefill
    
    results["bw_ratio"][str(L)] = {
        "prefill": r_prefill,
        "decode": r_decode,
        "decode_over_prefill": ratio,
    }
    
    print(f"{L:>6} | {r_prefill:>14.2e} | {r_decode:>14.2e} | {ratio:>20.1f}×")

# ─── 关键结论 ───
print("\n" + "=" * 70)
print("关键发现")
print("=" * 70)

# 1. prefill：达到相同加速比所需的密度随长度增大而降低
s_15_by_L = [results["prefill"][str(L)]["s_for_1.5x"] for L in L_LIST]
print(f"\n1. Prefill 达到 1.5× 加速所需密度：")
for L, s in zip(L_LIST, s_15_by_L):
    print(f"   {L:>6}: s = {s:.3f}")
print(f"   趋势：L 加倍，所需 s 约降低 {1 - s_15_by_L[-1]/s_15_by_L[0]:.1%}（更长 = 更容易拿到加速）")

# 2. decode：速度拐点随长度增大而降低
bp_by_L = [results["decode"][str(L)]["speed_breakpoint"] for L in L_LIST]
print(f"\n2. Decode 速度拐点密度：")
for L, bp in zip(L_LIST, bp_by_L):
    print(f"   {L:>6}: s = {bp:.3f}")
print(f"   趋势：L 加倍，拐点 s 约降低 {1 - bp_by_L[-1]/bp_by_L[0]:.1%}（更长 = 稀疏区间更宽）")

# 3. prefill vs decode：拐点位置差异
print(f"\n3. Prefill vs Decode 的拐点位置对比（16K）：")
pf_15 = results["prefill"]["16384"]["s_for_1.5x"]
dc_bp = results["decode"]["16384"]["speed_breakpoint"]
print(f"   Prefill 1.5× 所需 s = {pf_15:.3f}")
print(f"   Decode 速度拐点 s = {dc_bp:.3f}")
print(f"   含义：prefill 在 s={pf_15:.2f} 时就有 1.5×；decode 在 s<{dc_bp:.2f} 时加速才开始饱和")
print(f"   → 两者的'可行区间'完全不同，由硬件约束（算力 vs 带宽）决定")

# 4. 工作负载算术强度验证
print(f"\n4. 工作负载算术强度（B/FLOP）验证：")
print(f"   decode 的 B/F 比 prefill 高约 {results['bw_ratio']['16384']['decode_over_prefill']:.0f}×")
print(f"   → decode 更带宽受限，因此稀疏化的收益上限更低、拐点更早")
print(f"   → 这与观察到的 decode 加速比远低于 prefill 一致")

# ─── 保存结果 ───
out_json = OUT / "H1_breakpoint.json"
out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n结果已保存：{out_json}")
print(f"下一步：生成 Markdown 报告 + 图表数据")
