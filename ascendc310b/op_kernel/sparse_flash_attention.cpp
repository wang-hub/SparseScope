// P3-B310 v7：块稀疏 FlashAttention（Ascend C，310B / dav_m300）
//
// 由 310P 版移植，数值路径不变，执行结构按 310B 的硬件语义重写。
// 本版为「正确性优先」的全串行实现：每个跨流水依赖都用立即 SetFlag+WaitFlag 闭合，
// 不做流水重叠，便于逐步验证；性能优化留到后续。
//
// ★ 310B（dav_m300）已在板端 CANN 8.0.RC1 头文件核实的硬约束：
//   1) PipeBarrier<PIPE_ALL> 与所有 PipeBarrier<PIPE_x> 均为空实现（直接 return），
//      不能用来同步。所有跨流水依赖必须显式 SetFlag<HardEvent::X> + WaitFlag 配对。
//      （DataSyncBarrier/dsb 在 310B 上会触发设备异常 507015，不可用。）
//      另：跨迭代「待决信用」flag 若在 kernel 结束时未闭合会挂死，故事件均立即配对。
//   2) 没有 FIX_V / FIX_MTE1 事件：PIPE_FIX 只能同步到 M / MTE2 / MTE3 / S。
//      Fixpipe(L0C->UB) 写出的数据不能被 PIPE_V 直接安全读取，故用片上 L1 回弹：
//        Fixpipe L0C->UB --FIX_MTE3--> UB->L1 --MTE3_MTE1--> L1->UB --MTE1_V--> Vector
//   3) WholeReduceMax/Sum 的 dstRepStride=0 分支有缺陷（所有 repeat 归约到同一位置）；
//      用 dstRepStride=1 得到连续的 [BLK_] 行结果。
//   4) Brcb 的源索引是 src[8i+j]（BRC 标量广播），无法直接把 [BLK_] 行向量铺成行；
//      行广播改用 V_S 同步后的标量读 + Duplicate。
//   5) keep 块表行长度 nBlk 可能小于 16（不足 32B），不能用 DataCopy，改用标量读。
//   6) ★Mmad 与 MTE1 之间没有数据依赖：Mmad 读 L0B 的同时，下一拍的 LoadBV 可能
//      已把 V 写进 L0B，长循环下会偶发脏读（表现为 NaN 且每次位置不同）。
//      必须用 M_MTE1 事件显式串行「Mmad 读完 L0A/L0B」与「MTE1 覆写 L0A/L0B」。
//   7) ★跨 tile 的 WAR：sNzBuf 既是「上一 tile 输出 DataCopy（MTE3 读）」的来源，
//      又是「本 tile 对角块 mask 拷贝（MTE2 写）」的目标。MTE3_V 只让 V 等 MTE3，
//      不会让 MTE2 等 MTE3，故必须在对角块 mask 拷贝前显式 MTE3_MTE2 同步；否则
//      当上一 tile 恰为某头最后一个 q-block（其后紧跟下一头 i=0，mask 在首迭代就写）
//      时，mask 会覆盖尚未读走的输出缓冲（输出变成 fp32 的 -3e38，按 fp16 读出即
//      「隔列 0/NaN」，且每次位置随机）。
//
// 事件 id 分配：310B 的事件资源按 (src,dst) 流水对独立分配，故不同流水对可复用
// 同一 id；这里按「源流水」分组，避免同一条流水内部抢占。
//
// 语义：每个 AI Core 领取若干 (h,i) tile-row，按 keep[h,i,:] 逐块索引 K/V，
// 跳过未选块，在线 softmax，对角块施加块内因果掩码。

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t BLK_ = 128;                        // KV 块 / query 块
constexpr uint32_t HD = 128;                          // head dim
constexpr uint32_t NELEM = BLK_ * HD;                 // 16384
constexpr uint32_t FRAC = 16;
constexpr uint32_t FRAC_ELEMS = FRAC * FRAC;         // 256
constexpr uint32_t NFRAC = BLK_ / FRAC;               // 8
constexpr uint32_t NPLANE = NFRAC * FRAC_ELEMS;      // 2048，NZ 一个 n1 平面
constexpr uint32_t RSTRIDE = HD * sizeof(float) / 32;  // 16，行步长（32B block 数）
constexpr float NEG_BIG = -3.0e38f;

constexpr event_t EV_MTE2 = EVENT_ID0;   // MTE2 -> MTE1 / V
constexpr event_t EV_MTE1 = EVENT_ID1;   // MTE1 -> M / V / MTE3 / MTE2
constexpr event_t EV_M = EVENT_ID2;      // M    -> FIX / MTE1
constexpr event_t EV_FIX = EVENT_ID3;    // FIX  -> M / MTE3
constexpr event_t EV_MTE3 = EVENT_ID4;   // MTE3 -> MTE1 / V
constexpr event_t EV_V = EVENT_ID5;      // V    -> MTE3
constexpr event_t EV_VS = EVENT_ID6;     // V    -> S
constexpr event_t EV_SV = EVENT_ID7;     // S    -> V

template <HardEvent E>
__aicore__ inline void SyncEv(event_t id)
{
    SetFlag<E>(id);
    WaitFlag<E>(id);
}
}  // namespace

class KernelSparseFlashAttention {
public:
    __aicore__ inline KernelSparseFlashAttention() {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR keep, GM_ADDR mask,
                                GM_ADDR cfg, GM_ADDR out, const SparseFlashAttentionTilingData* td)
    {
        hq_ = td->hq;
        hkv_ = td->hkv;
        seqLen_ = td->seqLen;
        dim_ = td->headDim;
        nBlk_ = td->nBlk;
        nQblk_ = td->nQblk;
        group_ = td->groupSize;
        scale_ = td->scale;

        qGm_.SetGlobalBuffer((__gm__ half*)q, (uint64_t)hq_ * seqLen_ * dim_);
        kGm_.SetGlobalBuffer((__gm__ half*)k, (uint64_t)hkv_ * seqLen_ * dim_);
        vGm_.SetGlobalBuffer((__gm__ half*)v, (uint64_t)hkv_ * seqLen_ * dim_);
        keepGm_.SetGlobalBuffer((__gm__ half*)keep, (uint64_t)hq_ * nQblk_ * nBlk_);
        maskGm_.SetGlobalBuffer((__gm__ float*)mask, (uint64_t)BLK_ * HD);
        outGm_.SetGlobalBuffer((__gm__ half*)out, (uint64_t)hq_ * seqLen_ * dim_);
        cfgGm_.SetGlobalBuffer((__gm__ int32_t*)cfg, 1);

        pipe_.InitBuffer(qL1_, NELEM * sizeof(half));
        pipe_.InitBuffer(kL1_, 2 * NELEM * sizeof(half));   // K 双缓冲（[0]/[1] 各 NELEM）
        pipe_.InitBuffer(vL1_, 2 * NELEM * sizeof(half));   // V 双缓冲（[0]/[1] 各 NELEM）
        pipe_.InitBuffer(pL1_, NELEM * sizeof(half));
        pipe_.InitBuffer(bounceL1_, NELEM * sizeof(float));   // L0C->UB 的片上回弹缓冲

        pipe_.InitBuffer(l0a_, 2 * NELEM * sizeof(half));     // [0]=Q 常驻，[1]=P
        pipe_.InitBuffer(l0b_, NELEM * sizeof(half));
        pipe_.InitBuffer(l0c_, NELEM * sizeof(float));

        pipe_.InitBuffer(sNzBuf_, NELEM * sizeof(float));     // rep / p16 别名
        pipe_.InitBuffer(sNdBuf_, NELEM * sizeof(float));     // S / PV
        pipe_.InitBuffer(accBuf_, NELEM * sizeof(float));
        pipe_.InitBuffer(mBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(alphaBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(lBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(rmBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(rm2Buf_, 1024 * sizeof(float));
        pipe_.InitBuffer(smBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(keepBuf_, 1024 * sizeof(half));
        pipe_.InitBuffer(tmp8Buf_, BLK_ * 8 * sizeof(float));   // 行广播中间量 [BLK_][8]（4KB）
    }

    __aicore__ inline void Process()
    {
        int32_t cfg = cfgGm_.GetValue(0);

        uint32_t total = hq_ * nQblk_;
        uint32_t coreNum = GetBlockNum();
        if (coreNum == 0) {
            coreNum = 1;
        }
        uint32_t per = (total + coreNum - 1) / coreNum;
        uint32_t t0 = GetBlockIdx() * per;
        uint32_t t1 = t0 + per;
        if (t0 > total) {
            t0 = total;
        }
        if (t1 > total) {
            t1 = total;
        }
        for (uint32_t t = t0; t < t1; ++t) {
            Tile(t / nQblk_, t % nQblk_, cfg);
        }
    }

private:
    __aicore__ inline bool Used(uint32_t j, uint32_t i, int32_t cfg, const LocalTensor<half>& kr)
    {
        if (cfg == 0) {
            return ((float)kr.GetValue(j) > 0.5f) && (j <= i);
        }
        if (cfg == 1) {
            return (j <= i);
        }
        return true;
    }

    __aicore__ inline int32_t FirstUsed(uint32_t i, int32_t cfg, const LocalTensor<half>& kr)
    {
        for (uint32_t t = 0; t < nBlk_; ++t) {
            if (Used(t, i, cfg, kr)) {
                return (int32_t)t;
            }
        }
        return -1;
    }

    __aicore__ inline void Tile(uint32_t h, uint32_t i, int32_t cfg)
    {
        LocalTensor<float> sNd = sNdBuf_.Get<float>();
        LocalTensor<float> acc = accBuf_.Get<float>();
        LocalTensor<half> p16 = sNzBuf_.Get<half>();          // 别名 sNzBuf 前 32KB
        LocalTensor<half> pNz = sNzBuf_.Get<half>()[NELEM];   // 别名 sNzBuf 后 32KB
        LocalTensor<float> rep = sNzBuf_.Get<float>();        // 行广播缓冲，别名 sNzBuf
        LocalTensor<float> bounce = bounceL1_.Get<float>();
        LocalTensor<half> l0aQ = l0a_.Get<half>();
        LocalTensor<half> l0aP = l0a_.Get<half>()[NELEM];
        LocalTensor<half> l0b = l0b_.Get<half>();
        LocalTensor<half> kL = kL1_.Get<half>();   // [cur*NELEM] 取第 cur 块
        LocalTensor<half> vL = vL1_.Get<half>();
        LocalTensor<float> m = mBuf_.Get<float>();
        LocalTensor<float> alpha = alphaBuf_.Get<float>();
        LocalTensor<float> l = lBuf_.Get<float>();
        LocalTensor<float> rm = rmBuf_.Get<float>();
        LocalTensor<float> rm2 = rm2Buf_.Get<float>();
        LocalTensor<float> sm = smBuf_.Get<float>();
        LocalTensor<half> kr = keepBuf_.Get<half>();

        Duplicate(acc, 0.0f, (int32_t)NELEM);
        Duplicate(m, NEG_BIG, (int32_t)BLK_);
        Duplicate(l, 0.0f, (int32_t)BLK_);

        uint64_t rowOff = ((uint64_t)h * seqLen_ + (uint64_t)i * BLK_) * HD;
        uint64_t kvBase = (uint64_t)(h / group_) * seqLen_ * HD;
        uint64_t keepOff = ((uint64_t)h * nQblk_ + i) * nBlk_;
        // keep 行长度可能 < 16 half（不足 32B），用标量读避免非法 DataCopy
        for (uint32_t j = 0; j < nBlk_; ++j) {
            kr.SetValue(j, keepGm_.GetValue(keepOff + j));
        }

        int32_t j0 = FirstUsed(i, cfg, kr);
        if (j0 < 0) {
            return;
        }

        // Q -> L1 -> L0A（常驻）
        // 跨 tile WAR（qL1）：上一 tile 的 LoadA 可能还在读 qL1，先让 MTE2 等 MTE1。
        SyncEv<HardEvent::MTE1_MTE2>(EV_MTE1);
        LoadL1Into(qL1_.Get<half>(), qGm_[rowOff]);
        SyncEv<HardEvent::MTE2_MTE1>(EV_MTE2);
        LoadA(l0aQ, qL1_.Get<half>());
        SyncEv<HardEvent::MTE1_M>(EV_MTE1);

        // [E2-2] 双缓冲 K/V 跨迭代预取：计算第 j 块时，MTE2 已把下一块 jn 预取到
        // buf[cur^1]，使 GM->L1 与 Vector/Cube 重叠。SetFlag/WaitFlag 分离实现
        // 「本拍发起、下拍消费」的异步预取；首块在循环前预取。
        int32_t jn = -1;
        for (uint32_t t = (uint32_t)j0 + 1; t < nBlk_; ++t) {
            if (Used(t, i, cfg, kr)) { jn = (int32_t)t; break; }
        }

        uint32_t cur = 0;
        SyncEv<HardEvent::MTE1_MTE2>(EV_MTE1);           // WAR：MTE2 等 MTE1 读完该缓冲
        LoadL1Into(kL[0], kGm_[kvBase + (uint64_t)j0 * BLK_ * HD]);
        LoadL1Into(vL[0], vGm_[kvBase + (uint64_t)j0 * BLK_ * HD]);
        SetFlag<HardEvent::MTE2_MTE1>(EV_MTE2);           // 首块预取完成信号

        uint32_t j = (uint32_t)j0;
        while (true) {
            WaitFlag<HardEvent::MTE2_MTE1>(EV_MTE2);      // 本块就位
            LocalTensor<half> kCur = kL[(int32_t)(cur * NELEM)];
            LocalTensor<half> vCur = vL[(int32_t)(cur * NELEM)];

            // 预取下一块 -> buf[cur^1]（WAR：MTE2 等上一拍 MTE1 读完该缓冲）
            if (jn >= 0) {
                SyncEv<HardEvent::MTE1_MTE2>(EV_MTE1);
                LoadL1Into(kL[(int32_t)((cur ^ 1) * NELEM)], kGm_[kvBase + (uint64_t)jn * BLK_ * HD]);
                LoadL1Into(vL[(int32_t)((cur ^ 1) * NELEM)], vGm_[kvBase + (uint64_t)jn * BLK_ * HD]);
                SetFlag<HardEvent::MTE2_MTE1>(EV_MTE2);
            }

            // ★ sNd WAR：本拍 Fixpipe（写 sNd）必须等上一拍 Add(acc,acc,sNd) 完成。
            //   310B 无 V_FIX，用「MTE1 等 V」把 LoadBK→Mmad→Fixpipe 链挂到上一拍 V 之后。
            SyncEv<HardEvent::V_MTE1>(EV_V);

            // ---- K_j -> L0B，S = Q @ K_j^T
            LoadBK(l0b, kCur);
            SyncEv<HardEvent::MTE1_M>(EV_MTE1);
            MmadToL0c(l0aQ, l0b);
            SyncEv<HardEvent::M_FIX>(EV_M);
            L0cToUbSynced(sNd, bounce);                  // 末尾已补 FIX_M
            SyncEv<HardEvent::M_MTE1>(EV_M);             // Mmad 已消费 L0A/L0B

            // ---- V_j -> L0B（Mmad 已消费 K，L0B 可覆写）
            LoadBV(l0b, vCur);
            SyncEv<HardEvent::MTE1_M>(EV_MTE1);

            // ---- softmax(S)
            if (cfg != 2 && j == i) {
                DataCopyParams mp;
                mp.blockCount = 1;
                mp.blockLen = (uint16_t)(NELEM * sizeof(float) / 32);
                mp.srcStride = 0;
                mp.dstStride = 0;
                // ★ WAR：sNzBuf 同时被「上一 tile 的输出 DataCopy（MTE3 读）」和
                //   「本 tile 的 mask 拷贝（MTE2 写）」使用。310B 上 MTE3_V 只让 V 等
                //   MTE3，不会让 MTE2 等 MTE3；若不在此处显式让 MTE2 等 MTE3，则当上一
                //   tile 的最后一个 q-block（其后紧跟下一头的 i=0，mask 在首迭代就写）
                //   时，mask 会覆盖还没读走的输出缓冲，表现为输出变成 mask（fp32 的
                //   -3e38 被当 fp16 读出，即「隔列 0/NaN」）。
                SyncEv<HardEvent::MTE3_MTE2>(EV_MTE3);   // MTE2 等上一拍 MTE3 读完 sNzBuf
                DataCopy(rep, maskGm_, mp);              // mask -> sNzBuf（float）
                SyncEv<HardEvent::MTE2_V>(EV_MTE2);
                Add(sNd, sNd, rep, (int32_t)NELEM);
            }
            Muls(sNd, sNd, scale_, (int32_t)NELEM);

            // 行内 running max
            WholeReduceMax(rm, sNd, 64, BLK_, 1, 1, RSTRIDE);
            WholeReduceMax(rm2, sNd[64], 64, BLK_, 1, 1, RSTRIDE);
            Max(rm, rm, rm2, (int32_t)BLK_);
            Max(rm, m, rm, (int32_t)BLK_);               // rm = m_new
            Sub(alpha, m, rm, (int32_t)BLK_);            // alpha = m_old - m_new
            Adds(m, rm, 0.0f, (int32_t)BLK_);            // m = m_new
            Exp(alpha, alpha, (int32_t)BLK_);

            // P = exp(S - m_new)
            BcastRows(rep, rm);
            Sub(sNd, sNd, rep, (int32_t)NELEM);
            Exp(sNd, sNd, (int32_t)NELEM);

            // l = l * alpha + rowsum(P)
            WholeReduceSum(sm, sNd, 64, BLK_, 1, 1, RSTRIDE);
            WholeReduceSum(rm2, sNd[64], 64, BLK_, 1, 1, RSTRIDE);
            Add(sm, sm, rm2, (int32_t)BLK_);
            Mul(l, l, alpha, (int32_t)BLK_);
            Add(l, l, sm, (int32_t)BLK_);

            // ---- P -> fp16 -> NZ -> L1
            Cast(p16, sNd, RoundMode::CAST_NONE, (int32_t)NELEM);
            NdToNz(pNz, p16);                            // UB->UB（PIPE_V）
            SyncEv<HardEvent::V_MTE3>(EV_V);             // sNzBuf 写完
            SyncEv<HardEvent::MTE1_MTE3>(EV_MTE1);       // 上一拍 LoadA 已读完 pL1
            UbToL1(pL1_.Get<half>(), pNz);               // UB->L1（MTE3）
            SyncEv<HardEvent::MTE3_V>(EV_MTE3);          // V 等 UbToL1 读完 pNz（后续复用 sNzBuf）
            SyncEv<HardEvent::MTE3_MTE1>(EV_MTE3);

            // ---- P -> L0A[1]
            LoadA(l0aP, pL1_.Get<half>());
            SyncEv<HardEvent::MTE1_M>(EV_MTE1);

            // ---- acc = acc * alpha + P @ V
            MmadToL0c(l0aP, l0b);
            SyncEv<HardEvent::M_FIX>(EV_M);
            // Fixpipe + L1 回弹拆两段，中间插入 acc*=alpha（与回弹重叠，互不依赖 sNd）。
            SyncEv<HardEvent::MTE1_MTE3>(EV_MTE1);       // 上一拍回弹读已完成
            L0cToNd(sNd);                                // FIX：L0C -> UB
            SyncEv<HardEvent::FIX_MTE3>(EV_FIX);
            DataCopyParams bp;
            bp.blockCount = 1;
            bp.blockLen = (uint16_t)(NELEM * sizeof(float) / 32);
            bp.srcStride = 0;
            bp.dstStride = 0;
            DataCopy(bounce, sNd, bp);                   // MTE3：UB -> L1
            BcastRows(rep, alpha);                       // ★ 回弹间隙：acc*=alpha
            Mul(acc, acc, rep, (int32_t)NELEM);
            SyncEv<HardEvent::MTE3_MTE1>(EV_MTE3);
            DataCopy(sNd, bounce, bp);                   // MTE1：L1 -> UB
            SyncEv<HardEvent::MTE1_V>(EV_MTE1);          // Vector 可安全读取 sNd
            SyncEv<HardEvent::FIX_M>(EV_FIX);            // L0C 可被下次 Mmad 覆写
            SyncEv<HardEvent::M_MTE1>(EV_M);             // Mmad 已消费 L0A/L0B
            Add(acc, acc, sNd, (int32_t)NELEM);

            SyncEv<HardEvent::MTE3_V>(EV_MTE3);          // UbToL1 已读完 sNzBuf

            if (jn < 0) {
                break;
            }
            cur ^= 1;
            j = (uint32_t)jn;
            jn = -1;
            for (uint32_t t = j + 1; t < nBlk_; ++t) {
                if (Used(t, i, cfg, kr)) { jn = (int32_t)t; break; }
            }
        }

        // ---- out = acc / l
        BcastRows(rep, l);
        Div(acc, acc, rep, (int32_t)NELEM);
        Cast(p16, acc, RoundMode::CAST_NONE, (int32_t)NELEM);
        SyncEv<HardEvent::V_MTE3>(EV_V);
        DataCopy(outGm_[rowOff], p16, (int32_t)NELEM);
        SyncEv<HardEvent::MTE3_V>(EV_MTE3);
    }

    // L0C -> UB：Fixpipe，fp32 直出 ND [128][128]（NZ2ND 路径，已单独验证）
    __aicore__ inline void L0cToNd(const LocalTensor<float>& nd)
    {
        FixpipeParams<float> fp(
            (uint16_t)NFRAC,
            (uint16_t)(BLK_ * FRAC * sizeof(float) / 32),
            0, (uint32_t)BLK_);
        fp.nz2ndParams = { true, 1, 0, 0, (uint16_t)BLK_ };
        Fixpipe(nd, l0c_.Get<float>(), fp);
    }

    // L0C -> UB -> L1 -> UB：用 L1 回弹，把 Fixpipe 结果变成 PIPE_V 可安全读取的数据。
    // 310B 无 FIX_V 事件，这是唯一稳定的 L0C->Vector 通路。
    // 末尾补 FIX_M（L0C 可被下次 Mmad 覆写）。
    __aicore__ inline void L0cToUbSynced(const LocalTensor<float>& ub, const LocalTensor<float>& l1)
    {
        SyncEv<HardEvent::MTE1_MTE3>(EV_MTE1);        // 上一拍回弹读已完成
        L0cToNd(ub);                                  // FIX：L0C -> UB
        SyncEv<HardEvent::FIX_MTE3>(EV_FIX);
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = (uint16_t)(NELEM * sizeof(float) / 32);
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopy(l1, ub, cp);                         // MTE3：UB -> L1
        SyncEv<HardEvent::MTE3_MTE1>(EV_MTE3);
        DataCopy(ub, l1, cp);                         // MTE1：L1 -> UB
        SyncEv<HardEvent::MTE1_V>(EV_MTE1);           // Vector 可安全读取
        SyncEv<HardEvent::FIX_M>(EV_FIX);             // L0C 可被下次 Mmad 覆写
    }

    // 行广播：rep[r][c] = src[r]，r,c ∈ [0,BLK_)，全程 Vector 流水。
    // 旧实现用 128 次标量 GetValue + Duplicate（Scalar 流水 37.7% 的主要来源）+ V_S/S_V 同步；
    // 现改为：Brcb 把 src 铺成 [BLK_][8]（每行 8 个相同值），再用 BLK_/8 次 UB->UB DataCopy
    // 横向拼成 [BLK_][BLK_]。Brcb 与 DataCopy(UB->UB) 均在 PIPE_V，与前后向量运算同序，无需标量同步。
    __aicore__ inline void BcastRows(const LocalTensor<float>& rep, const LocalTensor<float>& src)
    {
        LocalTensor<float> t8 = tmp8Buf_.Get<float>();
        BrcbRepeatParams bp(1, 8);                      // dstBlkStride=1, dstRepStride=8 -> 连续 [BLK_][8]
        Brcb(t8, src, (uint8_t)(BLK_ / 8), bp);
        DataCopyParams cp((uint16_t)BLK_, 1, 0, (uint16_t)(BLK_ / 8 - 1));  // 每个 dst 行间隔 16 块
        for (uint32_t b = 0; b < BLK_ / 8; ++b) {
            DataCopy(rep[b * 8], t8, cp);
        }
    }

    // ND [m][n] -> NZ [n1][m][16]（fp16，8 次 4KB 拷贝）
    __aicore__ inline void NdToNz(const LocalTensor<half>& dst, const LocalTensor<half>& src)
    {
        DataCopyParams p;
        p.blockCount = BLK_;
        p.blockLen = 1;      // 16 half = 32B
        p.srcStride = 7;     // 每行 128 half = 8 block
        p.dstStride = 0;
        for (uint32_t n1 = 0; n1 < NFRAC; ++n1) {
            DataCopy(dst[n1 * NPLANE], src[n1 * FRAC], p);
        }
    }

    // GM(ND) -> L1(NZ)：结果为 [k1][row][16]
    __aicore__ inline void LoadL1Into(const LocalTensor<half>& dst, const GlobalTensor<half>& src)
    {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = (uint16_t)BLK_;
        p.dValue = (uint16_t)HD;
        p.srcNdMatrixStride = 0;
        p.srcDValue = (uint16_t)HD;
        p.dstNzC0Stride = (uint16_t)BLK_;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        DataCopy(dst, src, p);
    }

    // A: L1[k1][m][16] -> L0A[m1][k1]
    __aicore__ inline void LoadA(const LocalTensor<half>& dst, const LocalTensor<half>& src)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = (uint16_t)NFRAC;
        p.dstGap = 0;
        p.ifTranspose = false;
        p.sid = 0;
        p.addrMode = 0;
        for (uint32_t m1 = 0; m1 < NFRAC; ++m1) {
            LoadData(dst[m1 * NFRAC * FRAC_ELEMS], src[m1 * FRAC_ELEMS], p);
        }
    }

    // B（K，源 [N,K]）：L1[k1][n][16] -> L0B[k1][n1]
    __aicore__ inline void LoadBK(const LocalTensor<half>& b2, const LocalTensor<half>& src)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        p.sid = 0;
        p.addrMode = 0;
        for (uint32_t i = 0; i < NFRAC; ++i) {
            LoadData(b2[i * NPLANE], src[i * NPLANE], p);
        }
    }

    // B（V，源 [K,N]）：L1[n1][k][16] -> L0B[k1][n1]，fractal 内转置
    __aicore__ inline void LoadBV(const LocalTensor<half>& b2, const LocalTensor<half>& src)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = (uint16_t)NFRAC;
        p.dstGap = 0;
        p.ifTranspose = true;
        p.sid = 0;
        p.addrMode = 0;
        for (uint32_t k1 = 0; k1 < NFRAC; ++k1) {
            LoadData(b2[k1 * NFRAC * FRAC_ELEMS], src[k1 * FRAC_ELEMS], p);
        }
    }

    __aicore__ inline void MmadToL0c(const LocalTensor<half>& a, const LocalTensor<half>& b)
    {
        LocalTensor<float> c = l0c_.Get<float>();
        MmadParams mp;
        mp.m = (uint16_t)BLK_;
        mp.n = (uint16_t)BLK_;
        mp.k = (uint16_t)HD;
        mp.isBias = false;
        mp.cmatrixInitVal = true;
        mp.cmatrixSource = false;
        mp.unitFlag = 0;
        Mmad(c, a, b, mp);
    }

    // UB -> L1：线性块拷贝
    __aicore__ inline void UbToL1(const LocalTensor<half>& dst, const LocalTensor<half>& src)
    {
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = (uint16_t)(NELEM * sizeof(half) / 32);
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopy(dst, src, cp);
    }

    TPipe pipe_;
    TBuf<TPosition::A1> qL1_;
    TBuf<TPosition::A1> kL1_;
    TBuf<TPosition::A1> vL1_;
    TBuf<TPosition::A1> pL1_;
    TBuf<TPosition::A1> bounceL1_;
    TBuf<TPosition::A2> l0a_;
    TBuf<TPosition::B2> l0b_;
    TBuf<TPosition::CO1> l0c_;
    TBuf<TPosition::VECCALC> sNzBuf_;
    TBuf<TPosition::VECCALC> sNdBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> mBuf_;
    TBuf<TPosition::VECCALC> alphaBuf_;
    TBuf<TPosition::VECCALC> lBuf_;
    TBuf<TPosition::VECCALC> rmBuf_;
    TBuf<TPosition::VECCALC> rm2Buf_;
    TBuf<TPosition::VECCALC> smBuf_;
    TBuf<TPosition::VECCALC> keepBuf_;
    TBuf<TPosition::VECCALC> tmp8Buf_;

    GlobalTensor<half> qGm_;
    GlobalTensor<half> kGm_;
    GlobalTensor<half> vGm_;
    GlobalTensor<half> keepGm_;
    GlobalTensor<float> maskGm_;
    GlobalTensor<half> outGm_;
    GlobalTensor<int32_t> cfgGm_;

    uint32_t hq_{0}, hkv_{0}, seqLen_{0}, dim_{0}, nBlk_{0}, nQblk_{0}, group_{1};
    float scale_{0.0f};
};

extern "C" __global__ __aicore__ void sparse_flash_attention(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR keep,
                                                        GM_ADDR mask, GM_ADDR cfg, GM_ADDR out,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(td, tiling);
    KernelSparseFlashAttention op;
    op.Init(q, k, v, keep, mask, cfg, out, &td);
    op.Process();
}
