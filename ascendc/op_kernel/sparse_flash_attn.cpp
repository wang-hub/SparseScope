// P2.4 v2：块稀疏 FlashAttention（Ascend C，310P / dav_m200）
//
// 语义与 v1 完全一致（12_P2.1_选型定稿.md §7）：每个 AI Core 领取若干 (h,i) tile-row，
// 按 keep[h,i,:] 逐块索引 K/V，跳过未选块，在线 softmax，对角块施加块内因果掩码。
//
// v2 相对 v1 只改执行结构，不改数值路径：
//   1) K/V 在 L1 上各双缓冲，块内提前预取「下一块」的 K/V，让 GM->L1 与 Cube 重叠；
//   2) Q 常驻 L0A（独立缓冲），P 走第二个 L0A，去掉每块重复的 LoadA(Q)；
//   3) LoadBV 提到 S 的 Mmad 完成之后立刻发射，与 softmax 阶段重叠；
//   4) 逐块内的 PipeBarrier<PIPE_ALL> 全部换成 set_flag/wait_flag 精确同步，
//      不再每步清空整条流水（v1 每块约 22 次全流水 barrier）。
//
// 流水归属（cann-8.5.0 / dav_m200）：
//   GM->L1（Nd2Nz）、UB->L1、UB->GM   MTE3   ← Nd2Nz 在 v100/v200 上是向量指令模拟，由 MTE3 承载
//   L1->L0A/L0B                       MTE1
//   Mmad                              M
//   L0C->UB                           V      （pipe_t 注释：PIPE_V 含 L0C->UB write）
//   UB->UB                            归属不确定：dav_m200 的 DataCopyUB2UBIntf 被包在
//                                     #pragma begin_pipe(V) 里，但 GetQueEvt(UB,UB) 返回
//                                     MTE2_MTE3，两者矛盾。实测 PipeBarrier<PIPE_V> 挡不住
//                                     （表现为随机块错值），故一律用 V_MTE3 / MTE3_V 事件对：
//                                     若实际是 MTE3，事件对给出正确顺序；若实际是 V，
//                                     V 内本就保序，事件对退化为一次 MTE3 排空，无害。
//
// 同步约定（每个方向独占一个 event id，避免同 id 双向复用把待决计数吃掉）：
//   EV_KV    MTE3->MTE1  GM->L1 完成（K/V/Q 同一 flag 覆盖），跨迭代待决
//                        ★ dav_m200 上 Nd2Nz 的 GM->L1 是「向量指令模拟」，由 MTE3 承载
//                        （kernel_event.h GetQueEvt：2002 且 nd2nz 时返回 MTE3_MTE1），
//                        用 MTE2_MTE1 会立刻放行 MTE1，读到尚未落盘的 L1 数据。
//   EV_MTE1M MTE1->M     L0B（K 或 V）装载完成；K 的 flag 在 V 的 Set 之前已消费，可共用
//   EV_PLOAD MTE1->M     L0A[1]（P）装载完成（必须独立 id：V 的 flag 此时仍待决）
//   EV_M2V   M->V        Mmad 完成，L0C 可读（立即 Set+Wait）
//   EV_V2M   V->M        L0C 读完，下一次 Mmad 可覆写，跨迭代待决
//   EV_M2B   M->MTE1     Mmad 已消费 L0B，下一次 LoadBV/LoadBK 可覆写，跨迭代待决
//   EV_V2C   V->MTE3     向量结果可供 UbToL1 拷贝（立即 Set+Wait）
//
// 关键点：WaitFlag<M_V> 只把 V 队列挡在 Mmad 之后，标量不会被阻塞，所以
// 「Mmad 读完 L0B」必须另外用 M->MTE1 事件挡住 LoadBV（否则 MTE1 在 Cube 读
// L0B 期间覆写，会触发 AIC input error）。L0A[1] 的复用由 UbToL1 后的
// PipeBarrier<PIPE_ALL> 覆盖（它会把 M 流水排空）。
// UB->UB 拷贝前后一律用 PipeBarrier<PIPE_ALL>：PipeBarrier<PIPE_V> 无法保证
// UB->UB 已完成，会让 Cast/L0cToUb 在 rep(=sNz 别名) 仍被拷贝读取时覆写它。

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t BLK = 128;                        // KV 块 / query 块
constexpr uint32_t HD = 128;                         // head dim
constexpr uint32_t NELEM = BLK * HD;                 // 16384
constexpr uint32_t FRAC = 16;
constexpr uint32_t FRAC_ELEMS = FRAC * FRAC;         // 256
constexpr uint32_t NFRAC = BLK / FRAC;               // 8
constexpr uint32_t NPLANE = NFRAC * FRAC_ELEMS;      // 2048，NZ 一个 n1 平面
constexpr uint32_t RSTRIDE = HD * sizeof(float) / 32;  // 16，行步长（32B block 数）
constexpr float NEG_BIG = -3.0e38f;

constexpr event_t EV_KV = EVENT_ID0;     // MTE3->MTE1（Nd2Nz 在 2002 上由 MTE3 承载）
constexpr event_t EV_MTE1M = EVENT_ID1;  // MTE1->M（K/V 共用）
constexpr event_t EV_PLOAD = EVENT_ID2;  // MTE1->M（P）
constexpr event_t EV_M2V = EVENT_ID3;    // M->V
constexpr event_t EV_V2M = EVENT_ID4;    // V->M
constexpr event_t EV_M2B = EVENT_ID5;    // M->MTE1（L0B 可覆写）
constexpr event_t EV_V2C = EVENT_ID6;    // V->MTE3（立即 Set+Wait，UB->UB / UB->L1 前后）
constexpr event_t EV_C2V = EVENT_ID7;    // MTE3->V（立即 Set+Wait，UB->UB 之后）
}  // namespace

class KernelSparseFlashAttn {
public:
    __aicore__ inline KernelSparseFlashAttn() {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR keep, GM_ADDR mask,
                                GM_ADDR cfg, GM_ADDR out, const SparseFlashAttnTilingData* td)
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
        maskGm_.SetGlobalBuffer((__gm__ float*)mask, (uint64_t)BLK * HD);
        outGm_.SetGlobalBuffer((__gm__ half*)out, (uint64_t)hq_ * seqLen_ * dim_);
        cfgGm_.SetGlobalBuffer((__gm__ int32_t*)cfg, 1);

        pipe_.InitBuffer(qL1_, NELEM * sizeof(half));
        pipe_.InitBuffer(kL1_, 2 * NELEM * sizeof(half));   // ping-pong
        pipe_.InitBuffer(vL1_, 2 * NELEM * sizeof(half));   // ping-pong
        pipe_.InitBuffer(pL1_, NELEM * sizeof(half));

        pipe_.InitBuffer(l0a_, 2 * NELEM * sizeof(half));   // [0]=Q 常驻，[1]=P
        pipe_.InitBuffer(l0b_, NELEM * sizeof(half));
        pipe_.InitBuffer(l0c_, NELEM * sizeof(float));

        pipe_.InitBuffer(sNzBuf_, NELEM * sizeof(float));
        pipe_.InitBuffer(sNdBuf_, NELEM * sizeof(float));
        pipe_.InitBuffer(accBuf_, NELEM * sizeof(float));
        pipe_.InitBuffer(dmBuf_, NPLANE * sizeof(float));
        pipe_.InitBuffer(mBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(alphaBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(lBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(rmBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(rm2Buf_, 1024 * sizeof(float));
        pipe_.InitBuffer(smBuf_, 1024 * sizeof(float));
        pipe_.InitBuffer(keepBuf_, 1024 * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        int32_t cfg = cfgGm_.GetValue(0);
        LoadDiagMask();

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
    __aicore__ inline void LoadDiagMask()
    {
        LocalTensor<float> dm = dmBuf_.Get<float>();
        DataCopyParams p;
        p.blockCount = FRAC;
        p.blockLen = 2;      // 16 float = 64B
        p.srcStride = 14;    // (128-16) float = 448B
        p.dstStride = 0;
        for (uint32_t f = 0; f < NFRAC; ++f) {
            DataCopy(dm[f * FRAC_ELEMS], maskGm_[(uint64_t)f * FRAC * BLK + f * FRAC], p);
        }
        PipeBarrier<PIPE_ALL>();   // 每 Process 仅一次，用全屏障规避 MTE2->V 事件对
    }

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

    __aicore__ inline int32_t NextUsed(uint32_t j, uint32_t i, int32_t cfg, const LocalTensor<half>& kr)
    {
        for (uint32_t t = j + 1; t < nBlk_; ++t) {
            if (Used(t, i, cfg, kr)) {
                return (int32_t)t;
            }
        }
        return -1;
    }

    __aicore__ inline void Tile(uint32_t h, uint32_t i, int32_t cfg)
    {
        LocalTensor<float> sNz = sNzBuf_.Get<float>();
        LocalTensor<float> sNd = sNdBuf_.Get<float>();
        LocalTensor<float> acc = accBuf_.Get<float>();
        LocalTensor<half> p16 = sNzBuf_.Get<half>();          // 别名 sNz 前 32KB
        LocalTensor<half> pNz = sNzBuf_.Get<half>()[NELEM];   // 别名 sNz 后 32KB
        LocalTensor<float> rep = sNzBuf_.Get<float>();        // 行广播缓冲，别名 sNz
        LocalTensor<half> l0aQ = l0a_.Get<half>();
        LocalTensor<half> l0aP = l0a_.Get<half>()[NELEM];
        LocalTensor<float> m = mBuf_.Get<float>();
        LocalTensor<float> alpha = alphaBuf_.Get<float>();
        LocalTensor<float> l = lBuf_.Get<float>();
        LocalTensor<float> rm = rmBuf_.Get<float>();
        LocalTensor<float> rm2 = rm2Buf_.Get<float>();
        LocalTensor<float> sm = smBuf_.Get<float>();
        LocalTensor<half> kr = keepBuf_.Get<half>();

        Duplicate(acc, 0.0f, (int32_t)NELEM);
        Duplicate(m, NEG_BIG, 1024);
        Duplicate(l, 0.0f, 1024);

        uint64_t rowOff = ((uint64_t)h * seqLen_ + (uint64_t)i * BLK) * HD;
        uint64_t kvBase = (uint64_t)(h / group_) * seqLen_ * HD;
        uint64_t keepOff = ((uint64_t)h * nQblk_ + i) * nBlk_;
        DataCopy(kr, keepGm_[keepOff], (int32_t)nBlk_);
        PipeBarrier<PIPE_ALL>();   // 每 tile 一次：保证标量能读到 keep 行

        int32_t j0 = FirstUsed(i, cfg, kr);
        if (j0 < 0) {
            return;
        }
        // 首块 K/V 预取 + Q 装载同为 MTE2，一次 flag 覆盖
        PrefetchKV(kvBase, (uint32_t)j0, 0);
        LoadL1Into(qL1_.Get<half>(), qGm_[rowOff]);
        SetFlag<HardEvent::MTE3_MTE1>(EV_KV);

        bool qLoaded = false;
        bool l0cFree = true;   // L0C 是否可被下一次 Mmad 覆写
        bool bBusy = false;    // L0B 是否还欠一次 M->MTE1
        uint32_t cur = 0;
        for (uint32_t j = 0; j < nBlk_; ++j) {
            if (!Used(j, i, cfg, kr)) {
                continue;
            }
            int32_t jn = NextUsed(j, i, cfg, kr);
            uint32_t nxt = 1 - cur;

            WaitFlag<HardEvent::MTE3_MTE1>(EV_KV);          // K_j/V_j（首轮含 Q）落地 L1
            if (!qLoaded) {
                LoadA(l0aQ, qL1_.Get<half>());
                qLoaded = true;
            }
            // 上一块 P@V 的 Mmad 仍可能占用 L0B，必须先等它读完
            if (bBusy) {
                WaitFlag<HardEvent::M_MTE1>(EV_M2B);
                bBusy = false;
            }
            // K_j -> L0B；随后立刻预取下一块，MTE2 与 Cube/Vector 重叠
            LoadBK(kL1_.Get<half>()[cur * NELEM]);
            SetFlag<HardEvent::MTE1_M>(EV_MTE1M);           // 覆盖 Q（首轮）+ K
            if (jn >= 0) {
                PrefetchKV(kvBase, (uint32_t)jn, nxt);
                SetFlag<HardEvent::MTE3_MTE1>(EV_KV);
            }

            // ---- S = Q @ K_j^T
            WaitFlag<HardEvent::MTE1_M>(EV_MTE1M);
            if (!l0cFree) {
                WaitFlag<HardEvent::V_M>(EV_V2M);
            }
            MmadToL0c(l0aQ, l0b_.Get<half>());
            SetFlag<HardEvent::M_V>(EV_M2V);
            SetFlag<HardEvent::M_MTE1>(EV_M2B);             // Mmad 已消费 L0B
            bBusy = true;
            WaitFlag<HardEvent::M_V>(EV_M2V);
            L0cToUb(sNz);                                   // V 流水
            SetFlag<HardEvent::V_M>(EV_V2M);                // L0C 已读出
            l0cFree = false;
            // L0B 空出后再装 V_j，与 softmax 重叠
            WaitFlag<HardEvent::M_MTE1>(EV_M2B);
            bBusy = false;
            LoadBV(vL1_.Get<half>()[cur * NELEM]);
            SetFlag<HardEvent::MTE1_M>(EV_MTE1M);

            if (cfg != 2 && j == i) {
                ApplyDiagMask(sNz);
            }
            SyncVToMte3();                    // V -> UB->UB（NzToNd 读 sNz）
            NzToNd(sNd, sNz);
            SyncMte3ToV();                    // UB->UB -> V（Muls 读 sNd）
            Muls(sNd, sNd, scale_, (int32_t)NELEM);

            // ---- 行内 running max
            WholeReduceMax(rm, sNd, 64, BLK, 4, 1, RSTRIDE);
            WholeReduceMax(rm2, sNd[64], 64, BLK, 4, 1, RSTRIDE);
            PipeBarrier<PIPE_V>();
            Max(rm, rm, rm2, 1024);
            Max(rm, m, rm, 1024);              // rm = m_new
            Sub(alpha, m, rm, 1024);
            Adds(m, rm, 0.0f, 1024);           // m = m_new
            PipeBarrier<PIPE_V>();
            Exp(alpha, alpha, 1024);
            PipeBarrier<PIPE_V>();

            // ---- P = exp(S - m_new)
            BcastRows(rep, rm);
            Sub(sNd, sNd, rep, (int32_t)NELEM);
            Exp(sNd, sNd, (int32_t)NELEM);
            PipeBarrier<PIPE_V>();

            // ---- l = l * alpha + rowsum(P)
            WholeReduceSum(sm, sNd, 64, BLK, 8, 1, RSTRIDE);
            WholeReduceSum(rm2, sNd[64], 64, BLK, 8, 1, RSTRIDE);
            PipeBarrier<PIPE_V>();
            Add(sm, sm, rm2, 1024);
            Mul(l, l, alpha, 1024);
            Add(l, l, sm, 1024);
            PipeBarrier<PIPE_V>();

            // ---- P -> fp16 -> NZ -> L1 -> L0A
            Cast(p16, sNd, RoundMode::CAST_NONE, (int32_t)NELEM);
            SyncVToMte3();                       // V -> UB->UB（NdToNz 读 p16）
            NdToNz(pNz, p16);
            SyncVToMte3();                       // NdToNz -> UbToL1(MTE3)
            UbToL1(pL1_.Get<half>(), pNz);       // MTE3
            // 一次性闭合 MTE3->MTE1（LoadA(P) 可读 L1）、MTE3->V（sNz 别名可覆写）
            // 以及 MTE1->MTE2 的 L1 双缓冲回向；同时把 M 流水排空，L0A[1] 可覆写。
            PipeBarrier<PIPE_ALL>();
            LoadA(l0aP, pL1_.Get<half>());
            SetFlag<HardEvent::MTE1_M>(EV_PLOAD);

            // ---- acc = acc * alpha + P @ V
            WaitFlag<HardEvent::MTE1_M>(EV_MTE1M);          // V_j 已进 L0B
            WaitFlag<HardEvent::MTE1_M>(EV_PLOAD);          // P 已进 L0A[1]
            if (!l0cFree) {
                WaitFlag<HardEvent::V_M>(EV_V2M);
            }
            MmadToL0c(l0aP, l0b_.Get<half>());
            SetFlag<HardEvent::M_V>(EV_M2V);
            SetFlag<HardEvent::M_MTE1>(EV_M2B);             // Mmad 已消费 L0B
            bBusy = true;
            WaitFlag<HardEvent::M_V>(EV_M2V);
            L0cToUb(sNz);
            SetFlag<HardEvent::V_M>(EV_V2M);
            l0cFree = false;
            SyncVToMte3();                    // V -> UB->UB（NzToNd 读 sNz）
            NzToNd(sNd, sNz);
            SyncMte3ToV();                    // UB->UB -> V（BcastRows 覆写 sNz 别名）
            BcastRows(rep, alpha);
            Mul(acc, acc, rep, (int32_t)NELEM);
            Add(acc, acc, sNd, (int32_t)NELEM);
            PipeBarrier<PIPE_V>();

            cur = nxt;
        }

        // 收尾：闭合跨 tile 会残留的标志，避免下一 tile 重复 Set 造成计数错乱
        if (bBusy) {
            WaitFlag<HardEvent::M_MTE1>(EV_M2B);
            bBusy = false;
        }
        if (!l0cFree) {
            WaitFlag<HardEvent::V_M>(EV_V2M);
            l0cFree = true;
        }

        // ---- out = acc / l
        BcastRows(rep, l);
        Div(acc, acc, rep, (int32_t)NELEM);
        Cast(p16, acc, RoundMode::CAST_NONE, (int32_t)NELEM);
        PipeBarrier<PIPE_ALL>();                            // V -> MTE3（每 tile 一次）
        DataCopy(outGm_[rowOff], p16, (int32_t)NELEM);
        PipeBarrier<PIPE_ALL>();                            // MTE3 -> V：p16 别名 sNz，下一 tile 会覆写
    }

    // V -> MTE3：向量结果交给 UB->UB / UB->L1 拷贝
    __aicore__ inline void SyncVToMte3()
    {
        SetFlag<HardEvent::V_MTE3>(EV_V2C);
        WaitFlag<HardEvent::V_MTE3>(EV_V2C);
    }

    // MTE3 -> V：UB->UB 拷贝完成，向量可读写其目标
    __aicore__ inline void SyncMte3ToV()
    {
        SetFlag<HardEvent::MTE3_V>(EV_C2V);
        WaitFlag<HardEvent::MTE3_V>(EV_C2V);
    }

    // ---- 行广播：把「1 值/32B block」布局的行向量铺成完整 [128][128] ----
    // 块内 8 lane 的复制只能用 Brcb（vbrcb）：dav_m200 上它是按 repeat 循环的
    // vadds + v4dtrans + 2 个 PipeBarrier，128 repeat 共 512 条指令 / 256 个屏障，
    // 是本 kernel 逐块开销的最大单项。
    // 纯 DataCopy 方案不可行：块级拷贝只能整块搬运，src 块的 7 个填充 lane 是 0，
    // 铺开后表现为每行只有列号 8 的倍数正确、其余位置除零成 inf。
    __aicore__ inline void BcastRows(const LocalTensor<float>& rep, const LocalTensor<float>& src)
    {
        Brcb(rep, src, (uint8_t)BLK, BrcbRepeatParams(1, 16));   // 每行前 8 个 block，块内同值
        SyncVToMte3();                    // V -> MTE3（Brcb 写 rep，块级拷贝读 rep）

        DataCopyParams p;
        p.blockCount = (uint16_t)BLK;
        p.blockLen = 1;
        p.srcStride = 15;
        p.dstStride = 15;
        for (uint32_t k = 1; k < 16; ++k) {
            DataCopy(rep[k * 8], rep, p);   // 第 0 块铺满本行其余 15 块
        }
        SyncMte3ToV();                    // MTE3 -> V（调用方读 rep）
    }

    // L0C -> UB：BLOCK_MODE_MATRIX，输出 NZ（n1 主序）
    __aicore__ inline void L0cToUb(const LocalTensor<float>& ub)
    {
        LocalTensor<float> c = l0c_.Get<float>();
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = (uint16_t)(NELEM * sizeof(float) / 1024);
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopyEnhancedParams ep;
        ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(ub, c, cp, ep);
    }

    // NZ [n1][m1][16][16] -> ND [m][n]（fp32，8 次 8KB 拷贝）
    __aicore__ inline void NzToNd(const LocalTensor<float>& dst, const LocalTensor<float>& src)
    {
        DataCopyParams p;
        p.blockCount = BLK;
        p.blockLen = 2;      // 16 float = 64B
        p.srcStride = 0;
        p.dstStride = 14;    // 每行 128 float = 16 block，本块占 2 block
        for (uint32_t n1 = 0; n1 < NFRAC; ++n1) {
            DataCopy(dst[n1 * FRAC], src[n1 * NPLANE], p);
        }
    }

    // ND [m][n] -> NZ [n1][m][16]（fp16，8 次 4KB 拷贝）
    __aicore__ inline void NdToNz(const LocalTensor<half>& dst, const LocalTensor<half>& src)
    {
        DataCopyParams p;
        p.blockCount = BLK;
        p.blockLen = 1;      // 16 half = 32B
        p.srcStride = 7;     // 每行 128 half = 8 block
        p.dstStride = 0;
        for (uint32_t n1 = 0; n1 < NFRAC; ++n1) {
            DataCopy(dst[n1 * NPLANE], src[n1 * FRAC], p);
        }
    }

    // 对角块掩码：n1>m1 的整段置 NEG_BIG，n1==m1 的 8 个 fractal 加掩码
    __aicore__ inline void ApplyDiagMask(const LocalTensor<float>& sNz)
    {
        LocalTensor<float> dm = dmBuf_.Get<float>();
        for (uint32_t n1 = 1; n1 < NFRAC; ++n1) {
            Duplicate(sNz[n1 * NPLANE], NEG_BIG, (int32_t)(n1 * FRAC_ELEMS));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t m1 = 0; m1 < NFRAC; ++m1) {
            Add(sNz[m1 * NPLANE + m1 * FRAC_ELEMS], sNz[m1 * NPLANE + m1 * FRAC_ELEMS],
                dm[m1 * FRAC_ELEMS], (int32_t)FRAC_ELEMS);
        }
        PipeBarrier<PIPE_V>();
    }

    // GM(ND) -> L1(NZ)：结果为 [k1][row][16]
    __aicore__ inline void LoadL1Into(const LocalTensor<half>& dst, const GlobalTensor<half>& src)
    {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = (uint16_t)BLK;
        p.dValue = (uint16_t)HD;
        p.srcNdMatrixStride = 0;
        p.srcDValue = (uint16_t)HD;
        p.dstNzC0Stride = (uint16_t)BLK;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        DataCopy(dst, src, p);
    }

    __aicore__ inline void PrefetchKV(uint64_t kvBase, uint32_t j, uint32_t buf)
    {
        uint64_t off = kvBase + (uint64_t)j * BLK * HD;
        LoadL1Into(kL1_.Get<half>()[buf * NELEM], kGm_[off]);
        LoadL1Into(vL1_.Get<half>()[buf * NELEM], vGm_[off]);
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
    __aicore__ inline void LoadBK(const LocalTensor<half>& src)
    {
        LocalTensor<half> b2 = l0b_.Get<half>();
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
    __aicore__ inline void LoadBV(const LocalTensor<half>& src)
    {
        LocalTensor<half> b2 = l0b_.Get<half>();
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
        mp.m = (uint16_t)BLK;
        mp.n = (uint16_t)BLK;
        mp.k = (uint16_t)HD;
        mp.isBias = false;
        mp.cmatrixInitVal = true;
        mp.cmatrixSource = false;
        mp.unitFlag = 0;
        Mmad(c, a, b, mp);
    }

    // UB -> L1：线性块拷贝（310P 无 UB->L1 的 Nd2Nz）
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
    TBuf<TPosition::A2> l0a_;
    TBuf<TPosition::B2> l0b_;
    TBuf<TPosition::CO1> l0c_;
    TBuf<TPosition::VECCALC> sNzBuf_;
    TBuf<TPosition::VECCALC> sNdBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> dmBuf_;
    TBuf<TPosition::VECCALC> mBuf_;
    TBuf<TPosition::VECCALC> alphaBuf_;
    TBuf<TPosition::VECCALC> lBuf_;
    TBuf<TPosition::VECCALC> rmBuf_;
    TBuf<TPosition::VECCALC> rm2Buf_;
    TBuf<TPosition::VECCALC> smBuf_;
    TBuf<TPosition::VECCALC> keepBuf_;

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

extern "C" __global__ __aicore__ void sparse_flash_attn(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR keep,
                                                        GM_ADDR mask, GM_ADDR cfg, GM_ADDR out,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(td, tiling);
    KernelSparseFlashAttn op;
    op.Init(q, k, v, keep, mask, cfg, out, &td);
    op.Process();
}
