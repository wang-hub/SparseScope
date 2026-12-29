// P3 v1：Stage2 精确重排选块（Ascend C，310P / dav_m200）
//
// 语义
//   对每个 (kv-head g, query 块对 (i0,i1))：组内 group 个 head 各取 query 块末 nRows(=8) 行，
//   两个 query 块纵向拼成 A（每块占 mBlk=ceil(group*8/16)*16 行，M = 2*mBlk = 128），
//   与每个 KV 块 K_j^T 做一次 Mmad（n=128,k=128），得到每块 group 个 8x128 子块；
//   块分 = 该 8x128 子块的全局 max（max 可结合，等价于 max_{8 行} max_{128 token}），
//   即离线验证里的 max8 口径。
//
//   M=128 的意义：逐块循环（K 搬运 + Mmad + L0C->UB + NZ->ND + 每轮同步）由「每 query 块
//   一次」降为「每两块一次」，K 的 GM 读流量与循环固定开销减半。注意逐 head 的 8 行折叠
//   总量不变（14 个 head 折叠 vs 两次 7 个），本次优化只压缩循环与搬运侧。
//
//   选块：恒保对角块 j=i 与 sink 块 j=0，其余按预算 k = max(kMin, round(density*(i+1)))
//   精确取前 k-2 个最大块分；非因果块与 cand=0 的块填 -3e38，永不被选中。
//
//   K 只读一次：同一 kv-head 的 group 个 head 共用一次 GM->L1（GQA 共享是硬约束）。
//
// 流水归属与同步约定沿用 sparse_flash_attn v2（dav_m200）：
//   GM->L1(Nd2Nz) MTE3；L1->L0B MTE1；Mmad M；L0C->UB V；UB->UB 归属不确定，
//   一律用 V_MTE3 / MTE3_V 事件对。每个方向独占一个 event id。
//
// 与 SparseFlashAttn 的差别：只读 K（不读 V），无在线 softmax，块内无因果掩码
// （块分只需上界，掩码对 max 无意义；精确的块内因果由 SparseFlashAttn 负责）。

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t BLK = 128;                        // KV 块 / query 块
constexpr uint32_t HD = 128;                         // head dim
constexpr uint32_t NELEM = BLK * HD;                 // 16384
constexpr uint32_t FRAC = 16;
constexpr uint32_t FRAC_ELEMS = FRAC * FRAC;         // 256
constexpr uint32_t NFRAC = BLK / FRAC;               // 8
constexpr float NEG_BIG = -3.0e38f;
constexpr float BIG = 1.0e12f;

constexpr event_t EV_KV = EVENT_ID0;     // MTE3->MTE1（Nd2Nz 在 2002 上由 MTE3 承载）
constexpr event_t EV_MTE1M = EVENT_ID1;  // MTE1->M（L0B 装填完成）
constexpr event_t EV_M2B = EVENT_ID2;    // M->MTE1（L0B 可覆写）
constexpr event_t EV_M2V = EVENT_ID3;    // M->V（Mmad 完成）
constexpr event_t EV_V2M = EVENT_ID4;    // V->M（L0C 可覆写）
constexpr event_t EV_V2C = EVENT_ID5;    // V->MTE3（立即 Set+Wait）
constexpr event_t EV_C2V = EVENT_ID6;    // MTE3->V（立即 Set+Wait）
constexpr event_t EV_SYNC = EVENT_ID7;   // V<->S（标量读向量结果）
// 说明：310P 每个 event id 只能承载「一个待决 Set」，同一 id 上两个未 Wait 的 Set 会丢计数
// 并最终把某个 Wait 卡死（表现为 aicore timeout 507014）。循环里每个方向的 Set 都在下一次
// 循环被 Wait 掉，因此 M2V 用单个 id 即可（V2M 的 Wait 已提前到 ScoreBlock 之前）。
}  // namespace

class KernelBlockRerankSelect {
public:
    __aicore__ inline KernelBlockRerankSelect() {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR cand, GM_ADDR cfg, GM_ADDR keep,
                                GM_ADDR score, const BlockRerankSelectTilingData* td)
    {
        hq_ = td->hq;
        hkv_ = td->hkv;
        seqLen_ = td->seqLen;
        dim_ = td->headDim;
        nBlk_ = td->nBlk;
        nQblk_ = td->nQblk;
        group_ = td->groupSize;
        rows_ = td->nRows;
        mM_ = td->mmadM;
        mBlk_ = td->mBlk;
        nPer_ = td->blkPerTile;
        scale_ = td->scale;

        qGm_.SetGlobalBuffer((__gm__ half*)q, (uint64_t)hq_ * seqLen_ * dim_);
        kGm_.SetGlobalBuffer((__gm__ half*)k, (uint64_t)hkv_ * seqLen_ * dim_);
        candGm_.SetGlobalBuffer((__gm__ half*)cand, (uint64_t)hq_ * nQblk_ * nBlk_);
        keepGm_.SetGlobalBuffer((__gm__ half*)keep, (uint64_t)hq_ * nQblk_ * nBlk_);
        scoreGm_.SetGlobalBuffer((__gm__ float*)score, (uint64_t)hq_ * nQblk_ * nBlk_);
        cfgGm_.SetGlobalBuffer((__gm__ int32_t*)cfg, 2);

        pipe_.InitBuffer(qL1_, mM_ * HD * sizeof(half));
        pipe_.InitBuffer(kL1_, 2 * NELEM * sizeof(half));   // ping-pong

        pipe_.InitBuffer(l0a_, mM_ * HD * sizeof(half));
        pipe_.InitBuffer(l0b_, 2 * NELEM * sizeof(half));   // ping-pong：Mmad(j) 与装填 K(j+1) 重叠
        pipe_.InitBuffer(l0c_, 2 * mM_ * HD * sizeof(float));   // ping-pong：Cube 写 j+1 与 V 读 j 重叠

        pipe_.InitBuffer(sNzBuf_, mM_ * HD * sizeof(float));
        pipe_.InitBuffer(sNdBuf_, mM_ * HD * sizeof(float));
        pipe_.InitBuffer(sBuf_, 2 * group_ * BLK * sizeof(float));      // 块分 [2][group][BLK]
        pipe_.InitBuffer(maskBuf_, 2 * group_ * BLK * sizeof(float));   // 候选掩码
        pipe_.InitBuffer(mask2Buf_, 2 * group_ * BLK * sizeof(float));
        pipe_.InitBuffer(candBuf_, 2 * group_ * BLK * sizeof(half));
        pipe_.InitBuffer(keepBuf_, BLK * sizeof(float));
        pipe_.InitBuffer(keepHBuf_, BLK * sizeof(half));
        pipe_.InitBuffer(tBuf_, BLK * sizeof(float));
        pipe_.InitBuffer(t2Buf_, BLK * sizeof(float));
        pipe_.InitBuffer(mxBuf_, 32 * sizeof(float));
        pipe_.InitBuffer(redBuf_, 4096 * sizeof(float));
        // 行折叠后的紧凑区：2 块 × 8 个 head 组 × 128 列 = 2048 float
        pipe_.InitBuffer(rmBuf_, 2048 * sizeof(float));
        pipe_.InitBuffer(rm2Buf_, 1152 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int32_t kMin = cfgGm_.GetValue(0);
        int32_t densI = cfgGm_.GetValue(1);
        kMin_ = (kMin < 1) ? 1u : (uint32_t)kMin;
        densI_ = (densI < 0) ? 0 : densI;

        uint32_t nTileQ = (nQblk_ + nPer_ - 1) / nPer_;   // 每个 kv-head 的 query 块组数
        uint32_t total = hkv_ * nTileQ;
        uint32_t coreNum = GetBlockNum();
        if (coreNum == 0) {
            coreNum = 1;
        }
        // 跨步分配：i 在每个 core 上均匀分布，避免因果块数造成的负载倾斜
        for (uint32_t t = GetBlockIdx(); t < total; t += coreNum) {
            Tile(t / nTileQ, (t % nTileQ) * nPer_);
        }
    }

private:
    __aicore__ inline uint32_t Budget(uint32_t i) const
    {
        // 预算必须与离线口径 int(density*(i+1)+0.5) 逐位一致。
        // 用 density = densI/1e4 的浮点写法会踩 1e-4f 的表示误差：
        // 3000*1e-4f = 0.29999999，i=14 时 0.3*15+0.5 变成 4.9999999 被截断成 4（少选一块）。
        // 改为纯整数四舍五入，避免任何浮点误差。
        int32_t k = (int32_t)((densI_ * (int32_t)(i + 1) + 5000) / 10000);
        return (k < (int32_t)kMin_) ? kMin_ : (uint32_t)k;
    }

    __aicore__ inline void Tile(uint32_t g, uint32_t i0)
    {
        const uint32_t i1 = i0 + 1;
        const uint32_t nbIn = (nPer_ == 2u && i1 < nQblk_) ? 2u : 1u;
        const uint32_t jEnd = i0 + nbIn - 1;

        LocalTensor<float> sNz = sNzBuf_.Get<float>();
        LocalTensor<float> sNd = sNdBuf_.Get<float>();
        LocalTensor<float> s = sBuf_.Get<float>();
        LocalTensor<float> mask = maskBuf_.Get<float>();
        LocalTensor<float> mask2 = mask2Buf_.Get<float>();
        LocalTensor<half> candUb = candBuf_.Get<half>();
        LocalTensor<half> qL1 = qL1_.Get<half>();
        uint32_t gn = group_ * BLK;
        uint32_t gn2 = nbIn * gn;

        // ---- 块分初值（非因果位置保持 NEG_BIG）+ 候选行
        Duplicate(s, NEG_BIG, (int32_t)(2 * gn));
        Duplicate(candUb, (half)0.0f, (int32_t)(2 * gn));
        // 用全流水屏障而不是 V_MTE3：GM->UB 的流水归属在 dav_m200 上不确定，
        // 只挡 V->MTE3 仍会让清零覆盖已拷入的候选行（表现为 hh=0 整行为 0）。
        PipeBarrier<PIPE_ALL>();
        for (uint32_t blk = 0; blk < nbIn; ++blk) {
            for (uint32_t hh = 0; hh < group_; ++hh) {
                uint64_t off = ((uint64_t)(g * group_ + hh) * nQblk_ + (i0 + blk)) * nBlk_;
                DataCopy(candUb[(blk * group_ + hh) * BLK], candGm_[off], (int32_t)nBlk_);
            }
        }

        // ---- Q 末 rows_ 行 -> L1（NZ，行维 = mM_）
        // 第 blk 个 query 块占行 [blk*mBlk_, blk*mBlk_ + group*rows_)
        for (uint32_t blk = 0; blk < nbIn; ++blk) {
            uint32_t row0 = (i0 + blk) * BLK + (BLK - rows_);
            for (uint32_t hh = 0; hh < group_; ++hh) {
                uint64_t off = ((uint64_t)(g * group_ + hh) * seqLen_ + row0) * HD;
                LoadL1Rows(qL1[(blk * mBlk_ + hh * rows_) * FRAC], qGm_[off]);
            }
        }
        // 每 tile 一次：cand 可被标量读、Q 可被 MTE1 读
        PipeBarrier<PIPE_ALL>();
        LoadA_M(l0a_.Get<half>(), qL1);

        // ---- 逐块精确打分（跨块软件流水，每方向待决 Set 数 <= 1）
        // 不做「按 cand 跳过」：一次 Mmad 覆盖组内 group 个 head，跳过只能按组并集判断，
        // cand_p=0.5 时 7 个 head 的并集已接近全选（1-0.5^7≈99%），跳过没有收益。
        //
        // 第 j 轮的发射顺序：
        //   (1) 等 K(j) 进 L0B[cur]
        //   (2) 等 Mmad(j-1) 释放 L0B[nxt] -> 装 K(j+1) 进 L0B[nxt]，预取 K(j+2) 进 L1[cur]
        //   (3) 等 Mmad(j-1) 完成 -> V 折叠 L0C[(j-1)&1]
        //   (4) 等 V 读完 L0C[cur]（即折叠 j-2）-> Mmad(j) 写 L0C[cur]
        // 于是 Cube(j)、MTE1 装 K(j+1)、V 折叠 j-1 三者在稳态下同时进行。
        //
        // 关键约束（实测）：每个 event id 同一时刻只允许一个待决 Set，否则 310P 会丢计数
        // 并让后续 Wait 永久阻塞（507014 aicore timeout）。故所有方向都设计成
        // 「Set 后下一次循环就 Wait」：KV / MTE1M / M2B / M2V / V2M 各占一个 id，Pending 恒为 1。
        // V2M 的 Wait 必须放在 ScoreBlock 之前——ScoreBlock 自己会 Set V2M，若 Wait 在其后
        // 就会出现两个待决 Set（这一条是 507014 的直接原因）。
        PrefetchK(g, 0, 0);
        SetFlag<HardEvent::MTE3_MTE1>(EV_KV);
        WaitFlag<HardEvent::MTE3_MTE1>(EV_KV);
        LoadBK(kL1_.Get<half>()[0], 0);
        SetFlag<HardEvent::MTE1_M>(EV_MTE1M);
        if (jEnd >= 1) {
            PrefetchK(g, 1, 1);
            SetFlag<HardEvent::MTE3_MTE1>(EV_KV);
        }

        for (uint32_t j = 0; j <= jEnd; ++j) {
            uint32_t cur = j & 1u;
            uint32_t nxt = cur ^ 1u;
            WaitFlag<HardEvent::MTE1_M>(EV_MTE1M);   // L0B[cur] 装填完成

            if (j < jEnd) {
                if (j >= 1) {
                    WaitFlag<HardEvent::M_MTE1>(EV_M2B);   // Mmad(j-1) 已释放 L0B[nxt]
                }
                WaitFlag<HardEvent::MTE3_MTE1>(EV_KV);     // K(j+1) 已到 L1[nxt]
                LoadBK(kL1_.Get<half>()[nxt * NELEM], nxt);
                SetFlag<HardEvent::MTE1_M>(EV_MTE1M);
                if (j + 2 <= jEnd) {
                    PrefetchK(g, j + 2, cur);
                    SetFlag<HardEvent::MTE3_MTE1>(EV_KV);
                }
            }

            // V2M 必须在 ScoreBlock(j-1) 之前 Wait：ScoreBlock 自身会 Set V2M，
            // 若 Wait 放在其后，同一 id 上会同时存在「上一轮 ScoreBlock 的 Set」与
            // 「本轮 ScoreBlock 的 Set」两个待决计数，310P 丢计数后 Wait 永久阻塞（507014）。
            // 语义不变：该 Wait 保护的是 L0C[cur] 可被 Mmad(j) 覆写，而 Mmad(j) 在本轮末尾。
            if (j >= 2) {
                WaitFlag<HardEvent::V_M>(EV_V2M);   // 折叠 j-2 已读完 L0C[cur]
            }

            if (j >= 1) {
                // Mmad(j-1) 的结果，按 (j-1)&1 选 id
                WaitFlag<HardEvent::M_V>(EV_M2V);
                ScoreBlockV(sNz, sNd, nxt);
            }

            MmadToL0c(cur);
            SetFlag<HardEvent::M_V>(EV_M2V);
            if (j < jEnd) {
                SetFlag<HardEvent::M_MTE1>(EV_M2B);   // Mmad(j) 已释放 L0B[cur]
            }
            // 标量落位推迟到 Mmad(j) 发射之后：V(j-1) 与 Cube(j) 因此可以重叠。
            // 若放在 Mmad 之前，V->S 的等待会把 Cube 完全串行化（实测多出约 6µs/块）。
            if (j >= 1) {
                ScoreBlockS(s, j - 1, i0, nbIn);
            }
        }
        // 尾块：处理最后一个 L0C
        // 先把循环内 ScoreBlockV(jEnd-1) 留下的那个 V2M Set 消化掉，否则尾块再 Set 一次
        // 会让同一 id 出现两个待决计数（507014）。该 Wait 对 L0C 复用没有语义作用，
        // 纯粹是事件计数卫生（L0C[jEnd&1] 的读已完成在上一次循环 j>=2 的 Wait 里保证）。
        if (jEnd >= 1) {
            WaitFlag<HardEvent::V_M>(EV_V2M);
        }
        WaitFlag<HardEvent::M_V>(EV_M2V);
        ScoreBlockV(sNz, sNd, (jEnd & 1u));
        ScoreBlockS(s, jEnd, i0, nbIn);
        // 收尾清理：V2M 共 Set jEnd+1 次（循环内 ScoreBlock j=1..jEnd 共 jEnd 次 + 尾块 1 次），
        // 循环内 Wait 了 jEnd-1 次，加尾块前 1 次，故尾块后再补 1 次。
        // M2B 共 Set jEnd 次，循环内 Wait jEnd-1 次，补 1 次。
        WaitFlag<HardEvent::V_M>(EV_V2M);
        if (jEnd >= 1) {
            WaitFlag<HardEvent::M_MTE1>(EV_M2B);
        }

        // 块分由标量 SetValue 写入，掩码是向量运算，先闭合 S->V
        SyncStoV();

        // ---- 候选掩码：s = cand ? s : NEG_BIG（非因果位置两个分支都落到 NEG_BIG）
        Cast(mask, candUb, RoundMode::CAST_NONE, (int32_t)gn2);
        Muls(mask2, mask, -1.0f, (int32_t)gn2);
        Adds(mask2, mask2, 1.0f, (int32_t)gn2);
        Muls(mask2, mask2, NEG_BIG, (int32_t)gn2);
        Mul(s, s, mask, (int32_t)gn2);
        Add(s, s, mask2, (int32_t)gn2);

        // ---- 逐 head 选块 + 落盘
        LocalTensor<half> keepH = keepHBuf_.Get<half>();
        for (uint32_t blk = 0; blk < nbIn; ++blk) {
            for (uint32_t hh = 0; hh < group_; ++hh) {
                SelectRow(s[(blk * group_ + hh) * BLK], i0 + blk);
                Cast(keepH, keepBuf_.Get<float>(), RoundMode::CAST_NONE, (int32_t)nBlk_);
                SyncVToMte3();
                uint64_t off = ((uint64_t)(g * group_ + hh) * nQblk_ + (i0 + blk)) * nBlk_;
                DataCopy(keepGm_[off], keepH, (int32_t)nBlk_);
                DataCopy(scoreGm_[off], s[(blk * group_ + hh) * BLK], (int32_t)nBlk_);
                SyncMte3ToV();
            }
        }
    }

    // ScoreBlockV：搬入 UB -> 行折叠(NZ 平面内) -> 紧凑搬出 16 行 -> 列归约 -> 缩放
    // （块分的标量落位在 ScoreBlockS，延迟到 Mmad 发射之后）
    //
    // 折叠口径：块分 = max_{8 行, 128 列}，max 可结合，故先沿行折 8->1，再沿列归约。
    //
    // 关键点：折叠直接在 NZ 布局上做，不再整块转 ND。NZ 每个 n1 平面是 [128 行][16 列]
    // 连续存放，平面内一行只有 16 float，所以折 1/2/4 行就是平移 16/32/64 float，
    // 一次 Max 覆盖全部 8 个平面。这样省掉整块 NzToNd（64KB 读 + 64KB 写）这一趟全量遍历。
    // 平移会让每个平面末尾几行读到下一个平面的数据，但只污染行 120 以后，
    // 而实际读取的是行 0..48 与 64..112，不受影响。
    //
    // 折行后每行在 8 个平面里各留 16 列，用 8 次带 stride 的 DataCopy 拼成 16 行 × 128 列
    // 的紧凑区（每块 8 个 head 组的首行，行距 8 行），最后只对这 16 行做 WholeReduceMax。
    //
    // 为什么必须先折行：dav_m200 的 WholeReduceMax 单 repeat 约 20ns，128 行分两半
    // （256 repeat）实测占 16K 单算子 22.2ms 中的 11.9ms。折行后 repeat 降到 32 次。
    //
    // 行归约结果每个值落在各自 32B block 的首元素（dav_m200 固有布局），即 rowmax[r]
    // 在 float 下标 8r 处。
    __aicore__ inline void ScoreBlockV(const LocalTensor<float>& sNz, const LocalTensor<float>& sNd,
                                       uint32_t buf)
    {
        L0cToUb(sNz, buf);
        SetFlag<HardEvent::V_M>(EV_V2M);   // L0C[buf] 已读入 UB，Cube 可覆写

        LocalTensor<float> rc = rmBuf_.Get<float>();    // 16 行 × 128 紧凑区
        LocalTensor<float> h1 = rm2Buf_.Get<float>();   // 前半列归约结果
        LocalTensor<float> h2 = t2Buf_.Get<float>();    // 后半列归约结果
        const int32_t nFold = (int32_t)(NELEM - 64);    // 16320：保证最远读到 16383

        // 行 120 是 group=8 时第 8 个槽位的首行；全局折叠的第三次读 sNz[+64] 会跨出
        // 本平面末行，落入未折叠的原始数据。这里先从未折叠的 sNz 单独求该行 8 行 max，
        // 折叠完成后再写回 sNd（rc 此刻还未被紧凑搬出占用）。
        const uint32_t planeF = mM_ * FRAC;
        const uint32_t tailRow = 120u * FRAC;
        for (uint32_t p = 0; p < NFRAC; ++p) {
            uint32_t o = p * planeF + tailRow;
            Max(rc[p * FRAC], sNz[o], sNz[o + FRAC], FRAC);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 2; r < 8; ++r) {
                Max(rc[p * FRAC], rc[p * FRAC], sNz[o + r * FRAC], FRAC);
                PipeBarrier<PIPE_V>();
            }
        }

        // 1) 行折叠：sNd[r] = max over rows r..r+7（NZ 平面内行距 16 float）
        Max(sNd, sNz, sNz[16], nFold);
        PipeBarrier<PIPE_V>();
        Max(sNz, sNd, sNd[32], nFold);
        PipeBarrier<PIPE_V>();
        Max(sNd, sNz, sNz[64], nFold);
        PipeBarrier<PIPE_V>();

        // 写回行 120 的折叠结果（group=8 的最后一个槽位会读该行；group<8 不用但结果一致）
        for (uint32_t p = 0; p < NFRAC; ++p) {
            uint32_t o = p * planeF + tailRow;
            Adds(sNd[o], rc[p * FRAC], 0.0f, FRAC);
            PipeBarrier<PIPE_V>();
        }

        // 2) 紧凑搬出：每块 8 个 head 组的首行（行距 8 行 = 128 float = 16 block）
        SyncVToMte3();
        DataCopyParams cp;
        cp.blockCount = 2 * rows_;      // 16 行
        cp.blockLen = 2;                // 16 float = 64B
        cp.srcStride = 14;              // 跨 8 行（16 block）减去本行 2 block
        cp.dstStride = 14;              // 紧凑区一行 128 float = 16 block
        for (uint32_t n1 = 0; n1 < NFRAC; ++n1) {
            DataCopy(rc[n1 * FRAC], sNd[n1 * (mM_ * FRAC)], cp);
        }
        SyncMte3ToV();

        // 3) 列归约：只算 16 行；dav_m200 单次 mask 上限 64，分两半再合并
        const int32_t rstride = (int32_t)(HD * sizeof(float) / 32);
        WholeReduceMax(h1, rc, 64, 16, 4, 1, rstride);
        WholeReduceMax(h2, rc[64], 64, 16, 4, 1, rstride);
        PipeBarrier<PIPE_V>();
        Max(h1, h1, h2, 128);
        Muls(h1, h1, scale_, 128);      // max(scale*x)=scale*max(x)，scale>0，逐位等价
    }

    // 标量落位：只做 V->S 同步 + 14 次 SetValue。与 ScoreBlockV 拆开是为了让它在
    // Mmad(j) 发射之后再执行，从而 V(j-1) 与 Cube(j) 重叠（见循环内注释）。
    __aicore__ inline void ScoreBlockS(const LocalTensor<float>& s, uint32_t j,
                                       uint32_t i0, uint32_t nbIn)
    {
        LocalTensor<float> h1 = rm2Buf_.Get<float>();
        SyncVtoS();
        for (uint32_t blk = 0; blk < nbIn; ++blk) {
            if (j > i0 + blk) {          // 该 query 块的因果上界之外不写
                continue;
            }
            for (uint32_t hh = 0; hh < group_; ++hh) {
                s.SetValue((blk * group_ + hh) * BLK + j, h1.GetValue((blk * rows_ + hh) * 8));
            }
        }
    }

    // 精确取前 k-2 个最大块分（310P 无 Compare/Select，用等值掩码）
    // 每次等值掩码迭代只保证「至少选中一个」，实测在部分 i 上会有一个槽位不落地；
    // 因此用 CountKept 校验总数，不足时先用向量路径重试，再退化为标量补足，保证恰好 target 个。
    __aicore__ inline void SelectRow(const LocalTensor<float>& sc, uint32_t i)
    {
        LocalTensor<float> keepF = keepBuf_.Get<float>();
        LocalTensor<float> t = tBuf_.Get<float>();
        LocalTensor<float> t2 = t2Buf_.Get<float>();
        LocalTensor<float> mx = mxBuf_.Get<float>();
        LocalTensor<float> red = redBuf_.Get<float>()[64];

        Duplicate(keepF, 0.0f, (int32_t)BLK);
        SyncVtoS();
        keepF.SetValue(i, 1.0f);   // 对角块
        keepF.SetValue(0, 1.0f);   // sink 块
        SyncStoV();

        int32_t nc = (int32_t)i + 1;
        int32_t kFree = (int32_t)Budget(i) - 2;
        if (kFree < 0) {
            kFree = 0;
        }
        if (kFree > nc) {
            kFree = nc;
        }
        int32_t target = 2 + kFree;
        if (target > nc) {
            target = nc;
        }

        float cnt = CountKept(keepF, mx, red, (int32_t)BLK);
        uint32_t guard = 0;
        while ((int32_t)cnt < target && guard < 4) {
            ++guard;
            Muls(t2, keepF, BIG, (int32_t)BLK);     // 已选中 -> 1e12
            Sub(t2, sc, t2, (int32_t)BLK);          // 已选中 -> 极小，未选中保持原分
            ReduceMax(mx, t2, red, (int32_t)BLK);
            SyncVtoS();
            float mv = mx.GetValue(0);
            if (mv <= NEG_BIG * 0.5f) {             // 候选已耗尽
                break;
            }
            Adds(t, sc, -mv, (int32_t)BLK);
            Abs(t, t, (int32_t)BLK);
            Muls(t, t, BIG, (int32_t)BLK);
            Mins(t, t, 1.0f, (int32_t)BLK);         // 差非 0 -> 1
            Muls(t, t, -1.0f, (int32_t)BLK);
            Adds(t, t, 1.0f, (int32_t)BLK);         // 差为 0 -> 1，其余 0
            Max(keepF, keepF, t, (int32_t)BLK);
            cnt = CountKept(keepF, mx, red, (int32_t)BLK);
        }

        // 标量兜底：向量路径少选时按分数从高到低补齐
        if ((int32_t)cnt < target) {
            SyncVtoS();
            int32_t need = target - (int32_t)cnt;
            for (int32_t n = 0; n < need; ++n) {
                float best = NEG_BIG;
                int32_t bi = -1;
                for (int32_t j = 0; j < nc; ++j) {
                    if (keepF.GetValue(j) > 0.5f) {
                        continue;
                    }
                    float v = sc.GetValue(j);
                    if (v > best) {
                        best = v;
                        bi = j;
                    }
                }
                if (bi < 0) {
                    break;
                }
                keepF.SetValue(bi, 1.0f);
            }
        }
        SyncStoV();
    }

    __aicore__ inline float CountKept(const LocalTensor<float>& keepF, const LocalTensor<float>& mx,
                                      const LocalTensor<float>& red, int32_t count)
    {
        ReduceSum<float>(mx, keepF, red, count);
        SyncVtoS();
        return mx.GetValue(0);
    }

    __aicore__ inline void SyncVToMte3()
    {
        SetFlag<HardEvent::V_MTE3>(EV_V2C);
        WaitFlag<HardEvent::V_MTE3>(EV_V2C);
    }

    __aicore__ inline void SyncMte3ToV()
    {
        SetFlag<HardEvent::MTE3_V>(EV_C2V);
        WaitFlag<HardEvent::MTE3_V>(EV_C2V);
    }

    // V<->S 标量同步：每块折叠末尾要把 14 个块分读成标量，用定向事件对而不是全流水屏障，
    // 避免把 MTE1/MTE3 也一起排空。
    __aicore__ inline void SyncVtoS()
    {
        SetFlag<HardEvent::V_S>(EV_SYNC);
        WaitFlag<HardEvent::V_S>(EV_SYNC);
    }

    __aicore__ inline void SyncStoV()
    {
        SetFlag<HardEvent::S_V>(EV_SYNC);
        WaitFlag<HardEvent::S_V>(EV_SYNC);
    }

    // L0C -> UB：BLOCK_MODE_MATRIX，输出 NZ（n1 主序）
    __aicore__ inline void L0cToUb(const LocalTensor<float>& ub, uint32_t buf)
    {
        LocalTensor<float> c = l0c_.Get<float>()[buf * (mM_ * HD)];
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = (uint16_t)(mM_ * HD * sizeof(float) / 1024);
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopyEnhancedParams ep;
        ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(ub, c, cp, ep);
    }

    // GM(ND) -> L1(NZ)：nValue=rows_，dstNzC0Stride=mM_
    __aicore__ inline void LoadL1Rows(const LocalTensor<half>& dst, const GlobalTensor<half>& src)
    {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = (uint16_t)rows_;
        p.dValue = (uint16_t)HD;
        p.srcNdMatrixStride = 0;
        p.srcDValue = (uint16_t)HD;
        p.dstNzC0Stride = (uint16_t)mM_;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        DataCopy(dst, src, p);
    }

    __aicore__ inline void PrefetchK(uint32_t g, uint32_t j, uint32_t buf)
    {
        uint64_t off = (uint64_t)g * seqLen_ * HD + (uint64_t)j * BLK * HD;
        LoadL1Rows128(kL1_.Get<half>()[buf * NELEM], kGm_[off]);
    }

    // GM(ND) -> L1(NZ)：整块 128x128
    __aicore__ inline void LoadL1Rows128(const LocalTensor<half>& dst, const GlobalTensor<half>& src)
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

    // A: L1[k1][m][16] -> L0A[m1][k1]
    __aicore__ inline void LoadA_M(const LocalTensor<half>& dst, const LocalTensor<half>& src)
    {
        uint32_t nm1 = mM_ / FRAC;
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = (uint16_t)nm1;      // 一个 k1 平面的 fractal 数
        p.dstGap = 0;
        p.ifTranspose = false;
        p.sid = 0;
        p.addrMode = 0;
        for (uint32_t m1 = 0; m1 < nm1; ++m1) {
            LoadData(dst[m1 * NFRAC * FRAC_ELEMS], src[m1 * FRAC_ELEMS], p);
        }
    }

    // B（K，源 [N,K]）：L1[k1][n][16] -> L0B[k1][n1]
    __aicore__ inline void LoadBK(const LocalTensor<half>& src, uint32_t buf)
    {
        LocalTensor<half> b2 = l0b_.Get<half>()[buf * NELEM];
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        p.sid = 0;
        p.addrMode = 0;
        for (uint32_t n1 = 0; n1 < NFRAC; ++n1) {
            LoadData(b2[n1 * NFRAC * FRAC_ELEMS], src[n1 * NFRAC * FRAC_ELEMS], p);
        }
    }

    __aicore__ inline void MmadToL0c(uint32_t buf)
    {
        LocalTensor<float> c = l0c_.Get<float>()[buf * (mM_ * HD)];
        LocalTensor<half> b = l0b_.Get<half>()[buf * NELEM];
        MmadParams mp;
        mp.m = (uint16_t)mM_;
        mp.n = (uint16_t)BLK;
        mp.k = (uint16_t)HD;
        mp.isBias = false;
        mp.cmatrixInitVal = true;
        mp.cmatrixSource = false;
        mp.unitFlag = 0;
        Mmad(c, l0a_.Get<half>(), b, mp);
    }

    TPipe pipe_;
    TBuf<TPosition::A1> qL1_;
    TBuf<TPosition::A1> kL1_;
    TBuf<TPosition::A2> l0a_;
    TBuf<TPosition::B2> l0b_;
    TBuf<TPosition::CO1> l0c_;
    TBuf<TPosition::VECCALC> sNzBuf_;
    TBuf<TPosition::VECCALC> sNdBuf_;
    TBuf<TPosition::VECCALC> sBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> mask2Buf_;
    TBuf<TPosition::VECCALC> candBuf_;
    TBuf<TPosition::VECCALC> keepBuf_;
    TBuf<TPosition::VECCALC> keepHBuf_;
    TBuf<TPosition::VECCALC> tBuf_;
    TBuf<TPosition::VECCALC> t2Buf_;
    TBuf<TPosition::VECCALC> mxBuf_;
    TBuf<TPosition::VECCALC> redBuf_;
    TBuf<TPosition::VECCALC> rmBuf_;
    TBuf<TPosition::VECCALC> rm2Buf_;

    GlobalTensor<half> qGm_;
    GlobalTensor<half> kGm_;
    GlobalTensor<half> candGm_;
    GlobalTensor<half> keepGm_;
    GlobalTensor<float> scoreGm_;
    GlobalTensor<int32_t> cfgGm_;

    uint32_t hq_{0}, hkv_{0}, seqLen_{0}, dim_{0}, nBlk_{0}, nQblk_{0};
    uint32_t group_{1}, rows_{8}, mM_{16}, mBlk_{16}, nPer_{1}, kMin_{4};
    int32_t densI_{2000};
    float scale_{0.0f};
};

extern "C" __global__ __aicore__ void block_rerank_select(GM_ADDR q, GM_ADDR k, GM_ADDR cand,
                                                          GM_ADDR cfg, GM_ADDR keep, GM_ADDR score,
                                                          GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(td, tiling);
    KernelBlockRerankSelect op;
    op.Init(q, k, cand, cfg, keep, score, &td);
    op.Process();
}
