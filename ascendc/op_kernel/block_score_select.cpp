// P2.3 v1：块打分 + 阈值选块（Ascend C，310P / dav_m310）
//
// 语义与 12_P2.1_选型定稿.md §3-§4 一致：
//   lo/hi  = KV 块逐通道 min/max（块内 BLK 个 token 归约）
//   qbar   = query 块逐通道均值
//   s[j]   = sum_c max(qbar[c]*lo[j][c], qbar[c]*hi[j][c])   (fp32 累加)
//   r[j]   = s[j] / rowmax,  keep[j] = r[j] >= tau            (rowmax > 0)
//   rowmax < 0 时按行内动态范围归一化：thr = rowmin + tau*(rowmax - rowmin)
//   恒保对角块与 sink 块（j=0）；k_min 兜底；rowmax≈0 或负行 range==0 时该 (h,i) 行回退稠密
//
// 为什么负行不能用 |rowmax| 当尺度：层 27 的 Q 有离群通道，块打分被常数项抬到 -1e4~-1e5，
// 块间真实间隙只有 1e2 量级，相对 |rowmax| 不足 1%。按 |rowmax| 归一化会把整行全选
// （实测 549 行密度 0.96、单层耗时卡在 ~600 ms）；改用行内动态范围后负行可正常稀疏化。
// 正行（rowmax > 0）与原语义逐位一致。
//
// 310P 约束（实测 dav_m310 头文件）：
//   Compare / CompareScalar / Select 在该架构上是 assert 不支持，因此阈值判定
//   与 k_min 兜底全部用算术等价实现（Adds/Relu/Muls/Mins/Abs/Max），不依赖比较选择指令。
//   归一化阈值比较也改写为 s >= tau*rowmax，省掉一次除法。
//
// 输出 keep 用 fp16 0/1 承载（v1 简化，v1.1 改 uint8），score 为 fp32。
// 约束：L % BLK == 0，D == 128，Hq % Hkv == 0。

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t BLK = 128;   // KV 块 / query 块大小
constexpr int32_t HD = 128;    // head dim
constexpr int32_t PAD = 32;    // 尾部填充，保证向量指令按 32 元素对齐
constexpr float NEG_BIG = -3.0e38f;
constexpr float BIG = 1.0e12f;  // 正数放大器，用于把 ">0" 变成 ">=1"
constexpr float ROWMAX_EPS = 1e-9f;
constexpr float ROWMIN_EPS = 1e-9f;
}  // namespace

class KernelBlockScoreSelect {
public:
    __aicore__ inline KernelBlockScoreSelect() {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR tau, GM_ADDR keep, GM_ADDR score,
                                const BlockScoreSelectTilingData* td)
    {
        hq_ = td->hq;
        hkv_ = td->hkv;
        seqLen_ = td->seqLen;
        dim_ = td->headDim;
        nBlk_ = td->nBlk;
        nQblk_ = td->nQblk;
        group_ = td->groupSize;
        kMin_ = td->kMin;

        qGm_.SetGlobalBuffer((__gm__ half*)q);
        kGm_.SetGlobalBuffer((__gm__ half*)k);
        tauGm_.SetGlobalBuffer((__gm__ half*)tau);
        keepGm_.SetGlobalBuffer((__gm__ half*)keep);
        scoreGm_.SetGlobalBuffer((__gm__ float*)score);

        pipe_.InitBuffer(inQue_, 1, BLK * HD * sizeof(half));
        pipe_.InitBuffer(loBuf_, nBlk_ * HD * sizeof(half));
        pipe_.InitBuffer(hiBuf_, nBlk_ * HD * sizeof(half));
        pipe_.InitBuffer(qbarBuf_, HD * sizeof(float));
        pipe_.InitBuffer(fBuf_, 3 * HD * sizeof(float));
        pipe_.InitBuffer(sBuf_, (nBlk_ + PAD) * sizeof(float));
        pipe_.InitBuffer(keepBuf_, (nBlk_ + PAD) * sizeof(float));
        pipe_.InitBuffer(tBuf_, (nBlk_ + PAD) * sizeof(float));
        pipe_.InitBuffer(t2Buf_, (nBlk_ + PAD) * sizeof(float));
        pipe_.InitBuffer(keepHBuf_, (nBlk_ + PAD) * sizeof(half));
        pipe_.InitBuffer(redBuf_, 4096 * sizeof(float));
        pipe_.InitBuffer(scalarBuf_, 8 * sizeof(float));

        // tau 不走 UB 搬运：实测 56B 的 DataCopyPad 在该版本上未生效（读到 UB 残留），
        // 改为每个 tile 直接从 GM 标量读取（Hq 个值，命中 GM cache，开销可忽略）。
    }

    __aicore__ inline void Process()
    {
        uint32_t total = hq_ * nQblk_;
        uint32_t coreNum = GetBlockNum();
        uint32_t bid = GetBlockIdx();
        uint32_t per = (total + coreNum - 1) / coreNum;
        uint32_t t0 = bid * per;
        uint32_t t1 = t0 + per;
        if (t1 > total) {
            t1 = total;
        }
        int32_t cachedG = -1;
        for (uint32_t t = t0; t < t1; ++t) {
            uint32_t h = t / nQblk_;
            uint32_t i = t % nQblk_;
            uint32_t g = h / group_;
            if ((int32_t)g != cachedG) {
                PoolKv(g);
                cachedG = (int32_t)g;
            }
            Tile(h, i);
        }
    }

private:
    // KV 块逐通道 min/max：整块搬入（BLK x HD）后按行归约
    __aicore__ inline void PoolKv(uint32_t g)
    {
        LocalTensor<half> loAll = loBuf_.Get<half>();
        LocalTensor<half> hiAll = hiBuf_.Get<half>();
        uint64_t base = (uint64_t)g * seqLen_ * HD;
        for (uint32_t j = 0; j < nBlk_; ++j) {
            LocalTensor<half> lo = loAll[j * HD];
            LocalTensor<half> hi = hiAll[j * HD];
            Duplicate(lo, (half)65504.0f, HD);
            Duplicate(hi, (half)(-65504.0f), HD);

            LocalTensor<half> st = inQue_.AllocTensor<half>();
            DataCopy(st, kGm_[base + (uint64_t)j * BLK * HD], BLK * HD);
            inQue_.EnQue(st);
            st = inQue_.DeQue<half>();
            for (uint32_t r = 0; r < BLK; ++r) {
                Min(lo, lo, st[r * HD], HD);
                Max(hi, hi, st[r * HD], HD);
            }
            inQue_.FreeTensor(st);
        }
    }

    __aicore__ inline void Tile(uint32_t h, uint32_t i)
    {
        LocalTensor<float> qbar = qbarBuf_.Get<float>();
        LocalTensor<float> fb = fBuf_.Get<float>();
        LocalTensor<float> loF = fb;
        LocalTensor<float> hiF = fb[HD];
        LocalTensor<float> tmp = fb[2 * HD];
        LocalTensor<float> s = sBuf_.Get<float>();
        LocalTensor<float> red = redBuf_.Get<float>();

        // ---- qbar：query 块均值（fp32 累加）
        Duplicate(qbar, 0.0f, HD);
        LocalTensor<half> st = inQue_.AllocTensor<half>();
        DataCopy(st, qGm_[(uint64_t)h * seqLen_ * HD + (uint64_t)i * BLK * HD], BLK * HD);
        inQue_.EnQue(st);
        st = inQue_.DeQue<half>();
        for (uint32_t r = 0; r < BLK; ++r) {
            Cast(tmp, st[r * HD], RoundMode::CAST_NONE, HD);
            Add(qbar, qbar, tmp, HD);
        }
        inQue_.FreeTensor(st);
        Muls(qbar, qbar, 1.0f / (float)BLK, HD);

        // ---- 块分数（只算因果有效块 j <= i，其余填 NEG_BIG）
        // 整段对齐预填：s[i+1] 起始偏移非 32B 对齐，向量 Duplicate 在 dav_m310 上不生效，
        // 会让尾部残留上一 tile 的分数或未初始化脏数据（NaN 时会污染 rowmax）。
        uint32_t cntA = Align32(i + 1);
        if (cntA > nBlk_) {
            cntA = nBlk_;
        }
        Duplicate(s, NEG_BIG, (int32_t)Align32(nBlk_));
        LocalTensor<half> loAll = loBuf_.Get<half>();
        LocalTensor<half> hiAll = hiBuf_.Get<half>();
        for (uint32_t j = 0; j <= i; ++j) {
            Cast(loF, loAll[j * HD], RoundMode::CAST_NONE, HD);
            Cast(hiF, hiAll[j * HD], RoundMode::CAST_NONE, HD);
            Mul(loF, qbar, loF, HD);
            Mul(hiF, qbar, hiF, HD);
            Max(tmp, loF, hiF, HD);
            ReduceSum<float>(s[j], tmp, red, HD);
        }

        // ---- 行内归一化 + 阈值（等价于 r = s/rowmax >= tau）
        LocalTensor<float> mx = scalarBuf_.Get<float>();
        LocalTensor<float> mn = mx[1];
        LocalTensor<float> keepF = keepBuf_.Get<float>();
        LocalTensor<float> t = tBuf_.Get<float>();
        ReduceMax<float>(mx, s, red, cntA);
        SyncVtoS();
        float rowmax = mx.GetValue(0);

        Duplicate(keepF, 0.0f, (int32_t)Align32(nBlk_));
        // 回退稠密时 thr 取 NEG_BIG 的一半：因果块（真实分数 >= -1e5）必然通过，
        // 非因果位置的 NEG_BIG 必然不通过，从而与阈值路径共用同一段代码。
        // 负行（rowmax < 0）：|rowmax| 会被离群通道放大到 1e4~1e5（层 27 实测），
        // 块间间隙相对它极小，按 |rowmax| 归一化会让整行全选（实测密度 0.96）。
        // 改用行内动态范围：thr = rowmin + tau*(rowmax-rowmin)。
        float tauH = LoadTau(h);
        float thr;
        if (rowmax > ROWMAX_EPS) {
            thr = tauH * rowmax;
        } else if (rowmax < -ROWMAX_EPS) {
            LocalTensor<float> t2 = t2Buf_.Get<float>();
            // rowmin = -max(-s)，用掩码把 NEG_BIG 填充位排除（填充位 -s = +3e38 会成为最大值）
            Muls(t, s, -1.0f, cntA);
            Adds(t2, t, NEG_BIG, cntA);        // 填充位 0，真实位 ≈ NEG_BIG
            Muls(t2, t2, -1.0f, cntA);         // 填充位 0，真实位 ≈ 3e38
            Mins(t2, t2, 1.0f, cntA);          // 填充位 0，真实位 1
            Mul(t, t, t2, cntA);               // 真实位 -s，填充位 0
            Adds(t2, t2, -1.0f, cntA);         // 真实位 0，填充位 -1
            Muls(t2, t2, BIG, cntA);           // 真实位 0，填充位 -1e12
            Add(t, t, t2, cntA);               // 填充位 -1e12，不影响 max
            ReduceMax<float>(mn, t, red, cntA);
            SyncVtoS();
            float rowmin = -mn.GetValue(0);
            float range = rowmax - rowmin;
            thr = (range > ROWMIN_EPS) ? (rowmin + tauH * range) : (NEG_BIG * 0.5f);
        } else {
            thr = NEG_BIG * 0.5f;
        }
        Adds(t, s, -thr, cntA);   // s - thr
        Relu(t, t, cntA);         // max(0, .)
        Muls(t, t, BIG, cntA);    // 正数放大到 >=1
        Mins(keepF, t, 1.0f, cntA);

        // ---- 恒保对角块与 sink 块（j=0，首个 token 承载大量注意力质量）
        SyncVtoS();
        keepF.SetValue(i, 1.0f);
        keepF.SetValue(0, 1.0f);
        SyncStoV();

        // ---- k_min 兜底：逐次把 "未选中里分数最大" 的块补进来（纯算术，无 Select）
        float cnt = CountKept(keepF, mx, red, cntA);
        uint32_t guard = 0;
        LocalTensor<float> t2 = t2Buf_.Get<float>();
        while (cnt < (float)(int32_t)kMin_ && cnt < (float)(int32_t)(i + 1) && guard < 8) {
            ++guard;
            Muls(t2, keepF, BIG, cntA);       // 已选中 -> 1e12
            Sub(t2, s, t2, cntA);             // 已选中 -> 很小，未选中保持原分数
            ReduceMax<float>(mx, t2, red, cntA);
            SyncVtoS();
            float mv = mx.GetValue(0);
            Adds(t, s, -mv, cntA);            // 与最大值之差
            Abs(t, t, cntA);
            Muls(t, t, BIG, cntA);
            Mins(t, t, 1.0f, cntA);           // 差非 0 -> 1
            Muls(t, t, -1.0f, cntA);
            Adds(t, t, 1.0f, cntA);           // 差为 0 -> 1，其余 0
            Max(keepF, keepF, t, cntA);
            cnt = CountKept(keepF, mx, red, cntA);
        }

        // ---- 落盘
        LocalTensor<half> kh = keepHBuf_.Get<half>();
        Cast(kh, keepF, RoundMode::CAST_NONE, nBlk_);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        uint64_t off = ((uint64_t)h * nQblk_ + i) * nBlk_;
        DataCopy(keepGm_[off], kh, nBlk_);
        DataCopy(scoreGm_[off], s, nBlk_);
        // 下一 tile 会重写 s / kh，必须等 MTE3 读完，否则出现跨 tile 脏读
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline uint32_t Align32(uint32_t n) const { return (n + PAD - 1) / PAD * PAD; }

    __aicore__ inline float LoadTau(uint32_t h)
    {
        return (float)tauGm_.GetValue((uint32_t)h);
    }

    __aicore__ inline float CountKept(const LocalTensor<float>& keepF, const LocalTensor<float>& mx,
                                      const LocalTensor<float>& red, uint32_t count)
    {
        ReduceSum<float>(mx, keepF, red, count);
        SyncVtoS();
        return mx.GetValue(0);
    }

    __aicore__ inline void SyncVtoS()
    {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    __aicore__ inline void SyncStoV()
    {
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQue_;
    TBuf<TPosition::VECCALC> loBuf_;
    TBuf<TPosition::VECCALC> hiBuf_;
    TBuf<TPosition::VECCALC> qbarBuf_;
    TBuf<TPosition::VECCALC> fBuf_;
    TBuf<TPosition::VECCALC> sBuf_;
    TBuf<TPosition::VECCALC> keepBuf_;
    TBuf<TPosition::VECCALC> tBuf_;
    TBuf<TPosition::VECCALC> t2Buf_;
    TBuf<TPosition::VECCALC> keepHBuf_;
    TBuf<TPosition::VECCALC> redBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;

    GlobalTensor<half> qGm_;
    GlobalTensor<half> kGm_;
    GlobalTensor<half> tauGm_;
    GlobalTensor<half> keepGm_;
    GlobalTensor<float> scoreGm_;

    uint32_t hq_{0}, hkv_{0}, seqLen_{0}, dim_{0}, nBlk_{0}, nQblk_{0}, group_{1}, kMin_{4};
};

extern "C" __global__ __aicore__ void block_score_select(GM_ADDR q, GM_ADDR k, GM_ADDR tau,
                                                         GM_ADDR keep, GM_ADDR score,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(td, tiling);
    KernelBlockScoreSelect op;
    op.Init(q, k, tau, keep, score, &td);
    op.Process();
}
