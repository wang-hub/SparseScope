// P2.3 冒烟：310P(dav_m200) 低层 Cube 通路验证
//
//   s1 = a @ bnk^T   bnk 为 [N, K] 连续 ND（= FA 里 S = Q @ K^T 的形态）
//   s2 = a @ bkn     bkn 为 [K, N] 连续 ND
//
// 固定 128x128x128 fp16 输入，fp32 输出，仅 core0 执行。
// 数据通路：GM ->(Nd2Nz)-> L1 ->(LoadData2DParams)-> L0A/L0B -> Mmad -> L0C
//           ->(DataCopy BLOCK_MODE_MATRIX)-> UB -> GM
//
// cfg (int32[1]) 语义：
//   0        两路都跑
//   10       只跑 s2（bkn 通路）
//   20       只跑 s1（bnk 通路）
//   98       入口级空内核（不读 tiling、不分配 buffer）
//   99       只读 tiling
//   100+k    只跑第 k 段（分段二分，用于定位非法指令）：
//              0 = LoadL1(A)
//              1 = +LoadA (L1->L0A)
//              2 = +LoadL1(B) +LoadBBkn (L1->L0B)
//              3 = +Mmad(m=n=k=128)
//              4 = +L0C->UB
//              5 = +UB->GM   (== 完整 s2)
//              6 = Mmad(m=n=k=16) 变体，验证 m/n/k 是否为元素数
// 结果统一落到 s2，用于分段调试。
//
// 注意：kernel 入口参数顺序必须与 OpDef 声明一致（先全部输入、再全部输出、
// 最后 workspace/tiling）。此处输入为 a,bkn,bnk,cfg，输出为 s1,s2。

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t TILE = 128;
constexpr uint32_t NELEM = (uint32_t)TILE * (uint32_t)TILE;
constexpr uint32_t FRACTAL = 16;
constexpr uint32_t FRAC_ELEMS = FRACTAL * FRACTAL;
constexpr uint32_t NFRAC = (uint32_t)TILE / FRACTAL;
}  // namespace

class KernelCubeMm {
public:
    __aicore__ inline KernelCubeMm() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR bkn, GM_ADDR bnk, GM_ADDR cfg, GM_ADDR s1, GM_ADDR s2)
    {
        aGm_.SetGlobalBuffer((__gm__ half*)a, NELEM);
        bknGm_.SetGlobalBuffer((__gm__ half*)bkn, NELEM);
        bnkGm_.SetGlobalBuffer((__gm__ half*)bnk, NELEM);
        s1Gm_.SetGlobalBuffer((__gm__ float*)s1, NELEM);
        s2Gm_.SetGlobalBuffer((__gm__ float*)s2, NELEM);
        cfgGm_.SetGlobalBuffer((__gm__ int32_t*)cfg, 1);

        pipe_.InitBuffer(l1ABuf_, NELEM * sizeof(half));
        pipe_.InitBuffer(l1BBuf_, NELEM * sizeof(half));
        pipe_.InitBuffer(l0aBuf_, NELEM * sizeof(half));
        pipe_.InitBuffer(l0bBuf_, NELEM * sizeof(half));
        pipe_.InitBuffer(l0cBuf_, NELEM * sizeof(float));
        pipe_.InitBuffer(ubBuf_, NELEM * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() != 0) {
            return;
        }
        int32_t cfg = cfgGm_.GetValue(0);
        if (cfg >= 100) {
            RunStage(cfg - 100);
            return;
        }
        // cfg=40：验证 P 矩阵通路 L1(NZ) -> UB -> L1(NZ) -> L0A -> Mmad
        // 310P 上 UB->L1 只有线性 copy（copy_ubuf_to_cbuf），没有 Nd2Nz 版本，
        // 所以 P 必须在 UB 里就已经是 L1/L0A 需要的 NZ 序（L0C->UB 直出即为 NZ）。
        if (cfg == 40) {
            LoadL1(l1ABuf_, aGm_);
            L1ToUbToL1(l1ABuf_);
            LoadL1(l1BBuf_, bnkGm_);
            Matmul(0, true);
            Store(s1Gm_);
            return;
        }

        bool doS1 = true;
        bool doS2 = true;
        int32_t recipe = cfg;
        if (cfg >= 20 && cfg <= 27) {
            doS2 = false;
            recipe = cfg - 20;
        } else if (cfg >= 10 && cfg <= 17) {
            doS1 = false;
            recipe = cfg - 10;
        }

        if (doS1) {
            LoadL1(l1ABuf_, aGm_);
            LoadL1(l1BBuf_, bnkGm_);
            Matmul(recipe, true);
            Store(s1Gm_);
            PipeBarrier<PIPE_ALL>();
        }
        if (doS2) {
            LoadL1(l1ABuf_, aGm_);
            LoadL1(l1BBuf_, bknGm_);
            Matmul(recipe, false);
            Store(s2Gm_);
        }
    }

private:
    // GM(ND) -> L1(NZ)：Nd2Nz，结果为 [k1][row][16]
    __aicore__ inline void LoadL1(TBuf<TPosition::A1>& buf, const GlobalTensor<half>& src)
    {
        LocalTensor<half> dst = buf.Get<half>();
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = (uint16_t)TILE;
        p.dValue = (uint16_t)TILE;
        p.srcNdMatrixStride = 0;
        p.srcDValue = (uint16_t)TILE;
        p.dstNzC0Stride = (uint16_t)TILE;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        DataCopy(dst, src, p);
        PipeBarrier<PIPE_ALL>();
    }

    // L1(NZ) -> UB -> L1(NZ)：验证 UB->L1 线性通路（P 矩阵回灌 Cube 的唯一可行路径）
    __aicore__ inline void L1ToUbToL1(TBuf<TPosition::A1>& buf)
    {
        LocalTensor<half> l1 = buf.Get<half>();
        LocalTensor<half> ub = ubBuf_.Get<half>();
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = (uint16_t)(NELEM * sizeof(half) / 32);
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopy(ub, l1, cp);
        PipeBarrier<PIPE_ALL>();
        DataCopy(l1, ub, cp);
        PipeBarrier<PIPE_ALL>();
    }

    // A: L1[k1][m][16] -> L0A[m1][k1]，每个 m1 取 NFRAC 个 k1 fractal（srcStride=NFRAC）
    __aicore__ inline void LoadA()
    {
        LocalTensor<half> a1 = l1ABuf_.Get<half>();
        LocalTensor<half> a2 = l0aBuf_.Get<half>();
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = (uint16_t)NFRAC;
        p.dstGap = 0;
        p.ifTranspose = false;
        p.sid = 0;
        p.addrMode = 0;
        for (uint32_t m1 = 0; m1 < NFRAC; ++m1) {
            LoadData(a2[m1 * NFRAC * FRAC_ELEMS], a1[m1 * FRAC_ELEMS], p);
        }
    }

    // B: L1[n1][k][16] -> L0B[k1][n1]，按 k1 循环、srcStride=NFRAC 跨 n1、fractal 内转置
    __aicore__ inline void LoadBBkn()
    {
        LocalTensor<half> b1 = l1BBuf_.Get<half>();
        LocalTensor<half> b2 = l0bBuf_.Get<half>();
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = (uint16_t)NFRAC;
        p.dstGap = 0;
        p.ifTranspose = true;
        p.sid = 0;
        p.addrMode = 0;
        for (uint32_t k1 = 0; k1 < NFRAC; ++k1) {
            LoadData(b2[k1 * NFRAC * FRAC_ELEMS], b1[k1 * FRAC_ELEMS], p);
        }
    }

    // B=[N,K] 装载配方（cfg 扫描定稿）：srcStride=1、fractal 内不转置，
    // 每次跨 2048 元素（= 4KB = 8 个 fractal）取下一个 n1 块。
    __aicore__ inline void LoadBBnk(int32_t cfg)
    {
        (void)cfg;
        LocalTensor<half> b1 = l1BBuf_.Get<half>();
        LocalTensor<half> b2 = l0bBuf_.Get<half>();
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)NFRAC;
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        p.sid = 0;
        p.addrMode = 0;
        constexpr uint32_t STEP = 2048;
        for (uint32_t i = 0; i < NFRAC; ++i) {
            LoadData(b2[i * STEP], b1[i * STEP], p);
        }
    }

    __aicore__ inline void Matmul(int32_t cfg, bool isS1)
    {
        LoadA();
        if (isS1) {
            LoadBBnk(cfg);
        } else {
            LoadBBkn();
        }

        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> c = l0cBuf_.Get<float>();
        MmadParams mp;
        mp.m = (uint16_t)TILE;
        mp.n = (uint16_t)TILE;
        mp.k = (uint16_t)TILE;
        mp.isBias = false;
        mp.cmatrixInitVal = true;
        mp.cmatrixSource = false;
        mp.unitFlag = 0;
        Mmad(c, l0aBuf_.Get<half>(), l0bBuf_.Get<half>(), mp);

        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> ub = ubBuf_.Get<float>();
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = (uint16_t)(NELEM * sizeof(float) / 1024);  // matrix 模式以 1KB 为单位
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopyEnhancedParams ep;
        ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(ub, c, cp, ep);
    }

    __aicore__ inline void Store(const GlobalTensor<float>& dst)
    {
        PipeBarrier<PIPE_ALL>();
        LocalTensor<float> ub = ubBuf_.Get<float>();
        DataCopy(dst, ub, NELEM);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void MmadOnly(uint16_t mnk)
    {
        LocalTensor<float> c = l0cBuf_.Get<float>();
        MmadParams mp;
        mp.m = mnk;
        mp.n = mnk;
        mp.k = mnk;
        mp.isBias = false;
        mp.cmatrixInitVal = true;
        mp.cmatrixSource = false;
        mp.unitFlag = 0;
        Mmad(c, l0aBuf_.Get<half>(), l0bBuf_.Get<half>(), mp);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void L0cToUb()
    {
        LocalTensor<float> c = l0cBuf_.Get<float>();
        LocalTensor<float> ub = ubBuf_.Get<float>();
        DataCopyParams cp;
        cp.blockCount = 1;
        cp.blockLen = (uint16_t)(NELEM * sizeof(float) / 1024);
        cp.srcStride = 0;
        cp.dstStride = 0;
        DataCopyEnhancedParams ep;
        ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(ub, c, cp, ep);
    }

    // 分段调试：只跑到第 stage 段，结果统一写 s2
    __aicore__ inline void RunStage(int32_t stage)
    {
        if (stage == 90) {
            return;  // 空内核：只验证 launch/tiling/参数
        }
        if (stage == 91) {
            Store(s2Gm_);  // 只验证 UB->GM
            return;
        }
        if (stage == 92) {
            LoadL1(l1ABuf_, aGm_);  // 只验证 GM->L1 Nd2Nz
            return;
        }
        LoadL1(l1ABuf_, aGm_);
        if (stage >= 1) {
            LoadA();
        }
        if (stage >= 2) {
            LoadL1(l1BBuf_, bknGm_);
            LoadBBkn();
        }
        if (stage >= 3) {
            MmadOnly(stage == 6 ? (uint16_t)16 : (uint16_t)TILE);
        }
        if (stage >= 4 && stage != 6) {
            L0cToUb();
        }
        Store(s2Gm_);
    }

    TPipe pipe_;
    TBuf<TPosition::A1> l1ABuf_;
    TBuf<TPosition::A1> l1BBuf_;
    TBuf<TPosition::A2> l0aBuf_;
    TBuf<TPosition::B2> l0bBuf_;
    TBuf<TPosition::CO1> l0cBuf_;
    TBuf<TPosition::VECCALC> ubBuf_;

    GlobalTensor<half> aGm_;
    GlobalTensor<half> bknGm_;
    GlobalTensor<half> bnkGm_;
    GlobalTensor<float> s1Gm_;
    GlobalTensor<float> s2Gm_;
    GlobalTensor<int32_t> cfgGm_;
};

extern "C" __global__ __aicore__ void cube_mm(GM_ADDR a, GM_ADDR bkn, GM_ADDR bnk, GM_ADDR cfg,
                                             GM_ADDR s1, GM_ADDR s2, GM_ADDR workspace, GM_ADDR tiling)
{
    // 入口级隔离档：在 Init（含 6 个 InitBuffer）之前就返回，用于区分
    //   cfg=98 纯 launch（不读 tiling、不分配任何 buffer）
    //   cfg=99 只读 tiling
    GlobalTensor<int32_t> cfgG;
    cfgG.SetGlobalBuffer((__gm__ int32_t*)cfg, 1);
    int32_t c = cfgG.GetValue(0);
    if (c == 98) {
        return;
    }
    if (c == 99) {
        GET_TILING_DATA(td, tiling);
        (void)td;
        return;
    }

    GET_TILING_DATA(td, tiling);
    (void)td;
    KernelCubeMm op;
    op.Init(a, bkn, bnk, cfg, s1, s2);
    op.Process();
}
