// P2.3 v1：BlockScoreSelect 的 aclnn 调用与落盘
//
// 用法:
//   bs_select_test q.bin k.bin tau.bin Hq Hkv L D keep_out.bin score_out.bin
// 所有 .bin 为连续 row-major，fp16 输入、fp16 keep、fp32 score。

#include <acl/acl.h>
#include "aclnn_block_score_select.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                       \
    do {                                                               \
        auto _r = (x);                                                 \
        if (_r != 0) {                                                 \
            printf("FAIL %s -> %d\n", #x, (int)_r);                    \
            return 1;                                                  \
        }                                                              \
    } while (0)

static std::vector<uint8_t> ReadFile(const char* path, size_t bytes)
{
    std::vector<uint8_t> buf(bytes);
    FILE* f = fopen(path, "rb");
    if (f == nullptr) {
        printf("open %s failed\n", path);
        exit(2);
    }
    size_t n = fread(buf.data(), 1, bytes, f);
    fclose(f);
    if (n != bytes) {
        printf("read %s: got %zu want %zu\n", path, n, bytes);
        exit(2);
    }
    return buf;
}

static void WriteFile(const char* path, const void* data, size_t bytes)
{
    FILE* f = fopen(path, "wb");
    if (f == nullptr) {
        printf("open %s for write failed\n", path);
        exit(2);
    }
    fwrite(data, 1, bytes, f);
    fclose(f);
}

int main(int argc, char** argv)
{
    if (argc != 10) {
        printf("usage: %s q.bin k.bin tau.bin Hq Hkv L D keep_out.bin score_out.bin\n", argv[0]);
        return 2;
    }
    const int64_t Hq = atoll(argv[4]);
    const int64_t Hkv = atoll(argv[5]);
    const int64_t L = atoll(argv[6]);
    const int64_t D = atoll(argv[7]);
    const int64_t nBlk = (L + 127) / 128;

    size_t qBytes = (size_t)Hq * L * D * 2;
    size_t kBytes = (size_t)Hkv * L * D * 2;
    size_t tauBytes = (size_t)Hq * 2;
    size_t keepBytes = (size_t)Hq * nBlk * nBlk * 2;
    size_t scoreBytes = (size_t)Hq * nBlk * nBlk * 4;

    auto hq = ReadFile(argv[1], qBytes);
    auto hk = ReadFile(argv[2], kBytes);
    auto htau = ReadFile(argv[3], tauBytes);

    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));

    void* dq = nullptr;
    void* dk = nullptr;
    void* dtau = nullptr;
    void* dkeep = nullptr;
    void* dscore = nullptr;
    CHECK(aclrtMalloc(&dq, qBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dk, kBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dtau, tauBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkeep, keepBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dscore, scoreBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq, qBytes, hq.data(), qBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dk, kBytes, hk.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dtau, tauBytes, htau.data(), tauBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t qDims[3] = {Hq, L, D};
    int64_t kDims[3] = {Hkv, L, D};
    int64_t tauDims[1] = {Hq};
    int64_t oDims[3] = {Hq, nBlk, nBlk};
    aclTensor* tq = aclCreateTensor(qDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, qDims, 3, dq);
    aclTensor* tk = aclCreateTensor(kDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, kDims, 3, dk);
    aclTensor* ttau = aclCreateTensor(tauDims, 1, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, tauDims, 1, dtau);
    aclTensor* tkeep = aclCreateTensor(oDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, oDims, 3, dkeep);
    aclTensor* tscore = aclCreateTensor(oDims, 3, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, oDims, 3, dscore);

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    CHECK(aclnnBlockScoreSelectGetWorkspaceSize(tq, tk, ttau, tkeep, tscore, &wsSize, &exec));
    void* ws = nullptr;
    if (wsSize > 0) {
        CHECK(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK(aclnnBlockScoreSelect(ws, wsSize, exec, stream));
    CHECK(aclrtSynchronizeStream(stream));

    // BENCH=N：预热 1 次后连发 N 次，事件计时（不含 H2D/D2H 与进程启动）
    const char* benchEnv = getenv("BENCH");
    int benchIters = (benchEnv != nullptr) ? atoi(benchEnv) : 0;
    if (benchIters > 0) {
        aclnnBlockScoreSelect(ws, wsSize, exec, stream);
        aclrtSynchronizeStream(stream);
        aclrtEvent ev0 = nullptr;
        aclrtEvent ev1 = nullptr;
        aclrtCreateEvent(&ev0);
        aclrtCreateEvent(&ev1);
        aclrtRecordEvent(ev0, stream);
        for (int it = 0; it < benchIters; ++it) {
            aclnnBlockScoreSelect(ws, wsSize, exec, stream);
        }
        aclrtRecordEvent(ev1, stream);
        aclrtSynchronizeStream(stream);
        float ms = 0.0f;
        aclrtEventElapsedTime(&ms, ev0, ev1);
        printf("bench iters=%d total_ms=%.3f avg_ms=%.3f\n", benchIters, ms, ms / benchIters);
        aclrtDestroyEvent(ev0);
        aclrtDestroyEvent(ev1);
    }

    std::vector<uint8_t> hkeep(keepBytes);
    std::vector<uint8_t> hscore(scoreBytes);
    CHECK(aclrtMemcpy(hkeep.data(), keepBytes, dkeep, keepBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(hscore.data(), scoreBytes, dscore, scoreBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile(argv[8], hkeep.data(), keepBytes);
    WriteFile(argv[9], hscore.data(), scoreBytes);

    // 打印前若干块分数，便于快速确认非空
    const float* sc = reinterpret_cast<const float*>(hscore.data());
    printf("score[0][0][0..3]=%.6f %.6f %.6f %.6f\n", sc[0], sc[1], sc[2], sc[3]);
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(hkeep.data());
    printf("keep[0][0][0..7]=%u %u %u %u %u %u %u %u\n", kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7]);
    printf("OK\n");

    aclDestroyTensor(tq);
    aclDestroyTensor(tk);
    aclDestroyTensor(ttau);
    aclDestroyTensor(tkeep);
    aclDestroyTensor(tscore);
    aclrtFree(dq);
    aclrtFree(dk);
    aclrtFree(dtau);
    aclrtFree(dkeep);
    aclrtFree(dscore);
    if (ws != nullptr) {
        aclrtFree(ws);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
