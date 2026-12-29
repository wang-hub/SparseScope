// P3 v1：BlockRerankSelect 的 aclnn 调用与落盘
//
// 用法:
//   brs_test q.bin k.bin cand.bin cfg.bin Hq Hkv L D keep_out.bin score_out.bin
// 所有 .bin 为连续 row-major：q/k/cand/keep 为 fp16，cfg 为 int32[2]，score 为 fp32。

#include <acl/acl.h>
#include "aclnn_block_rerank_select.h"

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
    if (argc != 11) {
        printf("usage: %s q k cand cfg Hq Hkv L D keep_out score_out\n", argv[0]);
        return 2;
    }
    const int64_t Hq = atoll(argv[5]);
    const int64_t Hkv = atoll(argv[6]);
    const int64_t L = atoll(argv[7]);
    const int64_t D = atoll(argv[8]);
    const int64_t nBlk = (L + 127) / 128;

    size_t qBytes = (size_t)Hq * L * D * 2;
    size_t kBytes = (size_t)Hkv * L * D * 2;
    size_t cBytes = (size_t)Hq * nBlk * nBlk * 2;
    size_t sBytes = (size_t)Hq * nBlk * nBlk * 4;
    size_t cfgBytes = 2 * sizeof(int32_t);

    auto hq = ReadFile(argv[1], qBytes);
    auto hk = ReadFile(argv[2], kBytes);
    auto hc = ReadFile(argv[3], cBytes);
    auto hcfg = ReadFile(argv[4], cfgBytes);

    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));

    void* dq = nullptr;
    void* dk = nullptr;
    void* dc = nullptr;
    void* dcfg = nullptr;
    void* dkeep = nullptr;
    void* dscore = nullptr;
    CHECK(aclrtMalloc(&dq, qBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dk, kBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dc, cBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dcfg, cfgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkeep, cBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dscore, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq, qBytes, hq.data(), qBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dk, kBytes, hk.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dc, cBytes, hc.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dcfg, cfgBytes, hcfg.data(), cfgBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t qDims[3] = {Hq, L, D};
    int64_t kDims[3] = {Hkv, L, D};
    int64_t oDims[3] = {Hq, nBlk, nBlk};
    int64_t cfgDims[1] = {2};
    aclTensor* tq = aclCreateTensor(qDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, qDims, 3, dq);
    aclTensor* tk = aclCreateTensor(kDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, kDims, 3, dk);
    aclTensor* tc = aclCreateTensor(oDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, oDims, 3, dc);
    aclTensor* tcfg = aclCreateTensor(cfgDims, 1, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, cfgDims, 1, dcfg);
    aclTensor* tkeep = aclCreateTensor(oDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, oDims, 3, dkeep);
    aclTensor* tscore = aclCreateTensor(oDims, 3, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, oDims, 3, dscore);

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus gws = aclnnBlockRerankSelectGetWorkspaceSize(tq, tk, tc, tcfg, tkeep, tscore,
                                                             &wsSize, &exec);
    if (gws != 0) {
        printf("GetWorkspaceSize rc=%d msg=%s\n", (int)gws, aclGetRecentErrMsg());
        return 1;
    }
    printf("wsSize=%llu\n", (unsigned long long)wsSize);
    void* ws = nullptr;
    if (wsSize > 0) {
        CHECK(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    aclnnStatus runRet = aclnnBlockRerankSelect(ws, wsSize, exec, stream);
    if (runRet != 0) {
        printf("aclnnRun rc=%d msg=%s\n", (int)runRet, aclGetRecentErrMsg());
    }
    aclError syncRet = aclrtSynchronizeStream(stream);
    if (syncRet != 0) {
        printf("SYNC_FAIL %d (dump anyway)\n", (int)syncRet);
    }

    // BENCH=N：预热 1 次后连发 N 次，事件计时
    const char* benchEnv = getenv("BENCH");
    int benchIters = (benchEnv != nullptr) ? atoi(benchEnv) : 0;
    if (benchIters > 0 && syncRet == 0) {
        aclnnBlockRerankSelect(ws, wsSize, exec, stream);
        aclrtSynchronizeStream(stream);
        aclrtEvent ev0 = nullptr;
        aclrtEvent ev1 = nullptr;
        aclrtCreateEvent(&ev0);
        aclrtCreateEvent(&ev1);
        aclrtRecordEvent(ev0, stream);
        for (int it = 0; it < benchIters; ++it) {
            aclnnBlockRerankSelect(ws, wsSize, exec, stream);
        }
        aclrtRecordEvent(ev1, stream);
        aclrtSynchronizeStream(stream);
        float ms = 0.0f;
        aclrtEventElapsedTime(&ms, ev0, ev1);
        printf("bench iters=%d total_ms=%.3f avg_ms=%.3f\n", benchIters, ms, ms / benchIters);
        aclrtDestroyEvent(ev0);
        aclrtDestroyEvent(ev1);
    }

    std::vector<uint8_t> hkeep(cBytes);
    std::vector<uint8_t> hscore(sBytes);
    CHECK(aclrtMemcpy(hkeep.data(), cBytes, dkeep, cBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(hscore.data(), sBytes, dscore, sBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile(argv[9], hkeep.data(), cBytes);
    WriteFile(argv[10], hscore.data(), sBytes);

    const float* sc = reinterpret_cast<const float*>(hscore.data());
    printf("score[0][0][0..3]=%.6f %.6f %.6f %.6f\n", sc[0], sc[1], sc[2], sc[3]);
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(hkeep.data());
    printf("keep[0][0][0..7]=%u %u %u %u %u %u %u %u\n", kp[0], kp[1], kp[2], kp[3], kp[4], kp[5],
           kp[6], kp[7]);
    printf("%s\n", syncRet == 0 ? "OK" : "PARTIAL");

    aclDestroyTensor(tq);
    aclDestroyTensor(tk);
    aclDestroyTensor(tc);
    aclDestroyTensor(tcfg);
    aclDestroyTensor(tkeep);
    aclDestroyTensor(tscore);
    aclrtFree(dq);
    aclrtFree(dk);
    aclrtFree(dc);
    aclrtFree(dcfg);
    aclrtFree(dkeep);
    aclrtFree(dscore);
    if (ws != nullptr) {
        aclrtFree(ws);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (syncRet == 0) ? 0 : 1;
}
