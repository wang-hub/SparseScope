// 310B：sparse_flash_attention 的 aclnn 调用与落盘
//
// 用法:
//   sfa_test q.bin k.bin v.bin keep.bin mask.bin cfg.bin out.bin Hq Hkv L D
// 所有 .bin 为连续 row-major：q/k/v/keep/out 为 fp16，mask 为 fp32，cfg 为 int32。

#include <acl/acl.h>
#include "aclnn_sparse_flash_attention.h"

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
    if (argc != 12) {
        printf("usage: %s q k v keep mask cfg out Hq Hkv L D\n", argv[0]);
        return 2;
    }
    const int64_t Hq = atoll(argv[8]);
    const int64_t Hkv = atoll(argv[9]);
    const int64_t L = atoll(argv[10]);
    const int64_t D = atoll(argv[11]);
    const int64_t nBlk = (L + 127) / 128;

    size_t qBytes = (size_t)Hq * L * D * 2;
    size_t kBytes = (size_t)Hkv * L * D * 2;
    size_t keepBytes = (size_t)Hq * nBlk * nBlk * 2;
    size_t maskBytes = 128 * 128 * 4;
    size_t cfgBytes = sizeof(int32_t);

    auto hq = ReadFile(argv[1], qBytes);
    auto hk = ReadFile(argv[2], kBytes);
    auto hv = ReadFile(argv[3], kBytes);
    auto hkeep = ReadFile(argv[4], keepBytes);
    auto hmask = ReadFile(argv[5], maskBytes);
    auto hcfg = ReadFile(argv[6], cfgBytes);

    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));

    void* dq = nullptr;
    void* dk = nullptr;
    void* dv = nullptr;
    void* dkeep = nullptr;
    void* dmask = nullptr;
    void* dcfg = nullptr;
    void* dout = nullptr;
    CHECK(aclrtMalloc(&dq, qBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dk, kBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dv, kBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkeep, keepBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dmask, maskBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dcfg, cfgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dout, qBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq, qBytes, hq.data(), qBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dk, kBytes, hk.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dv, kBytes, hv.data(), kBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dkeep, keepBytes, hkeep.data(), keepBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dmask, maskBytes, hmask.data(), maskBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dcfg, cfgBytes, hcfg.data(), cfgBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t qDims[3] = {Hq, L, D};
    int64_t kDims[3] = {Hkv, L, D};
    int64_t keepDims[3] = {Hq, nBlk, nBlk};
    int64_t maskDims[2] = {128, 128};
    int64_t cfgDim[1] = {1};

    aclTensor* tq = aclCreateTensor(qDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, qDims, 3, dq);
    aclTensor* tk = aclCreateTensor(kDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, kDims, 3, dk);
    aclTensor* tv = aclCreateTensor(kDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, kDims, 3, dv);
    aclTensor* tkeep = aclCreateTensor(keepDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, keepDims, 3, dkeep);
    aclTensor* tmask = aclCreateTensor(maskDims, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, maskDims, 2, dmask);
    aclTensor* tcfg = aclCreateTensor(cfgDim, 1, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, cfgDim, 1, dcfg);
    aclTensor* tout = aclCreateTensor(qDims, 3, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, qDims, 3, dout);

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus gws = aclnnSparseFlashAttentionGetWorkspaceSize(tq, tk, tv, tkeep, tmask, tcfg, tout, &wsSize, &exec);
    if (gws != 0) {
        printf("GetWorkspaceSize rc=%d msg=%s\n", (int)gws, aclGetRecentErrMsg());
        return 1;
    }
    printf("wsSize=%llu\n", (unsigned long long)wsSize);
    void* ws = nullptr;
    if (wsSize > 0) {
        CHECK(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    aclnnStatus runRet = aclnnSparseFlashAttention(ws, wsSize, exec, stream);
    if (runRet != 0) {
        printf("aclnnRun rc=%d msg=%s\n", (int)runRet, aclGetRecentErrMsg());
    }
    aclError syncRet = aclrtSynchronizeStream(stream);
    if (syncRet != 0) {
        printf("SYNC_FAIL %d (dump anyway)\n", (int)syncRet);
    }

    // BENCH=N：预热 1 次后连发 N 次，事件计时（不含 H2D/D2H 与进程启动）
    const char* benchEnv = getenv("BENCH");
    int benchIters = (benchEnv != nullptr) ? atoi(benchEnv) : 0;
    if (benchIters > 0 && syncRet == 0) {
        aclnnSparseFlashAttention(ws, wsSize, exec, stream);
        aclrtSynchronizeStream(stream);
        aclrtEvent ev0 = nullptr;
        aclrtEvent ev1 = nullptr;
        aclrtCreateEvent(&ev0);
        aclrtCreateEvent(&ev1);
        aclrtRecordEvent(ev0, stream);
        for (int it = 0; it < benchIters; ++it) {
            aclnnSparseFlashAttention(ws, wsSize, exec, stream);
        }
        aclrtRecordEvent(ev1, stream);
        aclrtSynchronizeStream(stream);
        float ms = 0.0f;
        aclrtEventElapsedTime(&ms, ev0, ev1);
        printf("bench iters=%d total_ms=%.3f avg_ms=%.3f\n", benchIters, ms, ms / benchIters);
        aclrtDestroyEvent(ev0);
        aclrtDestroyEvent(ev1);
    }

    std::vector<uint8_t> hout(qBytes);
    aclError rc = aclrtMemcpy(hout.data(), qBytes, dout, qBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (rc != 0) {
        printf("COPY_FAIL %d\n", (int)rc);
    } else {
        WriteFile(argv[7], hout.data(), qBytes);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(hout.data());
        printf("out[0..3] bits=%04x %04x %04x %04x\n", p[0], p[1], p[2], p[3]);
    }
    printf("%s\n", syncRet == 0 ? "OK" : "PARTIAL");

    aclDestroyTensor(tq);
    aclDestroyTensor(tk);
    aclDestroyTensor(tv);
    aclDestroyTensor(tkeep);
    aclDestroyTensor(tmask);
    aclDestroyTensor(tcfg);
    aclDestroyTensor(tout);
    aclrtFree(dq);
    aclrtFree(dk);
    aclrtFree(dv);
    aclrtFree(dkeep);
    aclrtFree(dmask);
    aclrtFree(dcfg);
    aclrtFree(dout);
    if (ws != nullptr) {
        aclrtFree(ws);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (syncRet == 0) ? 0 : 1;
}
