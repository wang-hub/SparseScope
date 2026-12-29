// P2.3 冒烟：CubeMm 的 aclnn 调用与落盘
// 用法: cube_mm_test a.bin bkn.bin bnk.bin s1_out.bin s2_out.bin [cfg]

#include <acl/acl.h>
#include "aclnn_cube_mm.h"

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
    if (argc != 6 && argc != 7) {
        printf("usage: %s a.bin bkn.bin bnk.bin s1_out.bin s2_out.bin [cfg]\n", argv[0]);
        return 2;
    }
    int32_t cfg = (argc == 7) ? (int32_t)atoi(argv[6]) : 0;
    const int64_t N = 128;
    size_t inBytes = (size_t)N * N * 2;
    size_t outBytes = (size_t)N * N * 4;
    size_t cfgBytes = sizeof(int32_t);

    auto ha = ReadFile(argv[1], inBytes);
    auto hbkn = ReadFile(argv[2], inBytes);
    auto hbnk = ReadFile(argv[3], inBytes);

    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));

    void* da = nullptr;
    void* dbkn = nullptr;
    void* dbnk = nullptr;
    void* ds1 = nullptr;
    void* ds2 = nullptr;
    void* dcfg = nullptr;
    CHECK(aclrtMalloc(&da, inBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dbkn, inBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dbnk, inBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&ds1, outBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&ds2, outBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dcfg, cfgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(da, inBytes, ha.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dbkn, inBytes, hbkn.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dbnk, inBytes, hbnk.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dcfg, cfgBytes, &cfg, cfgBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t dims[2] = {N, N};
    int64_t cfgDim[1] = {1};
    aclTensor* ta = aclCreateTensor(dims, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dims, 2, da);
    aclTensor* tbkn = aclCreateTensor(dims, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dims, 2, dbkn);
    aclTensor* tbnk = aclCreateTensor(dims, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dims, 2, dbnk);
    aclTensor* tcfg = aclCreateTensor(cfgDim, 1, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, cfgDim, 1, dcfg);
    aclTensor* ts1 = aclCreateTensor(dims, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, dims, 2, ds1);
    aclTensor* ts2 = aclCreateTensor(dims, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, dims, 2, ds2);

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    CHECK(aclnnCubeMmGetWorkspaceSize(ta, tbkn, tbnk, tcfg, ts1, ts2, &wsSize, &exec));
    printf("wsSize=%llu\n", (unsigned long long)wsSize);
    void* ws = nullptr;
    if (wsSize > 0) {
        CHECK(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK(aclnnCubeMm(ws, wsSize, exec, stream));
    aclError syncRet = aclrtSynchronizeStream(stream);
    if (syncRet != 0) {
        printf("SYNC_FAIL %d (dump anyway)\n", (int)syncRet);
    }

    std::vector<uint8_t> hs1(outBytes);
    std::vector<uint8_t> hs2(outBytes);
    aclError r1 = aclrtMemcpy(hs1.data(), outBytes, ds1, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclError r2 = aclrtMemcpy(hs2.data(), outBytes, ds2, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (r1 != 0 || r2 != 0) {
        printf("COPY_FAIL %d %d\n", (int)r1, (int)r2);
    } else {
        WriteFile(argv[4], hs1.data(), outBytes);
        WriteFile(argv[5], hs2.data(), outBytes);
        const float* p1 = reinterpret_cast<const float*>(hs1.data());
        const float* p2 = reinterpret_cast<const float*>(hs2.data());
        printf("s1[0..3]=%.5f %.5f %.5f %.5f\n", p1[0], p1[1], p1[2], p1[3]);
        printf("s2[0..3]=%.5f %.5f %.5f %.5f\n", p2[0], p2[1], p2[2], p2[3]);
    }
    printf("%s\n", syncRet == 0 ? "OK" : "PARTIAL");

    aclDestroyTensor(ta);
    aclDestroyTensor(tbkn);
    aclDestroyTensor(tbnk);
    aclDestroyTensor(tcfg);
    aclDestroyTensor(ts1);
    aclDestroyTensor(ts2);
    aclrtFree(da);
    aclrtFree(dbkn);
    aclrtFree(dbnk);
    aclrtFree(ds1);
    aclrtFree(ds2);
    aclrtFree(dcfg);
    if (ws != nullptr) {
        aclrtFree(ws);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (syncRet == 0) ? 0 : 1;
}
