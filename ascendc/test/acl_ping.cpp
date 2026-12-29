// 最小设备健康检查：aclInit -> malloc -> H2D -> D2H -> 比对，不含任何自定义算子
#include <acl/acl.h>
#include <cstdio>
#include <cstring>
#include <vector>

#define CK(x)                                                     \
    do {                                                          \
        auto _r = (x);                                            \
        if (_r != 0) {                                            \
            printf("FAIL %s -> %d\n", #x, (int)_r);                \
            return 1;                                             \
        }                                                         \
    } while (0)

int main()
{
    const size_t bytes = 1 << 20;
    std::vector<unsigned char> h(bytes, 0x5a);
    std::vector<unsigned char> g(bytes, 0);
    printf("aclInit...\n");
    CK(aclInit(nullptr));
    CK(aclrtSetDevice(0));
    aclrtStream s = nullptr;
    CK(aclrtCreateStream(&s));
    void* d = nullptr;
    CK(aclrtMalloc(&d, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CK(aclrtMemcpy(d, bytes, h.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CK(aclrtSynchronizeStream(s));
    CK(aclrtMemcpy(g.data(), bytes, d, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    bool ok = (memcmp(h.data(), g.data(), bytes) == 0);
    printf("roundtrip %s\n", ok ? "OK" : "MISMATCH");
    aclrtFree(d);
    aclrtDestroyStream(s);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
