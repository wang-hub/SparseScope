// 310B SFA 可靠计时：逐次 sync + 逐次校验返回码，避免 aclnn 批调用失真。
// 用法: sfa_bench q k v keep mask cfg out Hq Hkv L D [warmup] [iters]
#include <acl/acl.h>
#include "aclnn_sparse_flash_attention.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { auto _r=(x); if(_r!=0){ printf("FAIL %s -> %d\n", #x, (int)_r); return 1; } } while(0)

static std::vector<uint8_t> ReadFile(const char* p, size_t n)
{
    std::vector<uint8_t> b(n);
    FILE* f = fopen(p, "rb");
    if (!f) { printf("open %s failed\n", p); exit(2); }
    size_t g = fread(b.data(), 1, n, f);
    fclose(f);
    if (g != n) { printf("read %s got %zu want %zu\n", p, g, n); exit(2); }
    return b;
}

int main(int argc, char** argv)
{
    if (argc < 12) { printf("usage: %s q k v keep mask cfg out Hq Hkv L D [warmup] [iters]\n", argv[0]); return 2; }
    const int64_t Hq = atoll(argv[8]), Hkv = atoll(argv[9]), L = atoll(argv[10]), D = atoll(argv[11]);
    int warmup = (argc > 12) ? atoi(argv[12]) : 3;
    int iters  = (argc > 13) ? atoi(argv[13]) : 10;
    const int64_t nBlk = (L + 127) / 128;

    size_t qB = (size_t)Hq*L*D*2, kB = (size_t)Hkv*L*D*2;
    size_t keepB = (size_t)Hq*nBlk*nBlk*2, maskB = 128*128*4, cfgB = sizeof(int32_t);

    auto hq=ReadFile(argv[1],qB), hk=ReadFile(argv[2],kB), hv=ReadFile(argv[3],kB);
    auto hkeep=ReadFile(argv[4],keepB), hmask=ReadFile(argv[5],maskB), hcfg=ReadFile(argv[6],cfgB);

    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr; CHECK(aclrtCreateStream(&stream));
    void *dq=nullptr,*dk=nullptr,*dv=nullptr,*dkeep=nullptr,*dmask=nullptr,*dcfg=nullptr,*dout=nullptr;
    CHECK(aclrtMalloc(&dq,qB,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dk,kB,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dv,kB,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkeep,keepB,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dmask,maskB,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dcfg,cfgB,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dout,qB,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq,qB,hq.data(),qB,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dk,kB,hk.data(),kB,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dv,kB,hv.data(),kB,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dkeep,keepB,hkeep.data(),keepB,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dmask,maskB,hmask.data(),maskB,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dcfg,cfgB,hcfg.data(),cfgB,ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t qd[3]={Hq,L,D}, kd[3]={Hkv,L,D}, keepd[3]={Hq,nBlk,nBlk}, maskd[2]={128,128}, cfgd[1]={1};
    aclTensor* tq=aclCreateTensor(qd,3,ACL_FLOAT16,nullptr,0,ACL_FORMAT_ND,qd,3,dq);
    aclTensor* tk=aclCreateTensor(kd,3,ACL_FLOAT16,nullptr,0,ACL_FORMAT_ND,kd,3,dk);
    aclTensor* tv=aclCreateTensor(kd,3,ACL_FLOAT16,nullptr,0,ACL_FORMAT_ND,kd,3,dv);
    aclTensor* tkeep=aclCreateTensor(keepd,3,ACL_FLOAT16,nullptr,0,ACL_FORMAT_ND,keepd,3,dkeep);
    aclTensor* tmask=aclCreateTensor(maskd,2,ACL_FLOAT,nullptr,0,ACL_FORMAT_ND,maskd,2,dmask);
    aclTensor* tcfg=aclCreateTensor(cfgd,1,ACL_INT32,nullptr,0,ACL_FORMAT_ND,cfgd,1,dcfg);
    aclTensor* tout=aclCreateTensor(qd,3,ACL_FLOAT16,nullptr,0,ACL_FORMAT_ND,qd,3,dout);

    // ★ aclnn 执行器是一次性的：重复调用同一 exec 不会重跑 kernel。
    //   每次迭代都必须重新 GetWorkspaceSize，才能保证 kernel 真正执行。
    void* ws=nullptr; uint64_t wsCap=0;

    // 预热（每次新 exec + sync）
    for (int i=0;i<warmup;++i) {
        uint64_t wsSize=0; aclOpExecutor* exec=nullptr;
        aclnnStatus g=aclnnSparseFlashAttentionGetWorkspaceSize(tq,tk,tv,tkeep,tmask,tcfg,tout,&wsSize,&exec);
        if (g!=0) { printf("warmup gws rc=%d\n",(int)g); return 1; }
        if (wsSize>wsCap) { if(ws) aclrtFree(ws); CHECK(aclrtMalloc(&ws,wsSize,ACL_MEM_MALLOC_HUGE_FIRST)); wsCap=wsSize; }
        aclnnStatus r=aclnnSparseFlashAttention(ws,wsSize,exec,stream);
        aclrtSynchronizeStream(stream);
        if (r!=0) printf("warmup[%d] rc=%d msg=%s\n",i,(int)r,aclGetRecentErrMsg());
    }

    aclrtEvent e0=nullptr,e1=nullptr; aclrtCreateEvent(&e0); aclrtCreateEvent(&e1);
    double sum=0.0; int okc=0;
    for (int i=0;i<iters;++i) {
        uint64_t wsSize=0; aclOpExecutor* exec=nullptr;
        aclnnStatus g=aclnnSparseFlashAttentionGetWorkspaceSize(tq,tk,tv,tkeep,tmask,tcfg,tout,&wsSize,&exec);
        if (g!=0) { printf("iter[%d] gws rc=%d\n",i,(int)g); break; }
        if (wsSize>wsCap) { if(ws) aclrtFree(ws); CHECK(aclrtMalloc(&ws,wsSize,ACL_MEM_MALLOC_HUGE_FIRST)); wsCap=wsSize; }
        aclrtRecordEvent(e0,stream);
        aclnnStatus r=aclnnSparseFlashAttention(ws,wsSize,exec,stream);
        aclrtRecordEvent(e1,stream);
        aclrtSynchronizeStream(stream);
        float ms=0.f; aclrtEventElapsedTime(&ms,e0,e1);
        if (r==0) { sum+=ms; okc++; }
        if (i<3) printf("iter[%d] rc=%d ms=%.3f\n",i,(int)r,ms);
    }
    printf("bench L=%ld Hq=%ld Hkv=%ld D=%ld iters=%d ok=%d avg_ms=%.3f\n",
           (long)L,(long)Hq,(long)Hkv,(long)D,iters,okc, okc? sum/okc : -1.0);

    aclrtDestroyEvent(e0); aclrtDestroyEvent(e1);
    if (ws) aclrtFree(ws);
    aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize();
    return 0;
}
