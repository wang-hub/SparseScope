#!/usr/bin/env python3
"""BlockRerankSelect 的 python 侧 aclnn 调用（ctypes，无需编译 pybind 扩展）。

用法（板端容器内，需已 source set_env.sh 且 ASCEND_CUSTOM_OPP_PATH 指向安装目录）
    from p3_brs import BlockRerankSelect
    op = BlockRerankSelect()
    keep, score = op(q, k, cand, cfg)     # 张量都在 npu 上、连续
    # q (Hq,L,D) fp16 | k (Hkv,L,D) fp16 | cand (Hq,nQblk,nBlk) fp16 | cfg int32[2]
    # keep (Hq,nQblk,nBlk) fp16 | score 同形 fp32

aclnn 两段式调用（GetWorkspaceSize + Run）与 C++ 测试程序完全一致；
tensor 描述符每次调用重建（448 次/层量级，开销可忽略），避免跨调用持有 aclTensor。
"""
import ctypes
import os

import torch
import torch_npu  # noqa: F401

ACL_FLOAT = 0
ACL_FLOAT16 = 1
ACL_INT32 = 3
ACL_FORMAT_ND = 2
BLK = 128


def _find_lib():
    env = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    cands = [
        os.path.join(env, "op_api/lib/libcust_opapi.so"),
        os.path.join(env, "vendors/customize/op_api/lib/libcust_opapi.so"),
        "/root/p2_ascendc/install/vendors/customize/op_api/lib/libcust_opapi.so",
    ]
    for p in cands:
        if p and os.path.exists(p):
            return p
    raise RuntimeError("libcust_opapi.so not found (set ASCEND_CUSTOM_OPP_PATH)")


class BlockRerankSelect:
    def __init__(self, lib_path=None):
        self.lib = ctypes.CDLL(lib_path or _find_lib(), mode=ctypes.RTLD_GLOBAL)
        self.acl = ctypes.CDLL("libnnopbase.so", mode=ctypes.RTLD_GLOBAL)

        i64p = ctypes.POINTER(ctypes.c_int64)
        self.acl.aclCreateTensor.restype = ctypes.c_void_p
        self.acl.aclCreateTensor.argtypes = [
            i64p, ctypes.c_uint64, ctypes.c_int, i64p, ctypes.c_int64, ctypes.c_int,
            i64p, ctypes.c_uint64, ctypes.c_void_p]
        self.acl.aclDestroyTensor.restype = ctypes.c_int
        self.acl.aclDestroyTensor.argtypes = [ctypes.c_void_p]

        vp = ctypes.c_void_p
        self.lib.aclnnBlockRerankSelectGetWorkspaceSize.restype = ctypes.c_int
        self.lib.aclnnBlockRerankSelectGetWorkspaceSize.argtypes = [
            vp, vp, vp, vp, vp, vp, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(vp)]
        self.lib.aclnnBlockRerankSelect.restype = ctypes.c_int
        self.lib.aclnnBlockRerankSelect.argtypes = [
            vp, ctypes.c_uint64, vp, vp]

    def _mk(self, t, dt):
        if not t.is_contiguous():
            raise ValueError("tensor must be contiguous")
        dims = (ctypes.c_int64 * t.dim())(*t.shape)
        return self.acl.aclCreateTensor(dims, t.dim(), dt, None, 0, ACL_FORMAT_ND,
                                        dims, t.dim(), ctypes.c_void_p(t.data_ptr()))

    def __call__(self, q, k, cand, cfg, out=None):
        hq, L, D = q.shape
        hkv = k.shape[0]
        if hq % hkv != 0:
            raise ValueError(f"hq={hq} 不能被 hkv={hkv} 整除")
        # group=8 时第 8 个槽位（行 120..127）块分有已知确定性偏差，见
        # experiments/EXP-20261127-07_p2_dens_sweep/BRS_GROUP8_LIMIT.md
        # 修复后（CombinedG8）可用 P3_BRS_ALLOW_G8=1 放开做验证
        if hq // hkv > 7 and os.environ.get("P3_BRS_ALLOW_G8", "") != "1":
            raise NotImplementedError(
                f"group={hq // hkv} > 7：BRS kernel 第 8 槽位未验证，请改用 PyRerank 路径"
                "（验证修复版可设 P3_BRS_ALLOW_G8=1）")
        nblk = (L + BLK - 1) // BLK
        if out is None:
            keep = torch.empty((hq, nblk, nblk), dtype=torch.float16, device=q.device)
            score = torch.empty((hq, nblk, nblk), dtype=torch.float32, device=q.device)
        else:
            keep, score = out
        ts = [self._mk(q, ACL_FLOAT16), self._mk(k, ACL_FLOAT16),
              self._mk(cand, ACL_FLOAT16), self._mk(cfg, ACL_INT32),
              self._mk(keep, ACL_FLOAT16), self._mk(score, ACL_FLOAT)]
        try:
            ws = ctypes.c_uint64(0)
            ex = ctypes.c_void_p()
            rc = self.lib.aclnnBlockRerankSelectGetWorkspaceSize(
                *ts, ctypes.byref(ws), ctypes.byref(ex))
            if rc != 0:
                raise RuntimeError(f"GetWorkspaceSize rc={rc}")
            buf = None
            ptr = None
            if ws.value:
                buf = torch.empty(ws.value, dtype=torch.uint8, device=q.device)
                ptr = ctypes.c_void_p(buf.data_ptr())
            stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            rc = self.lib.aclnnBlockRerankSelect(ptr, ws.value, ex, stream)
            if rc != 0:
                raise RuntimeError(f"BlockRerankSelect rc={rc}")
        finally:
            for t in ts:
                self.acl.aclDestroyTensor(t)
        return keep, score
