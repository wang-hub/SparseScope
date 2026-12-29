#!/usr/bin/env python3
"""SparseFlashAttn 的 python 侧 aclnn 调用（ctypes，无需编译 pybind 扩展）。

用法（板端容器内，需已 source set_env.sh 且 ASCEND_CUSTOM_OPP_PATH 指向安装目录）
    from p3_sfa import SparseFlashAttn
    op = SparseFlashAttn()
    out = op(q, k, v, keep, mask, cfg)
    # q (Hq,L,D) fp16 | k/v (Hkv,L,D) fp16 | keep (Hq,nBlk,nBlk) fp16
    # mask (128,128) fp32 块内因果 | cfg int32[1]（0=按 keep，1=稠密因果，2=全双向）
    # out (Hq,L,D) fp16

与 p3_brs.py 同一套 aclnn 两段式调用；tensor 描述符每次重建（28 次/层量级，可忽略）。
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


class SparseFlashAttn:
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
        self.lib.aclnnSparseFlashAttnGetWorkspaceSize.restype = ctypes.c_int
        self.lib.aclnnSparseFlashAttnGetWorkspaceSize.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(vp)]
        self.lib.aclnnSparseFlashAttn.restype = ctypes.c_int
        self.lib.aclnnSparseFlashAttn.argtypes = [vp, ctypes.c_uint64, vp, vp]

    def _mk(self, t, dt):
        if not t.is_contiguous():
            raise ValueError("tensor must be contiguous")
        dims = (ctypes.c_int64 * t.dim())(*t.shape)
        return self.acl.aclCreateTensor(dims, t.dim(), dt, None, 0, ACL_FORMAT_ND,
                                        dims, t.dim(), ctypes.c_void_p(t.data_ptr()))

    def __call__(self, q, k, v, keep, mask, cfg, out=None):
        if out is None:
            out = torch.empty_like(q)
        ts = [self._mk(q, ACL_FLOAT16), self._mk(k, ACL_FLOAT16), self._mk(v, ACL_FLOAT16),
              self._mk(keep, ACL_FLOAT16), self._mk(mask, ACL_FLOAT),
              self._mk(cfg, ACL_INT32), self._mk(out, ACL_FLOAT16)]
        try:
            ws = ctypes.c_uint64(0)
            ex = ctypes.c_void_p()
            rc = self.lib.aclnnSparseFlashAttnGetWorkspaceSize(
                *ts, ctypes.byref(ws), ctypes.byref(ex))
            if rc != 0:
                raise RuntimeError(f"GetWorkspaceSize rc={rc}")
            buf = None
            ptr = None
            if ws.value:
                buf = torch.empty(ws.value, dtype=torch.uint8, device=q.device)
                ptr = ctypes.c_void_p(buf.data_ptr())
            stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            rc = self.lib.aclnnSparseFlashAttn(ptr, ws.value, ex, stream)
            if rc != 0:
                raise RuntimeError(f"SparseFlashAttn rc={rc}")
        finally:
            for t in ts:
                self.acl.aclDestroyTensor(t)
        return out
