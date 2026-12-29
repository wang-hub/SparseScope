#!/usr/bin/env python3
"""BlockScoreSelect（stage1：块打分 + 选择融合）的 python 侧 aclnn 调用。

用法（板端容器内，需已 source set_env.sh 且 ASCEND_CUSTOM_OPP_PATH 指向安装目录）
    from p3_bss import BlockScoreSelect
    op = BlockScoreSelect()
    keep, score = op(q, k, tau)      # 张量都在 npu 上、连续
    # q (Hq,L,D) fp16 | k (Hkv,L,D) fp16 | tau (Hq,) fp16
    # keep (Hq,nBlk,nBlk) fp16 | score (Hq,nBlk,nBlk) fp32

与 p3_brs.py / p3_sfa.py 同一套 aclnn 两段式调用。

与另两个封装的区别：libcust_opapi.so 的搜索支持 **冒号分隔的多根目录**。
三个算子装在三个独立 install 根下，各自都叫 libcust_opapi.so，靠「该库是否导出
目标 aclnn 符号」来认领，避免同名库互相遮蔽（见 p0_3_online.sh）。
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

ROOTS_FALLBACK = [
    "/root/p2_ascendc/install_bss/vendors/customize",
    "/root/p2_ascendc/install/vendors/customize",
    "/root/p2_ascendc/install_sfa/vendors/customize",
]


def candidate_paths(roots=None):
    if roots:
        rs = list(roots)
    else:
        rs = [p for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if p]
    rs += [r for r in ROOTS_FALLBACK if r not in rs]
    out = []
    for r in rs:
        r = r.rstrip("/")
        out.append(os.path.join(r, "op_api/lib/libcust_opapi.so"))
        out.append(os.path.join(r, "vendors/customize/op_api/lib/libcust_opapi.so"))
    return out


def find_lib(symbol):
    """返回导出 symbol 的第一个 libcust_opapi.so；同名库按符号认领。"""
    seen = set()
    for p in candidate_paths():
        if p in seen or not os.path.exists(p):
            continue
        seen.add(p)
        try:
            lib = ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            getattr(lib, symbol)
            return p
        except (OSError, AttributeError):
            continue
    raise RuntimeError(
        f"no libcust_opapi.so exporting {symbol}; "
        "set ASCEND_CUSTOM_OPP_PATH to colon-separated install roots")


class BlockScoreSelect:
    def __init__(self, lib_path=None):
        self.lib = ctypes.CDLL(lib_path or find_lib("aclnnBlockScoreSelectGetWorkspaceSize"),
                               mode=ctypes.RTLD_GLOBAL)
        self.acl = ctypes.CDLL("libnnopbase.so", mode=ctypes.RTLD_GLOBAL)

        i64p = ctypes.POINTER(ctypes.c_int64)
        self.acl.aclCreateTensor.restype = ctypes.c_void_p
        self.acl.aclCreateTensor.argtypes = [
            i64p, ctypes.c_uint64, ctypes.c_int, i64p, ctypes.c_int64, ctypes.c_int,
            i64p, ctypes.c_uint64, ctypes.c_void_p]
        self.acl.aclDestroyTensor.restype = ctypes.c_int
        self.acl.aclDestroyTensor.argtypes = [ctypes.c_void_p]

        vp = ctypes.c_void_p
        self.lib.aclnnBlockScoreSelectGetWorkspaceSize.restype = ctypes.c_int
        self.lib.aclnnBlockScoreSelectGetWorkspaceSize.argtypes = [
            vp, vp, vp, vp, vp, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(vp)]
        self.lib.aclnnBlockScoreSelect.restype = ctypes.c_int
        self.lib.aclnnBlockScoreSelect.argtypes = [vp, ctypes.c_uint64, vp, vp]

    def _mk(self, t, dt):
        if not t.is_contiguous():
            raise ValueError("tensor must be contiguous")
        dims = (ctypes.c_int64 * t.dim())(*t.shape)
        return self.acl.aclCreateTensor(dims, t.dim(), dt, None, 0, ACL_FORMAT_ND,
                                        dims, t.dim(), ctypes.c_void_p(t.data_ptr()))

    def __call__(self, q, k, tau, out=None):
        hq, L, _ = q.shape
        nblk = (L + BLK - 1) // BLK
        if out is None:
            keep = torch.empty((hq, nblk, nblk), dtype=torch.float16, device=q.device)
            score = torch.empty((hq, nblk, nblk), dtype=torch.float32, device=q.device)
        else:
            keep, score = out
        ts = [self._mk(q, ACL_FLOAT16), self._mk(k, ACL_FLOAT16),
              self._mk(tau, ACL_FLOAT16),
              self._mk(keep, ACL_FLOAT16), self._mk(score, ACL_FLOAT)]
        try:
            ws = ctypes.c_uint64(0)
            ex = ctypes.c_void_p()
            rc = self.lib.aclnnBlockScoreSelectGetWorkspaceSize(
                *ts, ctypes.byref(ws), ctypes.byref(ex))
            if rc != 0:
                raise RuntimeError(f"GetWorkspaceSize rc={rc}")
            buf = None
            ptr = None
            if ws.value:
                buf = torch.empty(ws.value, dtype=torch.uint8, device=q.device)
                ptr = ctypes.c_void_p(buf.data_ptr())
            stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            rc = self.lib.aclnnBlockScoreSelect(ptr, ws.value, ex, stream)
            if rc != 0:
                raise RuntimeError(f"BlockScoreSelect rc={rc}")
        finally:
            for t in ts:
                self.acl.aclDestroyTensor(t)
        return keep, score
