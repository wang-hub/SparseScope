import numpy as np, os
W = '/root/p2_ascendc/sfa_work'
meta = open(os.path.join(W, 'meta.txt')).read().split()
HQ, HKV, L, D = int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3])
ref = np.fromfile(os.path.join(W, 'ref.bin'), dtype=np.float32).reshape(HQ, L, D)
for i in (1, 2, 3):
    a = np.fromfile(os.path.join(W, 'out%d.bin' % i), dtype=np.float16).reshape(HQ, L, D).astype(np.float32)
    e = np.abs(a - ref).max(axis=2)
    bad = e > 0.1
    print('out%d  badrows=%d  by-blk=%s' % (i, bad.sum(), np.bincount(np.nonzero(bad)[1] // 128, minlength=L // 128).tolist()))
# 与 ref 对比：每个 query 块的平均行误差
e1 = np.abs(np.fromfile(os.path.join(W, 'out1.bin'), dtype=np.float16).reshape(HQ, L, D).astype(np.float32) - ref).max(axis=2)
for b in range(L // 128):
    seg = e1[0, b * 128:(b + 1) * 128]
    print('blk %2d  max %.4f  mean %.5f  nbad %d' % (b, seg.max(), seg.mean(), (seg > 0.1).sum()))
