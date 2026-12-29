import os
import sys

import numpy as np

d = sys.argv[1]
Hq, Hkv, L, D = [int(x) for x in open(os.path.join(d, "meta.txt")).read().split()[:4]]
out = np.fromfile(os.path.join(d, "out.bin"), np.float16).reshape(Hq, L, D).astype(np.float32)
bad = ~np.isfinite(out)
print("shape", out.shape, "nan/inf total", int(bad.sum()))
rows = bad.any(axis=2)
print("bad rows per head:", rows.sum(axis=1).tolist())
for h in range(Hq):
    idx = np.nonzero(rows[h])[0]
    if idx.size:
        print(f"h={h} badrows={idx.size} first={idx[:8].tolist()} last={idx[-4:].tolist()}")
        # 是否整行坏
        full = bad[h][idx].all(axis=1).sum()
        print(f"   fully-bad rows={full} partial={idx.size - full}")
