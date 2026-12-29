#!/usr/bin/env python3
import sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "/root/sfa/work_cases/case44"
raw = np.fromfile(d + "/out.bin", np.float32)
print("size", raw.size)
for i in range(0, raw.size, 4096):
    b = raw[i:i + 4096]
    print(i, "nz=", int((b != 0).sum()), "max=", float(np.abs(b).max()))
