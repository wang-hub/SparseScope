"""上传 310B 算子源码到板卡工程。"""
import os
import sys

import paramiko

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b310_ssh import load_config

LOCAL = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REMOTE = "/root/sfa/proj_ai_core-ascend310b1"
FILES = [
    ("op_host/sparse_flash_attention.cpp", "op_host/sparse_flash_attention.cpp"),
    ("op_host/sparse_flash_attention_tiling.h", "op_host/sparse_flash_attention_tiling.h"),
    ("op_kernel/sparse_flash_attention.cpp", "op_kernel/sparse_flash_attention.cpp"),
]


def main():
    cfg = load_config()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(cfg["host"], port=cfg["port"], username=cfg["user"], password=cfg["password"],
                   timeout=15, look_for_keys=False, allow_agent=False)
    sftp = client.open_sftp()
    try:
        for src, dst in FILES:
            lp = os.path.join(LOCAL, src)
            with open(lp, "rb") as f:
                data = f.read()
            if data.startswith(b"\xef\xbb\xbf"):
                data = data[3:]
            rp = REMOTE + "/" + dst
            with sftp.open(rp, "wb") as f:
                f.write(data)
            print("uploaded", rp, len(data))
    finally:
        sftp.close()
        client.close()


if __name__ == "__main__":
    main()
