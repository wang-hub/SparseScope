"""单文件上传/下载：python b310_scp.py put|get <本地> <远端>"""
import os
import sys

import paramiko

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b310_ssh import load_config


def main():
    mode, local, remote = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = load_config()
    cl = paramiko.SSHClient()
    cl.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cl.connect(cfg["host"], port=cfg["port"], username=cfg["user"], password=cfg["password"],
               timeout=15, look_for_keys=False, allow_agent=False)
    try:
        sftp = cl.open_sftp()
        try:
            if mode == "put":
                sftp.put(local, remote)
                print("put", local, "->", remote)
            else:
                sftp.get(remote, local)
                print("get", remote, "->", local)
        finally:
            sftp.close()
    finally:
        cl.close()


if __name__ == "__main__":
    main()
