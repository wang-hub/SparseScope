"""上传单个/多个本地文件到 310B 板卡。

用法：
  python b310_up.py <本地文件> <板端路径> [<本地文件> <板端路径> ...]
"""
import os
import sys

import paramiko

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b310_ssh import load_config


def main():
    args = sys.argv[1:]
    if not args or len(args) % 2 != 0:
        print(__doc__)
        sys.exit(1)
    cfg = load_config()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(cfg["host"], port=cfg["port"], username=cfg["user"], password=cfg["password"],
                   timeout=15, look_for_keys=False, allow_agent=False)
    sftp = client.open_sftp()
    try:
        for lp, rp in zip(args[0::2], args[1::2]):
            d = os.path.dirname(rp)
            if d:
                client.exec_command("mkdir -p " + d)[1].channel.recv_exit_status()
            sftp.put(lp, rp)
            print("[put]", lp, "->", rp)
    finally:
        sftp.close()
        client.close()


if __name__ == "__main__":
    main()
