"""310B 板卡文件拉取工具（paramiko sftp）。

用法：
  python b310_pull.py <remote_dir> <local_dir>
复用 b310_ssh 的连接配置（~/.b310_board.json / 环境变量）。
"""
import os
import sys

import paramiko

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b310_ssh import load_config  # noqa: E402


def main():
    remote_dir = sys.argv[1]
    local_dir = sys.argv[2]
    os.makedirs(local_dir, exist_ok=True)
    cfg = load_config()

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(cfg["host"], port=cfg["port"], username=cfg["user"],
                   password=cfg["password"], timeout=15, banner_timeout=30,
                   auth_timeout=30, look_for_keys=False, allow_agent=False)
    try:
        sftp = client.open_sftp()
        try:
            names = sftp.listdir(remote_dir)
            for n in names:
                rp = remote_dir.rstrip("/") + "/" + n
                lp = os.path.join(local_dir, n)
                try:
                    st = sftp.stat(rp)
                    if st.st_size is None or (st.st_mode & 0o040000):
                        continue
                except OSError:
                    continue
                sftp.get(rp, lp)
                print("pulled", n, os.path.getsize(lp))
        finally:
            sftp.close()
    finally:
        client.close()


if __name__ == "__main__":
    main()
