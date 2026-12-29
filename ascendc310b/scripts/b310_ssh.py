"""310B 板卡 SSH 执行工具。

配置默认从 ~/.b310_board.json 读取（不在仓库内），可用环境变量覆盖：
  B310_HOST / B310_PORT / B310_USER / B310_PASSWORD

用法：
  python b310_ssh.py "npu-smi info" "free -h"
"""
import json
import os
import sys

import paramiko

CFG_PATH = os.path.expanduser("~/.b310_board.json")
DEFAULTS = {"host": "localhost", "port": 22, "user": "root", "password": ""}


def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for key, env in (
        ("host", "B310_HOST"),
        ("port", "B310_PORT"),
        ("user", "B310_USER"),
        ("password", "B310_PASSWORD"),
    ):
        if os.environ.get(env):
            cfg[key] = os.environ[env]
    cfg["port"] = int(cfg["port"])
    return cfg


def main():
    cmds = sys.argv[1:] or ["uname -a"]
    cfg = load_config()

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        cfg["host"],
        port=cfg["port"],
        username=cfg["user"],
        password=cfg["password"],
        timeout=15,
        banner_timeout=30,
        auth_timeout=30,
        look_for_keys=False,
        allow_agent=False,
    )
    try:
        # 本地 .sh 脚本先上传再执行，避免多层 shell 的引号转义问题
        if cmds[0].endswith(".sh") and os.path.exists(cmds[0]):
            remote = "/tmp/_b310_" + os.path.basename(cmds[0])
            sftp = client.open_sftp()
            try:
                sftp.put(cmds[0], remote)
            finally:
                sftp.close()
            cmds = ["bash " + remote + " " + " ".join(cmds[1:])]

        for cmd in cmds:
            print("=" * 16, "$", cmd, flush=True)
            timeout = int(os.environ.get("B310_CMD_TIMEOUT", "300"))
            stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
            channel = stdout.channel
            out = stdout.read().decode("utf-8", "replace")
            err = stderr.read().decode("utf-8", "replace")
            rc = channel.recv_exit_status()
            if out.strip():
                print(out.rstrip(), flush=True)
            if err.strip():
                print("[stderr]", err.rstrip()[:3000], flush=True)
            print("[rc]", rc, flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
