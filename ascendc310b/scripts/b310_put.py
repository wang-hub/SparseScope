"""把本地目录整体上传到 310B 板卡并执行命令。

用法：
  python b310_put.py <本地目录> <板端目录> "<板端命令>"

配置从 ~/.b310_board.json 读取（与 b310_ssh.py 一致）。
"""
import json
import os
import posixpath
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
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    local_dir, remote_dir, cmd = sys.argv[1], sys.argv[2], sys.argv[3]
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
        sftp = client.open_sftp()
        try:
            client.exec_command("mkdir -p " + remote_dir)
            # 等待 mkdir 完成
            _, so, _ = client.exec_command("mkdir -p " + remote_dir)
            so.channel.recv_exit_status()
            for name in sorted(os.listdir(local_dir)):
                local = os.path.join(local_dir, name)
                if not os.path.isfile(local):
                    continue
                remote = posixpath.join(remote_dir, name)
                print("[put]", name, "->", remote, flush=True)
                sftp.put(local, remote)
                if name.endswith(".sh"):
                    sftp.chmod(remote, 0o755)
        finally:
            sftp.close()

        print("=" * 16, "$", cmd, flush=True)
        stdin, stdout, stderr = client.exec_command(
            "cd %s && %s" % (remote_dir, cmd), timeout=900
        )
        channel = stdout.channel
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        rc = channel.recv_exit_status()
        if out.strip():
            print(out.rstrip(), flush=True)
        if err.strip():
            print("[stderr]", err.rstrip()[:8000], flush=True)
        print("[rc]", rc, flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
