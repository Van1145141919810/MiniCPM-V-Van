# -*- coding: utf-8 -*-
"""setup_patrol.py —— 巡逻飞前的准备：校验档案 + 在飞机上写 ~/fly_patrol.sh

起飞.cmd 的「4 → 3 巡逻飞」会调这个脚本。它做两件事：
  1. 在飞机上跑 stage14_mission.py --patrol-live --dry-run，确认档案真的启用了巡逻
  2. 校验通过后，把启动脚本写到飞机的 ~/fly_patrol.sh（用 base64 传，避免中文编码问题）

用法:
    python setup_patrol.py [档案名]          # 默认「演示优化」

退出码:
    0 = 可以飞（~/fly_patrol.sh 已写好）
    1 = 校验不过 / 写脚本失败（起飞.cmd 会中止）

为什么不在起飞.cmd 里直接拼 --remote-cmd：
    .bat 是 GBK，经过 cmd → ssh 的编码链容易把中文档案名弄乱；用 Python + base64
    写死到 ~/fly_patrol.sh 里最稳，控制台只需要 --remote-cmd "bash ~/fly_patrol.sh"。
"""

import base64
import os
import shlex
import subprocess
import sys

KEY = os.path.expanduser(r"~\.ssh\dsh_drone")
DRONE = "visbot@192.168.2.20"
S14 = "/home/visbot/program/UAV/src/uav_test/scripts/detect_track/s14"
SITES = "/home/visbot/flight_sites"
LAUNCHER = "/home/visbot/fly_patrol.sh"
DEFAULT_SITE = "演示优化"

SSH = ["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
       "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=5", "-o", "AddressFamily=inet",
       DRONE]


def run(remote, timeout=180):
    """在飞机上跑一条命令，返回 (rc, stdout, stderr)（都解码成 str）。"""
    p = subprocess.run(SSH + [remote], capture_output=True, timeout=timeout)
    return (p.returncode,
            (p.stdout or b"").decode("utf-8", "replace"),
            (p.stderr or b"").decode("utf-8", "replace"))


def main():
    site = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else DEFAULT_SITE
    print("  档案: %s" % site)
    print("  飞机: %s" % DRONE)
    print()

    # ---- 1. 校验档案（--patrol-live --dry-run）----
    print("  [1/2] 校验档案 ...")
    q = shlex.quote(site)
    cmd = ("cd %s && python3 stage14_mission.py --sites-dir %s --site %s "
           "--patrol-live --dry-run 2>&1 | "
           "grep -E '校验通过|拒绝起飞|--patrol-live|patrol|错误|error' | head -10"
           % (S14, SITES, q))
    rc, out, err = run(cmd)
    body = (out or "") + (err or "")
    for line in body.splitlines():
        print("    " + line.rstrip())
    if "校验通过" not in body:
        print()
        print("  ✗ 校验没通过。请先在网页「起飞配置」里：")
        print("      1) 勾选「启用巡逻」")
        print("      2) 填好航点 / 速度 / 扫视步长 / 悬停时长")
        print("      3) 看「航点与边界校验通过」后保存档案")
        return 1

    # ---- 2. 写 ~/fly_patrol.sh ----
    print()
    print("  [2/2] 在飞机上写 %s ..." % LAUNCHER)
    script = (
        "#!/bin/bash\n"
        "# 巡逻飞行启动脚本（由 起飞.cmd → setup_patrol.py 自动生成，勿手改）\n"
        "cd %s || exit 1\n"
        "source /opt/ros/noetic/setup.bash 2>/dev/null\n"
        "source /home/visbot/ros_ws/devel/setup.bash 2>/dev/null\n"
        "exec python3 stage14_mission.py --sites-dir %s --site %s --patrol-live\n"
    ) % (S14, SITES, shlex.quote(site))
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    rc, out, err = run("echo %s | base64 -d > %s && chmod +x %s && echo WROTE_OK && "
                       "grep -c 'patrol-live' %s | sed 's/^/patrol-live 行数: /'"
                       % (b64, LAUNCHER, LAUNCHER, LAUNCHER))
    body = (out or "") + (err or "")
    for line in body.splitlines():
        print("    " + line.rstrip())
    if "WROTE_OK" not in body:
        print()
        print("  ✗ 写 %s 失败" % LAUNCHER)
        return 1

    print()
    print("  ✓ 准备完成：%s 已写好" % LAUNCHER)
    print("    → 控制台起来后，起飞、在 A 点悬停，按 T 开始巡逻")
    print("    → 随时 M 回手动 / L 降落 / X 停桨")
    return 0


if __name__ == "__main__":
    sys.exit(main())
