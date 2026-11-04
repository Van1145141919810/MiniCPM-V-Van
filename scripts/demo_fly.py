# -*- coding: utf-8 -*-
"""demo_fly.py —— 远距点击飞行（真飞 / dryrun）

流程（和之前演示一致，多了"发指令给飞机"这一步）：
    1. 启动问：1 = 真飞，2 = dryrun
    2. 自动从飞机拉一帧（scp /tmp/cpmv_frame.jpg）
    3. 你双击框 → 回车 → 算位移 → **发给飞机** → 存 JSON
    4. 飞完自动拉新帧，重复 3
    5. 不满意：WASD/RF/QE 手动微调（发速度指令）
    6. 按 Q 退出：发 exit，飞机停发设定点 → 1 秒后 PX4 自己悬停

复用了 demo_click.py 的检测与界面（那套已经验证过），
只是把"按回车存 JSON"扩展成"存 JSON + 发指令"。

按键：
    单击/双击/回车  —— 选中 / 锁定 / 发送
    n               —— 立刻拉一帧新的（不飞）
    v               —— 开关窗框
    W/S/A/D         —— 前后左右微调（每次 ~0.15 m）
    R/F             —— 升/降
    Q/E             —— 左转/右转
    空格            —— 停（速度归零）
    Esc             —— 取消选中
    x               —— 退出（发 exit，飞机悬停）
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from demo_click import Demo                                    # noqa: E402
from mcpv import config as C                                   # noqa: E402

DRONE = "visbot@192.168.2.20"
KEY = str(Path.home() / ".ssh" / "dsh_drone")
FRAME_LOCAL = Path.home() / "AppData/Local/Temp/cpmv_frame.jpg"
CMD_LOCAL = Path.home() / "AppData/Local/Temp/cpmv_cmd.json"
SEQ = [0]      # 用时间戳当 seq：两边重启都不会撞号（见 send()）


def _ssh(args, timeout=25):
    cmd = ["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no",
           "-o", "ConnectTimeout=8", DRONE] + args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _scp_to_drone(local, remote, timeout=25):
    cmd = ["scp", "-i", KEY, "-o", "StrictHostKeyChecking=no",
           str(local), f"{DRONE}:{remote}"]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _scp_from_drone(remote, local, timeout=25):
    cmd = ["scp", "-i", KEY, "-o", "StrictHostKeyChecking=no",
           f"{DRONE}:{remote}", str(local)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def pull_frame():
    """从飞机拉最新一帧到本地临时文件。返回是否成功。"""
    r = _scp_from_drone("/tmp/cpmv_frame.jpg", FRAME_LOCAL)
    if r.returncode != 0 or not FRAME_LOCAL.exists():
        print(f"  ✗ 拉帧失败: {r.stderr.strip()[:120]}")
        return False
    return True


def send(cmd: dict, quiet=False):
    """把指令写成本地 json，scp 到飞机。seq 递增，飞机只认更新的。"""
    # ★ seq 用毫秒时间戳而不是自增计数器：
    #   飞机端重启后 last_seq 归零，若这边还从 1 开始就会"新指令被当旧指令丢掉"。
    SEQ[0] = int(time.time() * 1000)
    cmd = dict(cmd, seq=SEQ[0])
    CMD_LOCAL.write_text(json.dumps(cmd), encoding="utf-8")
    r = _scp_to_drone(CMD_LOCAL, "cpmvbyhuang/cmd.json")
    ok = r.returncode == 0
    if not quiet:
        print(f"  → 发送 #{cmd['seq']} {cmd.get('type')} {'OK' if ok else '✗ ' + r.stderr[:80]}")
    return ok


class FlyDemo(Demo):
    def __init__(self, live):
        super().__init__([FRAME_LOCAL])
        self.live = live

    def refresh(self):
        """拉一帧新的并重新检测。"""
        if not pull_frame():
            return False
        self.files = [FRAME_LOCAL]
        self.idx = 0
        self.load()
        self.dirty = True
        return True

    def fire(self):
        """回车：存 JSON（原有逻辑）+ 把位移发给飞机。"""
        if not self.sel:
            return
        super().fire()                      # 存 record_*.json
        c = self.sel["cmd"]
        if c.arrived:
            print("  ⏸ 已到位，不发送")
            return
        send({"type": "step",
              "dx": round(c.forward, 3),
              "dy": round(c.left, 3),
              "dz": round(c.up, 3)})
        # 真实飞行后等飞机稳定再重拍
        if self.live:
            time.sleep(2.2)
            self.refresh()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="真飞")
    ap.add_argument("--dry", action="store_true", help="dryrun")
    args = ap.parse_args()

    print("=" * 62)
    print("  远距点击飞行  ——  你是谁？")
    print("    1 = 真飞（真的会动，螺旋桨必须装好、场地清空）")
    print("    2 = dryrun（只算指令、只存 JSON，飞机不动）")
    print("=" * 62)
    if args.live:
        live = True
    elif args.dry:
        live = False
    else:
        ch = input("选 1 或 2: ").strip()
        live = (ch == "1")
    print(f"\n模式: {'★ 真飞' if live else 'dryrun（不发设定点）'}")
    print(f"Python: {sys.executable}")

    # 连通性检查
    r = _ssh(["echo OK"])
    if "OK" not in r.stdout:
        print("✗ 连不上飞机，先检查网线/开机")
        return 1

    # 确认抓图进程在跑
    r = _ssh(["pgrep -f grabd.py | head -1"])
    if not r.stdout.strip():
        print("相机抓图进程没在跑，正在启动…")
        _ssh(["bash ~/cpmvbyhuang/start_grabd.sh yuyv"])
        time.sleep(20)

    demo = FlyDemo(live)
    if not demo.refresh():
        print("✗ 第一帧没拉到")
        return 1

    # 真飞：先把起飞目标发给飞机（executor 需要以 --live 运行才会执行）
    if live:
        print("\n⚠ 真飞模式：确认 螺旋桨已装、周围清空、电池 >15.5V")
        if input("输入 YES 继续: ").strip() != "YES":
            print("已取消")
            return 0
        send({"type": "takeoff", "z": 1.5})
        time.sleep(8)
        demo.refresh()

    print("\n操作：双击框 → 回车发送 | n=重拍 v=窗框 WASD/RF/QE=手动 Esc=取消 x=退出")

    def on_mouse(event, x, y, flags, param):
        try:
            if event == cv2.EVENT_LBUTTONDOWN:
                demo.select(x, y)
                demo.dirty = True
            elif event == cv2.EVENT_LBUTTONDBLCLK:
                demo.arm()
                demo.dirty = True
            elif event == cv2.EVENT_MOUSEWHEEL:
                from demo_click import wheel_delta
                d = wheel_delta(flags)
                if d:
                    demo.zoom_at(1.25 if d > 0 else 0.8, x, y)
                    demo.dirty = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                demo.pan_anchor = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and demo.pan_anchor is not None:
                ax, ay = demo.pan_anchor
                _, _, kx, ky, _, _ = demo._tf()
                demo.center = (demo.center[0] - (x - ax) / kx,
                               demo.center[1] - (y - ay) / ky)
                demo.pan_anchor = (x, y)
                demo.dirty = True
            elif event == cv2.EVENT_RBUTTONUP:
                demo.pan_anchor = None
        except Exception:
            import traceback
            traceback.print_exc()

    cv2.namedWindow("cpmv-fly", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("cpmv-fly", on_mouse)

    # 手动微调表：键 → (vbx 前, vby 左, vz 上, yr 左转rad/s)
    MANUAL = {
        ord("w"): (0.5, 0, 0, 0), ord("s"): (-0.5, 0, 0, 0),
        ord("a"): (0, 0.5, 0, 0), ord("d"): (0, -0.5, 0, 0),
        ord("r"): (0, 0, 0.4, 0), ord("f"): (0, 0, -0.4, 0),
        ord("q"): (0, 0, 0, 0.5), ord("e"): (0, 0, 0, -0.5),
    }

    while True:
        if demo.dirty:
            cv2.imshow("cpmv-fly", demo.render())
            demo.dirty = False
        k = cv2.waitKey(20) & 0xFF

        if k == ord("x"):
            print("\n★ 退出：发 exit，飞机停发设定点 → 1 秒后悬停")
            send({"type": "exit"})
            break
        elif k in (13, 10):
            demo.fire()
            demo.dirty = True
        elif k == 27:
            demo.sel = None
            demo.dirty = True
        elif k == ord("n"):
            print("  拉新帧…")
            demo.refresh()
        elif k == ord("v"):
            demo.show_win = not demo.show_win
            demo.dirty = True
        elif k == 32:                      # 空格 = 停
            send({"type": "vel", "vbx": 0, "vby": 0, "vz": 0, "yr": 0, "hold_s": 0.05})
        elif k in MANUAL:
            vbx, vby, vz, yr = MANUAL[k]
            send({"type": "vel", "vbx": vbx, "vby": vby, "vz": vz,
                  "yr": yr, "hold_s": 0.3}, quiet=True)
            print(f"  手动 v=({vbx:+.1f},{vby:+.1f},{vz:+.1f},{yr:+.1f})")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
