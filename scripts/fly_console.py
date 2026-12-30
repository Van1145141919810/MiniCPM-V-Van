# -*- coding: utf-8 -*-
"""fly_console.py —— 一站式控制台：一个命令行 + 一个网页

它干什么
──────────────────────────────────────────────────────────────
  · 独占一个 SSH 会话跑飞行脚本（默认 source…; bash ~/fly.sh）
  · 本地键（自己消费、不转发；其余键**全部原样转发**给飞机）：
        I      8091 取图 → YOLO(8098) 检测窗户候选
        1-9    候选有效期内选候选（窗口外 / 已交接时透传）
        B      合并开关
        O      自动接近到观察位（手动段；默认 10 m ≈ 单窗宽 235 px；到点提示按 T 交接；
               联调时由文豪的宿主调度 → 停用并行的 U/O；已交接或不在手动段时透传 —— 巡逻的 no 用）
        U      环视巡逻（手动段，真飞）：原地 45° 一档转一圈，连拍 2 帧 YOLO，
               找到“像窗户”的候选就停并出编号（2026-12-24 起；原来的「前进 4 m」已取消）
        N / [  离线换帧（仅离线演练；--live 时透传）；P 已空出给飞机/文豪
        Esc    退出控制台（不发给飞机）
        T      转发 t + 清候选 + 置 handoff（之后数字键透传给飞机）
        G      转发 g + 清候选 + 置 handoff
        V      原样透传 → 飞机「手动段重设巡逻 A」（#35；仅真飞时有效）
  · 候选/锁定框写进 advice.json，gcs_gate 读它画到 8091 画面上
  · 巡逻（#28）：T=开始/恢复巡逻  y+回车=确认红点  n+回车=继续扫视  N=直接进模式  C=取消暂停
  · 重设 A（#35）：手动段停稳后单独按 V（以当前位置/机头重设 A），再单独按 T 从头巡逻

三种运行方式
    python scripts\\fly_console.py                       # 桌面演练：录像帧当相机，不连飞机
    python scripts\\fly_console.py --live                # 连飞机但**不真的动**（远端跑 cat，只打印）
    python scripts\\fly_console.py --live --allow-move   # 真的动（默认不允许，必须显式开）

安全
  · 默认 dry-run：O 只打印、U 不执行（环视只在 --live --allow-move 注入）
  · 只在 stage=manual（手动段）才允许注入 U/O；其它阶段（auto / commit / patrol）不执行
  · 任何异常 → 停发 + 打印，绝不吞掉后继续发
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

from mcpv.window_finder import WindowFinder, draw_result          # noqa: E402
from advice_overlay import draw_advice, to_advice_dict, write_advice, write_advice_yolo          # ── YOLO_LOOP_V1 ──
from mcpv.yolo_finder import (YoloFinder, CandidateList, TargetTracker,
                              F_PX, WIN_M, DOT_D_M)  # noqa: E402
from mcpv.tracker_adv import AdvTracker      # noqa: E402  KF + ByteTrack 两段关联
from far_tracker import FarTracker, FlowTracker      # noqa: E402  KLT 光流兜底 + KF

# ══════════════════════════════════════════════════════════════════
# 新窗户无窗口地面端（window_gcs_far.py）的控制文件
#   H：切换"文豪新流程的框/编号"是否叠进网页 8080「识别画面」
#   数字（交接后、stage=SELECT）：选近端窗格 = 模拟点击窗格中心，不再弹 B 窗口
# ══════════════════════════════════════════════════════════════════
def _newview_paths():
    # 与 window_gcs_far.py 约定同一目录（仓库根 .window_state），避免各进程 TEMP 解析不同
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".window_state")
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return (os.path.join(d, "cpmv_newview.json"),
            os.path.join(d, "cpmv_click.json"),
            os.path.join(d, "cpmv_newstate.json"))


def _set_newview(on):
    """设置网页画面里文豪近端框的显示状态（T 交接后自动打开；H 可切换）。"""
    view_p, _click_p, _state_p = _newview_paths()
    on = bool(on)
    try:
        with open(view_p, "w", encoding="utf-8") as f:
            json.dump({"show": on}, f)
    except Exception as e:
        print("\n▌ 切换近端窗户框失败：%s" % e, flush=True)
        return
    print("\n▌ 网页额外叠加文豪近端画面 → %s%s"
          % ("显示 ON" if on else "隐藏 OFF",
             "（仅对照；B 窗口仍独立显示/可点，再按 H 关）" if on
             else "（B 窗口仍独立显示/可点；网页仍是旧远距框）"), flush=True)


def _toggle_newview():
    """H：显示/隐藏网页画面里文豪新流程的近端框（与旧远距框允许重叠）。"""
    view_p = _newview_paths()[0]
    on = False
    try:
        with open(view_p, "r", encoding="utf-8") as f:
            on = bool(json.load(f).get("show"))
    except Exception:
        on = False
    _set_newview(not on)


def _try_pane_click(k):
    """交接后数字键：若新 host 在 SELECT 且有近端窗格，写点击请求（窗格中心）。
    返回 True=已当作选窗处理（不再透传给飞机）；False=照旧透传（如旧红点选点）。"""
    view_p, click_p, state_p = _newview_paths()
    try:
        with open(state_p, "r", encoding="utf-8") as f:
            s = json.load(f)
    except Exception:
        return False
    try:
        if time.time() - float(s.get("t", 0)) > 2.0 or not s.get("active"):
            return False
        stage = s.get("stage")
        if stage != "SELECT":
            return False
        n = int(k)
        cnt = int(s.get("panes", 0))
        if cnt <= 0:
            return False
        if n < 1 or n > cnt:
            print("\n▌ 近端窗格没有 #%d（当前 %d 个；看网页画面里的金色框编号）" % (n, cnt), flush=True)
            return True
        with open(click_p, "w", encoding="utf-8") as f:
            json.dump({"pane": n, "t": time.time()}, f)
        print("\n▌ 已选近端窗格 #%d（等价点击窗格中心）→ 等 READY 后按 K，再 1.5 秒内回车确认"
              % n, flush=True)
        return True
    except Exception:
        return False


SSH_KEY = str(Path.home() / ".ssh" / "dsh_drone")
DRONE = "visbot@192.168.2.20"
SNAP_RAW = "http://127.0.0.1:8091/snapshot.jpg?src=raw&w=0&q=90"
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")   # #36 起飞机终端会用 ANSI 擦行/上移/清屏

# ── 按键注入参数（跟文豪的手动段对齐；改这里）──────────────────────
TELEOP_XY_SPEED = 1.6      # m/s，档案 演示优化.conf 里的值
TELEOP_Z_SPEED = 0.6       # m/s
TELEOP_YAW_RATE = 0.3      # rad/s = 17.2 °/s
DEADMAN = 0.3              # s，松键后速度归零
HZ = 20                    # 注入频率

# 2026-12-30：候选扩展到 20 个后的选号映射：
#   1-9 → #1-9；0 → #10；Shift+1..9（! @ # $ % ^ & * (）→ #11-19；Shift+0（)）→ #20
_CAND_KEYS = {"0": 10, "!": 11, "@": 12, "#": 13, "$": 14, "%": 15, "^": 16,
              "&": 17, "*": 18, "(": 19, ")": 20}


def _cand_no_for_key(k):
    """把按键映射成候选编号（1..20）；不是候选键返回 None。"""
    if not k:
        return None
    if k.isdigit():
        return 10 if k == "0" else int(k)
    return _CAND_KEYS.get(k)


def _box_iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _roi_for_box(img_shape, box, margin=2.2, min_half_w=140.0, min_half_h=110.0):
    """以预测框中心取 ROI：半宽/半高 = max(margin×框尺寸, 最小半宽/半高)，夹到画面内。
    返回 (x1, y1, x2, y2)（整数像素）。"""
    H, W = int(img_shape[0]), int(img_shape[1])
    x1b, y1b, x2b, y2b = [float(v) for v in box[:4]]
    bw = max(1.0, x2b - x1b)
    bh = max(1.0, y2b - y1b)
    cx, cy = (x1b + x2b) / 2.0, (y1b + y2b) / 2.0
    hw = max(float(margin) * bw, float(min_half_w))
    hh = max(float(margin) * bh, float(min_half_h))
    xa = int(max(0, min(W - 2, round(cx - hw))))
    ya = int(max(0, min(H - 2, round(cy - hh))))
    xb = int(max(xa + 2, min(W, round(cx + hw))))
    yb = int(max(ya + 2, min(H, round(cy + hh))))
    return xa, ya, xb, yb


def _auto_center_step(ex, ey, w, h, wpx, mode):
    """O 的自动对准决策（仅 --auto-center 且真飞注入时用）。

    远端手动段每批只认最后一个移动键（W/A/S/D/R/F/Q/E 不能同时按），所以采用
    “分时”：对准时只发 Q/E（水平转向）或 R/F（升降），对好后再发 W 前进；
    前进中偏离超过触发阈值 → 回到对准（暂停 W）。
    返回 (key, 持续秒数, 新 mode)。target 在右(ex>0) → E；在左 → Q；
    target 在上(ey<0) → R(升)；在下 → F(降)。
    """
    dx, dy = 0.06 * w, 0.06 * h        # 中心死区
    tx, ty = 0.12 * w, 0.12 * h        # 前进中触发重新对准的阈值
    if mode == "approach":
        if abs(ex) > tx or abs(ey) > ty:
            mode = "center"
    else:
        if abs(ex) <= dx and abs(ey) <= dy:
            mode = "approach"
    if mode == "center":
        if abs(ex) > dx:
            key = "e" if ex > 0 else "q"
            rate = F_PX * TELEOP_YAW_RATE            # px/s（1920 宽）
            dur = max(0.05, min(0.12, abs(ex) / max(1.0, rate) * 0.5))
            return key, dur, mode
        if abs(ey) > dy:
            key = "r" if ey < 0 else "f"
            rate = max(8.0, TELEOP_Z_SPEED * max(1.0, wpx) / max(0.1, WIN_M))  # px/s
            dur = max(0.10, min(0.30, abs(ey) / rate * 0.5))
            return key, dur, mode
        mode = "approach"
    return "w", 0.0, mode

# 一步的动作量限幅
MAX_FWD_M = 4.0
FWD_STEP_M = 4.0            # 旧 --legacy 控制台的“前进 4 m”（默认 YOLO 路径的 U 已改为环视，不用它）
MAX_DZ_M = 2.0
MAX_YAW_DEG = 25.0

# ── YOLO_LOOP_V1 ── 新交互的阈值
#   交接观察位：**单窗宽像素**（不依赖测距）。2026-12-25 按文豪 #46 新流程：
#   手动交接区间 7–10 m（2026-12-30 按要求观察位改 10 m）、停靠目标 4 m；到观察位按 T 交接，
#   之后他用同帧右目+位姿复核；窗宽估算只用于手动调试“到观察位就停”，
#   不代替双目有效命中、不触发自动前飞。联调时由他的宿主调度 → 停用并行的 U/O。
#   10 m 对应：f(1566.1) × 1.5 m ÷ 10 m ≈ 235 px。可用 --stop-m 现场调。
STOP_WIN_PX = 235          # 兜底值；运行时按 --stop-m 重算
MAX_APPROACH_S = 20.0      # 自动接近最长 20 s（1.6 m/s ≈ 32 m 上限）

# ── 环视巡逻（U）── 2026-12-24：U 改成“原地转一圈找窗”（原来的前进 4 m 取消）
SWEEP_STEP_DEG = 45.0      # 每档右转角度（水平 FOV 62.6°，45° 一档有重叠）
SWEEP_SETTLE_S = 0.5       # 转完一档后的停稳等待（s）
SWEEP_MIN_SCORE = 0.50     # “像窗户”的最低 YOLO score
SWEEP_MIN_W_PX = 24        # “像窗户”的最小单窗宽（px，≈100 m 处的窗宽）



# ══════════════════════════════════════════════════════════════════
# 键盘（Windows 原生，不依赖 termios）
# ══════════════════════════════════════════════════════════════════
class Keys(object):
    def __init__(self):
        import msvcrt
        self.m = msvcrt

    def get(self):
        """返回一个字符（小写），没有则 None。"""
        if not self.m.kbhit():
            return None
        ch = self.m.getch()
        if ch in (b"\x00", b"\xe0"):       # 方向键/功能键：吃掉第二个字节
            if self.m.kbhit():
                self.m.getch()
            return "?"
        if ch in (b"\r", b"\n"):
            return "\r"
        try:
            return ch.decode("ascii", "ignore").lower()
        except Exception:
            return None


# ══════════════════════════════════════════════════════════════════
# 抢答：Y 触发的 VLM 在后台跑，别卡住键盘转发
# ══════════════════════════════════════════════════════════════════
class Advisor(object):
    def __init__(self, finder):
        self.f = finder
        self.lock = threading.Lock()
        self.busy = False
        self.advice = None
        self.last_error = None

    def ask(self, bgr):
        with self.lock:
            if self.busy:
                return False
            self.busy = True
        t = threading.Thread(target=self._run, args=(bgr,), daemon=True)
        t.start()
        return True

    def ask_async(self, grab_fn):
        """把「取一帧」也放进后台线程 —— 取图有 5 s 超时，不能卡住键盘转发。

        2026-11-24 安全修正：以前主循环里同步取图，按 I 时最长卡 5 s，
        那 5 s 里按 X / L 传不出去。现在主循环立刻返回。
        """
        with self.lock:
            if self.busy:
                return False
            self.busy = True

        def job():
            try:
                img, tag = grab_fn()
                if img is None:
                    print("\n▌ 取到空图", flush=True)
                    return
                print("\n▌ 看图（%s）…" % tag, flush=True)
                self._do(img)
            except Exception as e:
                print("\n▌ 取图失败: %s: %s" % (type(e).__name__, e), flush=True)
            finally:
                with self.lock:
                    self.busy = False
        threading.Thread(target=job, daemon=True).start()
        return True

    def _run(self, bgr):
        try:
            self._do(bgr)
        finally:
            with self.lock:
                self.busy = False

    def _do(self, bgr):
        try:
            r = self.f.find(bgr)
            H, W = bgr.shape[:2]
            d = to_advice_dict(r, W, H)
            write_advice(d)
            self.advice = dict(d, _raw=r)
            print("\n★ 建议: %s" % d.get("text", ""), flush=True)
            print("   来源 %s   %s ms   (dot %s / seg %s / gdino %s)" % (
                d.get("source"), (d.get("ms") or {}).get("total"),
                (d.get("ms") or {}).get("dot"), (d.get("ms") or {}).get("seg"),
                (d.get("ms") or {}).get("gdino")), flush=True)
            if d.get("state") != "ok":
                print("   → 看不清，不执行。请你手动挪一下再按 I。", flush=True)
            else:
                plan = make_plan(d, bgr.shape)
                for ln in plan["lines"]:
                    print("   " + ln, flush=True)
                print("   → 按 U 执行，或继续自己飞", flush=True)
                self.advice["_plan"] = plan
        except Exception as e:
            self.last_error = "%s: %s" % (type(e).__name__, e)
            print("\n[顾问] 出错: %s" % self.last_error, flush=True)


# ══════════════════════════════════════════════════════════════════
# 把"框在哪"翻译成"按什么键、按多久"
# ══════════════════════════════════════════════════════════════════
def make_plan(d, shape):
    """返回 {lines:[...], bursts:[(key, seconds), ...]}"""
    H, W = shape[0], shape[1]
    lines, bursts = [], []
    if d.get("state") != "ok" or not d.get("center"):
        return {"lines": ["没有可用建议"], "bursts": []}
    cx, cy = d["center"][0] * W, d["center"][1] * H

    # ── U 的动作：2026-11-26 按用户要求改成「**只前进，固定 4 m**」──────────
    #   为什么改：视觉距离在远距不可靠（实测同一栋楼 3 秒内 32.9 m → 7.3 m 乱跳），
    #   原来按 0.35×距离 算步长会被带偏；高度建议也吃距离（height = 1.5 + 距离×tan仰角），
    #   距离错就会算出错误的升降量，最坏多爬/多降 2 m。
    #   → 现在 U 只做一件事：朝**当前机头方向**前进 FWD_STEP_M 米。
    #     转向 / 升降全部交给操作员手动（Q/E、R/F），方向由人决定，最可预期。
    #   下面两个"横向 / 高度"只做**文字提示**，不再注入任何按键。
    f = 1626.6183 * (W / 1920.0)
    psi = math.degrees(math.atan2(cx - W / 2.0, f))
    if abs(psi) >= 2.0:
        lines.append("横向：目标偏 %.0f°（在画面%s）→ 自己按 %s 对准"
                     % (abs(psi), "右" if psi > 0 else "左", "E" if psi > 0 else "Q"))
    else:
        lines.append("横向：已居中（%.1f°）" % psi)

    # 纵向：只给"目标在画面中心上/下方多少像素"——纯像素，不用任何距离/高度假设，
    #   所以不会因为距离不准或"相机高度写死 1.5 m"而出错（旧版本正因为这两个 bug 会给出错误升降量）。
    dy_px = int(round(H / 2.0 - cy))
    if abs(dy_px) >= 20:
        lines.append("纵向：目标在画面中心%s %d px → 自己按 %s 修"
                     % ("上方" if dy_px > 0 else "下方", abs(dy_px),
                        "R" if dy_px > 0 else "F"))
    else:
        lines.append("纵向：已居中（%+d px）" % dy_px)

    # 唯一动作：固定前进
    t_fwd = FWD_STEP_M / TELEOP_XY_SPEED
    bursts.append(("w", t_fwd))
    lines.append("前进：固定 %.1f m（按 W %.2f s）—— 距离只用于显示，不参与动作"
                 % (FWD_STEP_M, t_fwd))
    if d.get("dist_m") is not None:
        lines.append("视觉距离 %s m（远距不可靠，仅参考）" % d.get("dist_m"))

    total = t_fwd + DEADMAN
    lines.append("合计约 %.1f s（含 %.1f s 死区）" % (total, DEADMAN))
    return {"lines": lines, "bursts": bursts, "total_s": round(total, 2)}


# ══════════════════════════════════════════════════════════════════
# SSH 会话
# ══════════════════════════════════════════════════════════════════
class Flight(object):
    def __init__(self, live=True, remote_cmd=None):
        self.live = live
        self.remote_cmd = remote_cmd or (
            "source /opt/ros/noetic/setup.bash; "
            "source ~/ros_ws/devel/setup.bash; bash ~/fly.sh")
        self.p = None
        self._stop = False
        # ── 阶段跟踪（只根据远端输出判断，绝不猜）──────────────────
        #   pre     : 还没进手动段（fly.sh 的 yes 确认、preflight 的 c、arm 的重试都在这里）
        #   manual  : 手动段 —— **只有这个阶段才允许注入按键**
        #   commit  : 冲刺确认段 —— G 要透传给他
        #   auto    : Detect / Approach / Dash / Land 等自动段
        #   patrol  : 巡逻段（#28: patrol_transit / patrol_scan / patrol_review）
        self.stage = "pre"
        self.manual_ok = False
        self.commit_ok = False

    def start(self):
        if not self.live:
            return
        cmd = ["ssh", "-tt", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", DRONE,
               self.remote_cmd]
        env = dict(os.environ)
        for k in ("TMUX", "STY", "TERM_PROGRAM", "VSCODE_IPC_HOOK_CLI"):
            env.pop(k, None)
        # #36：飞机终端默认会在底部画 ANSI 状态面板（擦行/上移/清屏）。我们是行式日志
        # 控制台，面板会把滚动输出打乱 → TERM=dumb 让 configure_terminal_output() 不装面板，
        # 走原来的纯日志输出（sshd 的 pty TERM 由 ssh 客户端本地 env 传）。
        env["TERM"] = "dumb"
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, env=env, bufsize=1,
                                  text=True, encoding="utf-8", errors="replace")
        threading.Thread(target=self._reader, daemon=True).start()

    def _scan(self, s):
        """从远端输出里认阶段。只认明确的标志，认不出就不改。

        2026-11-24 教训：必须在**[gate]** 行里认，否则 bash 报错把命令原文回显出来时
        （里面正好含"段 manual"）会造成误判。真实的状态行都带 [gate]。"""
        # 2026-12-30：新 host 窗户模式的手动段日志以 "[窗户] 手动 ..." 开头（不是 [gate]），
        # 旧控制台必须同样识别，否则 I/U/O 会以为还不在手动段而不注入。
        if "[gate]" not in s and "[窗户]" not in s:
            return
        old = self.stage
        if ("段 manual" in s) or ("── 手动段" in s) or ("★ 手动段:" in s) or ("[窗户]" in s and "手动" in s):
            self.stage, self.manual_ok, self.commit_ok = "manual", True, False
        elif ("按 **Y** 冲刺" in s) or ("按 G 冲刺" in s) or ("按 G " in s and "冲刺" in s):
            self.stage, self.manual_ok, self.commit_ok = "commit", False, True
        elif ("段 patrol" in s):
            # 巡逻段（patrol_transit / patrol_scan / patrol_review）—— 不是手动段，U/O 不该注入
            self.stage, self.manual_ok, self.commit_ok = "patrol", False, False
        elif ("★ T →" in s) or ("段 wait" in s) or ("段 align" in s) or \
                ("段 dash" in s) or ("段 brake" in s) or ("段 hold" in s) or \
                ("→ 冲刺" in s) or ("刹停" in s) or ("自动降落" in s) or ("AUTO.LAND" in s):
            self.stage, self.manual_ok, self.commit_ok = "auto", False, False
        if self.stage != old:
            print("▌ [阶段] %s → %s" % (old, self.stage), flush=True)

    def _reader(self):
        for line in self.p.stdout:
            if self._stop:
                return
            s = line.rstrip("\r\n")
            s = _ANSI_RE.sub("", s)        # 兜底：万一还是收到控制序列，剥掉再打印
            # 过滤 pty 回显：整行只有同一个键字符
            if len(s) > 8 and len(set(s)) == 1 and s[0] in "wasdrfqetlgmyx 12345":
                continue
            if not s.strip():
                continue
            self._scan(s)
            print(s, flush=True)

    def send(self, ch):
        if self.p and self.p.poll() is None:
            try:
                self.p.stdin.write(ch)
                self.p.stdin.flush()
            except Exception as e:
                print("[console] 注入失败: %s" % e, flush=True)

    def burst(self, key, seconds, hz=HZ, keypoll=None):
        """按住 key 共 seconds 秒（发 hz 次/秒），再停 DEADMAN 让它归零。

        ★ 2026-11-24 安全修正：注入期间**必须**还能接管。
          以前 burst 是死循环，最长会挡住主循环 7 秒 —— 那 7 秒里按 X / L 都没用。
          现在每 1/hz 秒查一次键盘：**任何键立刻中断注入**，把那个键交回去。
        返回 ("done", None) 或 ("key", 那个键)。
        """
        n = max(1, int(round(seconds * hz)))
        step = 1.0 / hz
        for _ in range(n):
            if keypoll is not None:
                k = keypoll()
                if k:
                    time.sleep(DEADMAN)          # 先松手（死区让飞机停住）
                    return "key", k
            self.send(key)
            time.sleep(step)
        time.sleep(DEADMAN)
        return "done", None

    def close(self):
        self._stop = True
        try:
            if self.p and self.p.poll() is None:
                self.p.terminate()
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════
# 主循环
# ══════════════════════════════════════════════════════════════════
def grab_frame(live, offline_frames, idx):
    if not live:
        k, f = offline_frames[idx]
        return f["clean"], "帧%d %.1fm" % (k, f.get("_z", 0))
    import urllib.request
    with urllib.request.urlopen(SNAP_RAW, timeout=3) as r:   # 2026-12-24: 5→3 s（O 在主循环里读图，超时别太长）
        raw = r.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    # 兼容两种 8091 输出：
    #   · 旧并排双目 3840x1080（宽高比 ≥ 2）→ 只取左目（旧红点坐标按左目归一化）
    #   · 2026-12-30 起新 GCS 输出单幅 1920x1080（网页满框）→ 整幅使用，不再切半
    if img is not None and img.shape[1] >= 2 * img.shape[0]:
        img = np.ascontiguousarray(img[:, :img.shape[1] // 2])
    return img, "8091/raw(左目)"



# ══════════════════════════════════════════════════════════════════
# 新交互（YOLO）：I 单帧检测 → 1-9 选 → B 合并 → O 自动接近 → T 交接
#   U = 环视巡逻（原地 45° 一档转一圈找窗，2026-12-24）；原来的“前进 4m”取消
#   其余键**全部原样透传**给远端（WASD/RF/QE/空格/T/G/M/L/X/Y/回车…）
# ══════════════════════════════════════════════════════════════════
def _yolo_offline_frames(video, start=0.45, step=1):
    """从视频里按步长取帧，模拟"飞机在看"的连续画面。"""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频 %s" % video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    frames = []
    i = int(n * start)
    while i < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        frames.append((i, {"clean": f, "_z": 0.0}))
        i += max(1, step)
    cap.release()
    print("离线素材：%s  %d 帧（%.1f fps）" % (Path(video).name, len(frames), fps))
    return frames, fps


def run_yolo_loop(a, live, moving, flight, keys, yf, offline_frames=None, offline_fps=10.0):
    merge = not bool(getattr(a, "no_merge", False))
    # 交接观察位（米）→ 单窗像素宽。默认 10 m ≈ 235 px（f=1566.1, 窗 1.5 m；文豪交接区间 7–10 m）
    stop_m = float(getattr(a, "stop_m", 10.0) or 10.0)
    stop_px = int(round(F_PX * WIN_M / max(1.0, stop_m)))
    blind_max = float(getattr(a, "blind_push", 2.0) or 0.0)   # 最后几米盲走上限（0=关）
    watchdog = bool(getattr(a, "watchdog", True))            # "3 秒没接近"看门狗（真机默认开）
    st = {"cands": None, "tracker": None, "sel": None, "idx": 0,
          "frame": None, "t_sel": 0.0, "quit": False, "t_adv": 0.0, "handoff": False,
          "det_busy": False, "det_done": None}

    def grab():
        if live:
            return grab_frame(live, offline_frames or [], 0)
        k, f = offline_frames[st["idx"] % len(offline_frames)]
        return f["clean"], "帧%d" % k

    def push_advice(ms=None, text=None, track_state="live"):
        # ★ 2026-12-07: 桌面演练（没 --live）不写 advice.json。
        #   以前离线演练也写，这些框会被 gcs_gate 画到 8091 的【实时】画面上，
        #   但坐标来自录像帧 → 位置完全对不上，看起来像"误检"。
        if not live:
            return
        cl, tr = st["cands"], st["tracker"]
        if cl is None and not (tr is not None and st.get("sel") is not None):
            return
        cands = []
        # 2026-12-30：锁定后（st["sel"] 有值）不再画其它候选，只发实时 track_box；
        # 未锁定时才发全部候选（top20）。这样选中后画面上只剩选中的跟踪框。
        if st.get("sel") is None and cl is not None:
            for c in cl.cands:
                cands.append({"no": c.no, "box": c.box, "score": c.score,
                              "kind": "group" if c.members else "win", "n": len(c.members)})
        wpx = tr.window_width_px() if tr is not None else (
            cl.cands[0].window_width_px() if (cl is not None and cl.cands) else None)
        w, h = 1920, 1080
        if st["frame"] is not None:
            h, w = st["frame"].shape[:2]
        tbox = None
        if tr is not None and st.get("sel") is not None:
            try:
                tbox = tuple(float(v) for v in tr.box)
            except Exception:
                tbox = None
        try:
            write_advice_yolo(cands, st["sel"], merge, wpx,
                              (F_PX * WIN_M / wpx) if wpx else None,
                              w, h, ms=ms or {"total": (cl.ms if cl is not None else 0)}, text=text,
                              track_box=tbox, track_state=track_state)
        except Exception as e:
            print("[advice] 写失败（忽略）: %s" % e, flush=True)

    def show_cands(cl, title="候选"):
        print("\n▌ %s（%s，%d 个，%.0f ms）" % (
            title, "合并" if merge else "单窗格", len(cl.cands), cl.ms or 0), flush=True)
        for c in cl.cands:
            w = c.window_width_px()
            print("▌   #%-2d score %.2f  单窗宽 %4.0f px  估距 %5.1f m  成员 %d"
                  % (c.no, c.score, w, F_PX * WIN_M / max(1.0, w), len(c.members)), flush=True)
        print("▌   → 选号：1-9=#1-9，0=#10，Shift+1..9=#11-19，Shift+0=#20；B 切换合并；其余键照常透传给飞机", flush=True)
        # 候选歧义提示（借鉴文豪 DOT_SEL_RATIO=0.7：第二名分数接近第一名时别瞎选）
        if len(cl.cands) >= 2:
            s1, s2 = cl.cands[0].score, cl.cands[1].score
            if s1 > 0 and s2 >= 0.7 * s1:
                print("▌   ⚠ 有两个候选分数很接近（%.2f vs %.2f）—— 看清楚再按数字"
                      % (s1, s2), flush=True)

    def do_detect(frame, quiet=False):
        try:
            r = yf.detect(frame, conf=a.yolo_conf, merge=merge, merge_gap=a.merge_gap)
        except Exception as e:
            # 2026-12-17: YOLO 服务超时/断开时以前会直接抛出去 → run_yolo_loop 整段崩、控制台退出、
            # 按键全失效（实测 flight_0046）。检测失败只提示，不崩控制台。
            print("\n▌ ⚠ YOLO 检测失败（服务超时/断开）: %s: %s —— 已忽略，控制台继续；稍后按 I 重试"
                  % (type(e).__name__, e), flush=True)
            push_advice(ms={}, text="YOLO 检测失败，已忽略")
            return None
        st["cands"] = CandidateList(r, merge=merge, topk=20)
        st["sel"], st["tracker"], st["t_sel"] = None, None, 0.0
        if not quiet:
            show_cands(st["cands"])
        push_advice(ms={"total": round(r["ms"], 1)},
                    text="%d 个候选（%s）" % (len(st["cands"].cands),
                                            "合并" if merge else "单窗格"))
        return r

    _inj = ("**会真的动**" if moving
            else ("只打印 + 不跑 fly.sh（不 arm / 不起飞）" if live else "只打印(dry-run，离线录像)"))
    print("=" * 70)
    print("  飞行控制台（YOLO 版）   模式：%s   注入：%s"
          % ("连飞机" if live else "桌面演练", _inj))
    print("  I = 检测出候选    1-9/#0/Shift+1..0 = 选 #1..#20    B = 合并开关    O = 自动接近到观察位（默认 10 m / 235 px）")
    print("  U = 环视巡逻（原地 45° 一档转一圈，找到像窗户的候选就停并出编号）")
    print("  N/[ = 离线换帧    Esc = 退出")
    print("  其余键全部原样转发：WASD / R F / Q E / 空格 / T / G / M / L / X / Y / V / 回车")
    if live and not moving:
        print("  ⚠ dry-run：飞机任务没在跑 → 按 T/G/L/X/M/V 只本地打印/回显，看不到飞机提示（要提示请 4→2 真动）")
    print("  巡逻：T 开始/恢复  y+回车 确认红点  n+回车 继续  N 直接进模式  C 取消暂停  V 重设 A（手动段，真飞）")
    print("=" * 70, flush=True)

    def _bg_detect(_img, _tag):
        """后台跑一次 YOLO 检测（线程），主循环继续读键；结果下一轮循环打印。
        2026-12-17: 以前 I/B 都是同步跑 yf.detect（超时 30s+重试 30s），期间按 L / 空格 / WASD 全部失效。
        2026-12-22: 取图（HTTP 8091，最多 5 s 超时）也放进后台；异常也不让 det_busy 卡死。"""
        if st.get("det_busy"):
            print("\n▌ 上一次检测还在跑，请稍候（按键照常转发）", flush=True)
            return False
        st["det_busy"] = True
        _t0 = time.time()

        def _det_worker():
            _r = None
            _tag_out = _tag
            try:
                _i = _img
                if _i is None:                       # I 键：取图也放后台（grab_frame 自带 5 s 超时）
                    try:
                        _i, _tag_out = grab()
                    except Exception as e:
                        print("\n▌ 取图失败: %s: %s" % (type(e).__name__, e), flush=True)
                        return
                    if _i is None:
                        print("\n▌ 取到空图", flush=True)
                        return
                    st["frame"] = _i
                _r = do_detect(_i)
            except Exception as e:
                # 例如 yf.detect 返回结构异常导致 CandidateList 报错：只提示，不崩控制台，
                # 并且必须走到 finally 把 det_busy 清掉（否则之后按 I 永远说"上一次还在跑"）。
                print("\n▌ 检测后处理异常（已忽略，控制台继续）: %s: %s"
                      % (type(e).__name__, e), flush=True)
            finally:
                st["det_done"] = (_r, _tag_out, _t0)
                st["det_busy"] = False

        threading.Thread(target=_det_worker, daemon=True).start()
        print("▌ 检测中…（后台进行，期间按键照常响应；YOLO 冷启动第一次约 10 s）", flush=True)
        return True

    while True:
        if st.get("quit"):                 # U 注入中 / O 自动接近中按 Esc 置的退出标记（以前设了没人看）
            print("\n▌ 退出控制台（飞机保持当前状态）", flush=True)
            break
        # 检测结果（I 键在后台线程里跑，检测期间按键照常响应；2026-12-17）
        if st.get("det_done") is not None:
            _r, _tag, _t0 = st["det_done"]
            st["det_done"] = None
            if _r is not None:
                print("▌ 看图（%s）端到端 %.0f ms" % (_tag, (time.time() - _t0) * 1000), flush=True)
        # 2026-12-30：O 自动接近期间按到 I/U/T/数字等本地键，先把键存起来，
        # 等 O 停稳（含 DEADMAN）后由主循环按原语义处理，避免把 I 当普通字符发给飞机或吞掉 T。
        if st.get("defer"):
            k = st["defer"].pop(0)
        else:
            k = keys.get()
        if k is None:
            time.sleep(0.01)
            continue
        # 2026-12-30：H = 显示/隐藏在网页识别画面里的文豪近端框（本地键，不转发飞机，
        # 也不打断 U/O 自动流程；旧远距框仍由 I 触发，两层允许重叠）。
        if k == "h":
            _toggle_newview()
            continue
        if st.get("sweep_active"):
            # 环视在后台线程转（2026-12-24）：主循环始终在读键 → 任何键都让环视停转；
            # 'l' 等飞行键照常往下透传给飞机（保证“任何时候 L 都能降落”）。
            _sev = st.get("sweep_stop")
            if _sev is not None and not _sev.is_set():
                _sev.set()
                print("\n▌ 环视：收到按键 %r → 停止转（该键照常处理）" % k, flush=True)
            if k == "\x1b":
                _t0 = time.time()
                while st.get("sweep_active") and time.time() - _t0 < 1.0:
                    time.sleep(0.02)
                print("\n▌ 退出控制台（飞机保持当前状态）")
                break
            if k in "iubogt" or _cand_no_for_key(k) is not None:
                # 2026-12-30：等环视真正停下后继续处理这个键（I 可立即重新检测 / T 可交接），
                # 不再要求用户再按一次。
                _t0 = time.time()
                while st.get("sweep_active") and time.time() - _t0 < 1.5:
                    time.sleep(0.02)
                print("▌ 环视已停：继续处理按键 %r" % k, flush=True)
            elif k not in "lx":
                # 2026-12-30：WASD/RF/QE/空格等手动键也必须等环视转停后再交飞机，
                # 避免自动 e 和手动键混在一批；L/X 紧急键不等，立即往下透传。
                _t0 = time.time()
                while st.get("sweep_active") and time.time() - _t0 < 1.5:
                    time.sleep(0.02)
            # 其它键（l / w a s d r f q e / 空格 / ...）→ 走下面的正常处理（透传给飞机）
        if k == "\x1b":
            print("\n▌ 退出控制台（飞机保持当前状态）")
            break
        # ---- I：检测 ----
        if k == "i":
            # 2026-12-30：T 交接后（新 host 窗户流程）不能再靠 I 重置 handoff；
            # 交接前随时按 I 都会重新取图检测，不受影响。
            if st.get("handoff"):
                print("\n▌ 已交接给窗户流程：不再用远距 I 检测；H 可选把文豪画面叠到网页；"
                      "请在 B 检测窗口点选目标窗格（或按数字 1/2.. 等价点窗格中心）；"
                      "READY 后按 K+回车确认", flush=True)
                continue
            if st.get("det_busy"):
                print("\n▌ 上一次检测还在跑，请稍候（按键照常转发）", flush=True)
                continue
            st["handoff"] = False        # 重新按 I = 重新进入"我们选点"阶段
            _bg_detect(None, None)       # 取图（8091）+ 检测全在后台线程 → 主循环继续读键
            continue
        # ---- 数字：候选有效期内=选候选；否则**照旧透传**（远端 1-5 是选点）----
        cand_no = _cand_no_for_key(k)
        if cand_no is not None:
            # ★ 交接（T）之后 / 真飞且不在手动段 → 数字必须原样给文豪（他按数字 + T 选点）
            # ★ 2026-12-07: 加 `and moving` —— dry-run 下不跑 fly.sh，flight.manual_ok 永远是 False，
            #   以前会把数字全透传出去，导致"按数字选不了候选"（tracker 也就建不起来）。
            if st.get("handoff") or (live and moving and not flight.manual_ok):
                if st.get("handoff") and k.isdigit() and k != "0" and _try_pane_click(k):
                    continue
                if live and k != "?":
                    flight.send(k)
                continue
            cl = st["cands"]
            if cl is not None and cl.valid():
                no = cand_no
                c = cl.get(no)
                if c is None:
                    print("\n▌ 没有 #%d（当前 %d 个候选）" % (no, len(cl.cands)), flush=True)
                    continue
                st["sel"] = no
                st["tracker"] = FarTracker(c.box,
                                           win_ratio=(c.window_width_px()
                                                      / max(1.0, c.box[2] - c.box[0])))
                st["t_sel"] = time.time()
                tr = st["tracker"]
                print("\n▌ 锁定 #%d  score %.2f  单窗宽 %.0f px  估距 %.1f m"
                      % (no, c.score, tr.window_width_px(), tr.dist_m()), flush=True)
                print("▌   → 已隐藏其它框，只留绿色跟踪框；按 O 才会每帧持续更新（纯查看不发 W；真飞到 %.1f m 停）"
                      % stop_m, flush=True)
                print("▌     不按 O 时框停在锁定位置；按 WASD 自己靠近也请按 O 启动连续跟踪；到观察位按 T 交接",
                      flush=True)
                push_advice(text="锁定 #%d" % no)
                continue
            if cl is not None:
                print("\n▌ 候选已过期（>%.0f s），选号键按原样透传；要选请重按 I"
                      % CandidateList.TTL, flush=True)
            if live and k != "?":
                flight.send(k)
            continue
        # ---- B：合并开关 ----
        if k == "b":
            merge = not merge
            print("\n▌ 合并 → %s（已取消锁定，需重新按数字）" % ("开" if merge else "关"),
                  flush=True)
            if st["frame"] is not None:
                _bg_detect(st["frame"], "合并重检")
            continue
        # ---- U：环视巡逻（2026-12-24）----------------------------------------
        #   手动段原地 45° 一档扫一圈找窗。整个扫描在**后台线程**里做 → 主循环一直读键：
        #   任何键都会给环视发停止信号；'l' 等飞行键照常透传给飞机（任何时刻 L 都能降落）。
        #   每档：右转 45°(e) → 停稳 → 连拍 2 帧 YOLO → score/窗宽达标且两帧都命中 → 停并出编号
        #   （接 数字选 → O 自动接近 → T 交接）。第 0 档先看当前视野（不转）。I 仍是单帧检测。
        if k == "u":
            if live and moving and not flight.manual_ok:
                print("\n▌ 现在不是手动段（阶段=%s），不执行环视" % flight.stage, flush=True)
                continue
            if not (live and moving):
                print("\n▌ 环视巡逻需要真飞（--live --allow-move）；当前是%s，不注入"
                      "（单帧检测按 I）" % ("dry-run" if live else "离线演练"), flush=True)
                continue
            if st.get("sweep_active"):
                print("\n▌ 上一轮环视还在停 —— 稍等一下再按 U", flush=True)
                continue
            if st.get("det_busy"):
                print("\n▌ 后台检测还在跑 —— 等「看图」结果出来再按 U（按键照常转发）",
                      flush=True)
                continue
            turn_s = math.radians(SWEEP_STEP_DEG) / TELEOP_YAW_RATE
            n_steps = int(round(360.0 / SWEEP_STEP_DEG))
            print("\n▌ 环视巡逻开始（后台转）：原地右转，每档 %.0f°（%.1f s）、停稳 %.1f s 连拍 2 帧；"
                  "最多 %d 档（≈%.0f s）"
                  % (SWEEP_STEP_DEG, turn_s, SWEEP_SETTLE_S, n_steps,
                     turn_s * (n_steps - 1) + SWEEP_SETTLE_S * n_steps), flush=True)
            print("▌   判据：候选 score≥%.2f 且单窗宽≥%d px，连拍 2 帧都命中就停；任何键即停"
                  "（L 随时透传）" % (SWEEP_MIN_SCORE, SWEEP_MIN_W_PX), flush=True)
            stop_evt = threading.Event()
            st["sweep_active"] = True
            st["sweep_stop"] = stop_evt

            def _sweep_worker():
                found = None
                aborted = False
                try:
                    for si in range(n_steps):
                        if stop_evt.is_set():
                            aborted = True
                            break
                        if si > 0:               # 第 0 档先看当前视野，不转
                            stt, kk = flight.burst(
                                "e", turn_s,
                                keypoll=lambda: "stop" if stop_evt.is_set() else None)
                            if stt == "key":
                                aborted = True
                                break
                        t_wait = time.time() + SWEEP_SETTLE_S
                        while time.time() < t_wait:   # 停稳：等机身停住 / 画面清楚
                            if stop_evt.is_set():
                                aborted = True
                                break
                            time.sleep(0.02)
                        if aborted:
                            break
                        hits = []
                        last_cl = None
                        for j in range(2):           # 连拍 2 帧
                            if stop_evt.is_set():
                                break
                            try:
                                img, tag = grab()
                            except Exception as e:
                                print("\n▌ 环视：取图失败 %s: %s" % (type(e).__name__, e),
                                      flush=True)
                                img = None
                            if img is None:
                                hits.append(False)
                            else:
                                st["frame"] = img
                                try:
                                    r = yf.detect(img, conf=a.yolo_conf, merge=merge,
                                                  merge_gap=a.merge_gap)
                                except Exception as e:
                                    print("\n▌ 环视：YOLO 检测失败 %s: %s —— 这一档不算命中"
                                          % (type(e).__name__, e), flush=True)
                                    hits.append(False)
                                else:
                                    cl = CandidateList(r, merge=merge, topk=20)
                                    last_cl = cl
                                    good = [c for c in cl.cands
                                            if c.score >= SWEEP_MIN_SCORE
                                            and c.window_width_px() >= SWEEP_MIN_W_PX]
                                    hits.append(bool(good))
                            if j == 0:
                                time.sleep(0.15)
                        if stop_evt.is_set():
                            aborted = True
                            break
                        if len(hits) == 2 and hits[0] and hits[1]:
                            found = si
                            st["cands"] = last_cl
                            st["sel"], st["tracker"], st["t_sel"] = None, None, 0.0
                            st["handoff"] = False
                            show_cands(last_cl, "环视候选（第 %d/%d 档）" % (si + 1, n_steps))
                            push_advice(text="环视：%d 个候选" % len(last_cl.cands))
                            print("▌   → 按数字选候选 → O 自动接近 → 到 %.1f m 观察位按 T 交接"
                                  % stop_m, flush=True)
                            break
                        print("▌   环视：第 %d/%d 档（已转 %.0f°）没看到像窗户的"
                              % (si + 1, n_steps, si * SWEEP_STEP_DEG), flush=True)
                except Exception as e:
                    print("\n▌ 环视：异常 %s: %s —— 已停" % (type(e).__name__, e), flush=True)
                finally:
                    st["sweep_active"] = False
                if found is None:
                    if aborted:
                        print("\n▌ 环视被按键打断 —— 已停（该键已照常处理）", flush=True)
                    else:
                        print("\n▌ 环视巡逻：转了一圈（%d 档）没发现像窗户的候选 —— "
                              "可 WASD 手动挪一下再按 U，或按 I 单帧检测" % n_steps, flush=True)

            threading.Thread(target=_sweep_worker, daemon=True, name="u-sweep").start()
            continue

        # ---- O：自动接近 ----
        if k == "o":
            # ★ 2026-12-14: #28 巡逻模式用 "no" 回复（继续巡逻）—— "no" 的 o 必须透传给飞机。
            #   已交接（按过 T/G）→ 透传；真飞且不在手动段（巡逻/自动段）→ 透传；
            #   手动段（以及 dry-run，moving=False）才走「自动接近」。
            if live and (st.get("handoff") or (moving and not flight.manual_ok)):
                if live and k != "?":
                    flight.send(k)
                continue
            if st.get("det_busy"):
                # 2026-12-22: yf(YoloFinder) 共用一个 socket，不线程安全 —— 后台检测没完时不能再来一个 detect
                print("\n▌ 后台检测(I)还在跑：等候选结果出来 → 重新按数字锁定 → 再按 O"
                      "（I 完成后旧锁定会清掉；按键照常转发）", flush=True)
                continue
            tr = st["tracker"]
            if tr is None:
                print("\n▌ 先 I 再按数字锁定一个候选", flush=True)
                continue
            max_appr = float(getattr(a, "max_approach_s", 30.0) or 30.0)
            if not moving:
                max_appr = max(max_appr, 60.0)   # 纯查看：人拿着走，给足 60 s，不用 30 s 截断
            print("\n▌ 自动接近到观察位（单窗宽 ≥%d px ≈ %.1f m / 跟丢 / 按键 即停；最长 %.0f s）"
                  % (stop_px, stop_m, max_appr), flush=True)
            if not moving:
                print("▌   纯查看：只跟踪/显示，不发 W（可走 60 s）；ROI 检测 + KLT 光流兜底已启用", flush=True)
            reason = "达到上限"
            t_start = time.time()
            pushed = 0
            w_hist = []                      # (t, wpx) 用于"没在接近"看门狗
            stop_evt = threading.Event()
            flow = FlowTracker()
            flow_run = 0
            yolo_miss = 0
            flow_cap = 8 if moving else 15   # 连续光流兜底帧上限，防长期漂移
            o_warned = [False]
            auto_center = bool(getattr(a, "auto_center", False))
            steer = {"mode": "center" if auto_center else "approach"}
            st["steer_mode"] = steer["mode"]

            def _inject_w():
                # ★必须 ~20 Hz 连续发：远端有 0.3 s 死区，一秒才发两次会"走一下停一下"
                while not stop_evt.is_set():
                    if moving:
                        if not auto_center:
                            flight.send("w")
                        else:
                            # 分时自动对准：Q/E 水平转向、R/F 升降；对好再 W；不能同批发两个移动键
                            try:
                                h, w = st["frame"].shape[:2]
                            except Exception:
                                w, h = 1920, 1080
                            try:
                                b = tr.box
                                ex = (float(b[0]) + float(b[2])) / 2.0 - w / 2.0
                                ey = (float(b[1]) + float(b[3])) / 2.0 - h / 2.0
                                wpx_ = tr.window_width_px()
                            except Exception:
                                ex = ey = 0.0
                                wpx_ = 100.0
                            key, dur, mode = _auto_center_step(ex, ey, w, h, wpx_, steer["mode"])
                            if mode != steer["mode"]:
                                print("\n▌   [对准] %s" % ("→ 前进" if mode == "approach" else "→ 纠偏"),
                                      flush=True)
                            steer["mode"] = mode
                            st["steer_mode"] = mode
                            if key == "w":
                                flight.send("w")
                            else:
                                t_end = time.time() + dur
                                while not stop_evt.is_set() and time.time() < t_end:
                                    flight.send(key)
                                    time.sleep(1.0 / HZ)
                                continue
                    time.sleep(1.0 / HZ)

            th = None
            if moving:
                th = threading.Thread(target=_inject_w, daemon=True)
                th.start()

            def _o_key(ch):
                """O 期间的按键：Esc/L/X 等立即透传；I/U/O/B/G/T/数字 属于本控制台，
                等 O 停稳后再交主循环处理（避免把 T 和最后的 w 拼在同一批里被新 host 丢掉）。"""
                stop_evt.set()
                if th is not None:
                    th.join(timeout=0.15)   # 先停自动 w，避免手动键后面还跟着自动注入
                if ch == "\x1b":
                    st["quit"] = True
                    return
                if ch in "iubogt" or _cand_no_for_key(ch) is not None:
                    st.setdefault("defer", []).append(ch)
                    return
                if ch and ch != "?" and live:
                    flight.send(ch)

            try:
                while True:
                    kk = keys.get()
                    if kk:
                        if kk == "h":
                            _toggle_newview()
                            continue
                        if kk == "o":
                            if not o_warned[0]:
                                o_warned[0] = True
                                print("\n▌ O 跟踪进行中（再按 O 不打断）；要停按其它键（L/X 立即透传）", flush=True)
                            continue
                        _o_key(kk)
                        reason = "按键 %r 中断" % kk
                        break
                    if time.time() - t_start > max_appr:
                        reason = "超时(%.0f s)" % max_appr
                        break
                    if not live:
                        # 离线演示：每次迭代推进 1 帧（快速播放，方便看效果）
                        st["idx"] = (st["idx"] + 1) % len(offline_frames)
                    try:
                        img, tag = grab()
                    except Exception as e:
                        reason = "取图失败: %s" % e
                        break
                    if img is None:
                        time.sleep(0.05)
                        continue
                    st["frame"] = img
                    # ★ 高/低分两段关联（ByteTrack 思路）：低分框只用于关联，不用于发现新目标
                    # 2026-12-24: detect 放小线程里等，期间每 20 ms 读一次键 → 任何时候按 L 都能立刻转发
                    #   （以前 yf.detect 同步调用，超时最长 8 s，这 8 s 里 L 读不到）。
                    #   detect 线程没结束时 st["det_busy"]=True → 主循环的 I/B 不会并发用同一个 YOLO socket。
                    _ores = {}
                    st["det_busy"] = True
                    # 每 10 帧全图重锚；连续靠光流/coast 时提前全图重锚（低帧率时更稳）
                    use_full = ((pushed % 10 == 0) or (flow_run >= 3) or (yolo_miss >= 3))

                    def _o_detect():
                        try:
                            if use_full:
                                _ores["r"] = yf.detect(img, conf=0.05, merge=merge,
                                                       merge_gap=a.merge_gap, topk=20,
                                                       timeout=8.0)
                            else:
                                rx1, ry1, rx2, ry2 = _roi_for_box(img.shape, tr.box)
                                crop = img[ry1:ry2, rx1:rx2]
                                rr = yf.detect(crop, conf=0.05, imgsz=640, merge=False,
                                               topk=20, timeout=8.0)
                                rr["boxes"] = [[b[0] + rx1, b[1] + ry1,
                                                b[2] + rx1, b[3] + ry1, b[4]]
                                               for b in rr.get("boxes", [])]
                                _ores["r"] = rr
                        except Exception as _e:
                            _ores["err"] = _e
                        finally:
                            st["det_busy"] = False

                    _oth = threading.Thread(target=_o_detect, daemon=True, name="o-detect")
                    _oth.start()
                    _okk = None
                    while _oth.is_alive():
                        _oth.join(0.02)
                        _okk = keys.get()
                        if _okk:
                            if _okk == "h":
                                _toggle_newview()
                                continue
                            if _okk == "o":
                                continue
                            break
                    if _okk:
                        _o_key(_okk)
                        reason = "按键 %r 中断" % _okk
                        break
                    if "err" in _ores:
                        reason = "YOLO 检测失败: %s: %s" % (
                            type(_ores["err"]).__name__, _ores["err"])
                        break
                    r = _ores["r"]
                    high = [b for b in r["boxes"] if b[4] >= a.yolo_conf]
                    low = [b for b in r["boxes"] if 0.05 <= b[4] < a.yolo_conf]
                    ok, tsrc = tr.update(high, low)
                    # 2026-12-30：YOLO 短时漏检 → KLT 光流兜底（视频里“连续 21 帧无观测”）
                    if ok:
                        flow_run = 0
                        try:
                            flow.reset(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), tuple(tr.box))
                        except Exception:
                            pass
                    # 远段（单窗宽<160px≈>15m）容错更高：光流兜底帧数放宽（真飞 12 / 纯查看 20）；
                    # 近段保持严格（真飞 8 / 纯查看 15），避免临近交接时被光流带偏。
                    far_now = tr.window_width_px() < 160.0
                    flow_cap_now = ((12 if moving else 20) if far_now else flow_cap)
                    if not ok and flow_run < flow_cap_now:
                        try:
                            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                            prop = flow.step(gray) if flow.ready else None
                        except Exception:
                            prop = None
                        if prop is not None:
                            # 优先采用与光流预测框重合的 YOLO 框（刷新尺度），否则用光流框
                            chosen, best = None, 0.35
                            for b in r["boxes"]:
                                v = _box_iou_xyxy(prop, b)
                                if v > best:
                                    best, chosen = v, b[:4]
                            box_use = chosen if chosen is not None else prop
                            tr.accept(box_use, source="flow")
                            ok, tsrc = True, "flow"
                            flow_run += 1
                            try:
                                flow.reset(gray, tuple(tr.box))
                            except Exception:
                                pass
                            if tr.lost:          # 光流框触发“持续缩小/跟错”判据时同样停
                                ok = False
                        else:
                            flow_run = 0
                    # 记录“连续没有 YOLO 高分/低分匹配”的帧数（光流兜底不算 YOLO 命中）
                    if ok and tsrc != "flow":
                        yolo_miss = 0
                    else:
                        yolo_miss += 1
                    wpx = tr.window_width_px()
                    if not ok and tr.lost:
                        reason = getattr(tr, "reason", "") or (
                            "跟丢（连续 %d 帧没检到）" % tr.missed)
                        # ── 最后几米"盲走"兜底（2026-12-06；2026-12-30 观察位改 10 m）──
                        #   近距离（窗 >150 px）模型本来就不稳（v2 尾段实测 0 框），
                        #   但到观察位（默认 10 m）还差一点 → 用**最后可信的框宽**
                        #   推出还差多少米，直飞这段（前视、有上限、任意键可中断）。
                        d_last = F_PX * WIN_M / max(1.0, tr.window_width_px())
                        need = d_last - stop_m
                        if blind_max > 0 and 0.2 <= need <= blind_max:
                            t_blind = need / TELEOP_XY_SPEED
                            print("\n▌   ↳ 最后估距 %.1f m，距观察位 %.1f m：盲走 %.1f m（%.2f s）"
                                  % (d_last, need, need, t_blind), flush=True)
                            stop_evt.set()
                            if th is not None:
                                th.join(timeout=0.5)
                            if moving:
                                def _poll_no_h():
                                    while True:
                                        _c = keys.get()
                                        if _c is None:
                                            return None
                                        if _c == "h":
                                            _toggle_newview()
                                            continue
                                        if _c == "o":
                                            continue
                                        return _c
                                _st, _kk = flight.burst("w", t_blind, keypoll=_poll_no_h)
                                time.sleep(DEADMAN)
                                if _st == "key":
                                    print("▌   ★ 盲走被 %r 打断（已停）" % _kk, flush=True)
                                    # 2026-12-24: 以前这里把打断的键吞掉了（按 L 没转发 → 不降落）
                                    _o_key(_kk)
                            reason += "；已按最后估距盲走 %.1f m" % need
                        break
                    if ok and wpx >= stop_px:
                        reason = ("到达观察位（单窗宽 %.0f px ≥ %d px ≈ %.1f m）"
                                  % (wpx, stop_px, stop_m))
                        break
                    # 看门狗（只在真机模式）：3 秒内框宽没涨 → 说明没在接近，停
                    now = time.time()
                    centering = bool(auto_center and moving and st.get("steer_mode") == "center")
                    if centering:
                        w_hist = []        # 对准阶段暂停前进，不能用“框宽没涨”看门狗
                    else:
                        w_hist.append((now, wpx))
                        w_hist = [x for x in w_hist if now - x[0] <= 3.0]
                        # 2026-12-30：纯查看（moving=False）没有自动前进，不用“3 秒框宽没涨”看门狗；
                        # 只有真飞自动注入 W 时才检查，避免人工走慢/停一下就被判停。
                        if live and moving and watchdog and len(w_hist) >= 8 and w_hist[0][1] > 0:
                            grow = (wpx - w_hist[0][1]) / w_hist[0][1]
                            if grow < 0.03:
                                reason = "3 秒内框宽没变大（%.1f%%）→ 可能没在接近，先停" % (grow * 100)
                                break
                    push_advice(ms={"total": round(r["ms"], 1)},
                                text=("对准中" if centering else "接近中") + " %.0f px" % wpx
                                + ("（光流）" if (ok and tsrc == "flow") else ""),
                                track_state=("live" if ok else "coast"))
                    if pushed % 10 == 0:
                        print("▌   %s  单窗宽 %5.0f px  估距 %5.1f m"
                              % (tag, wpx, tr.dist_m()), flush=True)
                    pushed += 1
            finally:
                stop_evt.set()
                if th is not None:
                    th.join(timeout=0.5)
                if moving:
                    time.sleep(DEADMAN)       # 松手，让它停住
            print("▌ 自动接近停止：%s；最后单窗宽 %.0f px，估距 %.1f m"
                  % (reason, tr.window_width_px(), tr.dist_m()), flush=True)
            try:
                push_advice(ms={}, text=("已停止：%s" % reason)[:30], track_state="stop")
            except Exception:
                pass
            if ("观察位" in reason) or ("盲走" in reason):
                print("▌   ★ 已到观察位：按 T 交接给文豪（之后由他用右目+位姿复核窗心/法向）", flush=True)
            continue
        # ---- 离线换帧 ----
        if k == "n" and not live:
            st["idx"] = (st["idx"] + 1) % len(offline_frames)
            st["frame"] = offline_frames[st["idx"]][1]["clean"]
            print("▌ 换到 %s" % offline_frames[st["idx"]][0], flush=True)
            continue
        if k == "[" and not live:
            st["idx"] = (st["idx"] - 1) % len(offline_frames)
            st["frame"] = offline_frames[st["idx"]][1]["clean"]
            print("▌ 换到 %s" % offline_frames[st["idx"]][0], flush=True)
            continue
        # ---- T：交接给文豪（他之后用数字选点，我们必须立刻让出数字键）----
        if k == "t":
            if live and k != "?":
                flight.send(k)
            st.update({"cands": None, "tracker": None, "sel": None, "handoff": True})
            if moving:
                print("\n▌ T 已转发 → 数字键交给飞机 / 文豪（选点 / y <轨迹ID>）；我们的候选已清空",
                      flush=True)
                print("▌   → 窗户流程：笔记本新起的 B 窗口「Window inspection - LIVE」显示文豪近端框；"
                      "SELECT 时用鼠标点击目标窗格内部（或按数字 1/2.. 等价点窗格中心）；"
                      "READY 后按 K + 回车确认；H 可选把文豪画面也叠到网页（默认关）", flush=True)
                print("▌   → 接下来看飞机回显的提示（会打印在这里）：", flush=True)
                print("▌      巡逻：『[巡逻] 前往 P1 / P1 扫视 x/8』", flush=True)
                print("▌      发现红点 → 飞机打印『发现红点…请输 y 后回车』→ 输 y + 回车确认"
                      "（y <ID> 指定）/ n + 回车继续", flush=True)
                print("▌      M 暂停回手动 · N 直接进模式 · L 降落 · X 停桨 · G 冲刺确认", flush=True)
                print("▌      若打印『这一次放弃：请在起飞点 A … 悬停』→ 还没到 A 或没停稳，"
                      "稳住再按 T", flush=True)
            else:
                print("\n▌ T 已转发（**dry-run**）—— 远端是 cat，不会真的开始巡逻，也没有飞机提示；"
                      "我们的候选已清空", flush=True)
                print("▌   → 要看飞机提示 / 真巡逻：用菜单 4 → 2（真动，--allow-move）", flush=True)
            try:                              # 把画面上的编号也清掉，免得和文豪的序号混
                _w, _h = ((st["frame"].shape[1], st["frame"].shape[0])
                          if st["frame"] is not None else (1920, 1080))
                write_advice_yolo([], None, merge, None, None, _w, _h,
                                  text="已交接 T（数字键交给飞机/文豪）")
            except Exception:
                pass
            continue
        # ---- G：窗户救援（转发后同样清空）----
        if k == "g":
            if live and k != "?":
                flight.send(k)
            st.update({"cands": None, "tracker": None, "sel": None, "handoff": True})
            if moving:
                print("\n▌ G 已转发（窗户救援）；我们的候选已清空", flush=True)
            else:
                print("\n▌ G 已转发（**dry-run**：远端是 cat，不会真的发）；我们的候选已清空",
                      flush=True)
            try:
                _w, _h = ((st["frame"].shape[1], st["frame"].shape[0])
                          if st["frame"] is not None else (1920, 1080))
                write_advice_yolo([], None, merge, None, None, _w, _h, text="已发 G（窗户救援）")
            except Exception:
                pass
            continue
        # ---- 其余：一律透传 ----
        if live and k and k != "?":
            flight.send(k)
            if (not moving) and k in ("l", "x", "m", "v"):
                _hint = {"l": "L 降落", "x": "X 停桨", "m": "M 暂停", "v": "V 重设巡逻 A"}
                print("▌ dry-run：%s 只是回显（没有飞机任务，不会真的生效）" % _hint[k],
                      flush=True)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)          # 避免 --offline 与 --offline-video 歧义
    ap.add_argument("--live", action="store_true",
                    help="连飞机（否则桌面演练）。不带 --allow-move 时**不执行 fly.sh**，不会 arm/起飞")
    ap.add_argument("--allow-move", action="store_true",
                    help="真飞：执行 fly.sh（会 arm + 起飞）并真的注入按键。默认完全不动飞机")
    ap.add_argument("--frame", type=int, default=254, help="桌面演练的起始帧号")
    ap.add_argument("--legacy", action="store_true",
                    help="回到旧的三路融合（SegFormer+GDINO）路径")
    ap.add_argument("--yolo-weights", default=None, help="YOLO 权重（默认 eval/wlab/weights/yolo26_dsE1280.pt）")
    ap.add_argument("--yolo-conf", type=float, default=0.20)
    ap.add_argument("--merge-gap", type=float, default=0.15)
    ap.add_argument("--no-merge", action="store_true",
                    help="关闭「合并窗组」（默认开）")
    ap.add_argument("--stop-m", type=float, default=10.0,
                    help="交接观察位(米)：到这么近就自动停并提示按 T（默认 10 m ≈ 单窗宽 235 px；文豪交接区间 7–10 m）")
    ap.add_argument("--blind-push", type=float, default=2.0,
                    help="跟丢时按最后估距盲走的上限(米)；0=关闭。默认 2.0")
    ap.add_argument("--auto-center", action="store_true",
                    help="O 自动接近时先对准：用 Q/E 转向、R/F 升降把目标拉回画面中心再 W；"
                         "默认关（关=只发 W）。仅真飞 --allow-move 手动段生效")
    ap.add_argument("--no-watchdog", dest="watchdog", action="store_false",
                    help="关掉「3 秒框宽没变大就停」的看门狗（默认开）")
    ap.add_argument("--max-approach-s", type=float, default=30.0,
                    help="自动接近最长秒数（默认 30；1.6 m/s ≈ 48 m）")
    ap.add_argument("--offline-video", default=None, help="离线素材：mp4（仿真/录像）")
    ap.add_argument("--offline-step", type=int, default=1, help="离线取帧步长")
    ap.add_argument("--remote-cmd", default=None,
                    help="覆盖远端命令（默认 source…; bash ~/fly.sh；4→3 巡逻为 bash ~/fly_patrol.sh）。"
                         "冒烟测试填 'cat' 就能看到按键原样回来")
    a = ap.parse_args()
    live = bool(a.live)                      # 连不连飞机
    moving = bool(a.allow_move) and live     # 会不会真的动

    if not a.legacy:
        off_frames, off_fps = None, 10.0
        if not live:
            if not a.offline_video:
                a.offline_video = r"D:\Desktop\MiniCPM-V-第一阶段评测汇报\演示录像_红点跟踪到交接.mp4"
            off_frames, off_fps = _yolo_offline_frames(a.offline_video, step=a.offline_step)
        print("启动 YOLO 服务（首次约 5 s）…", flush=True)
        t0 = time.time()
        yf = YoloFinder(weights=a.yolo_weights)
        print("YOLO 就绪（%.1f s）\n" % (time.time() - t0), flush=True)
        # ★ 2026-12-07: dry-run（--live 但不 --allow-move）**绝不执行 fly.sh**。
        #   以前 --live 一律跑 `bash ~/fly.sh` → 飞机照样 arm + 起飞（拆桨放桌上也会推，
        #   靠 takeoff_range_stalled 之类的保护兜住，但会真解锁、真推桨）。
        #   现在改成远端跑 `cat`：按键原样回显，不 arm、不起飞。
        rc = a.remote_cmd
        if live and not moving and not rc:
            rc = "cat"
            print("  ⚠ dry-run：不执行 fly.sh（不 arm、不起飞）—— 远端只跑 cat 回显按键",
                  flush=True)
            print("    （确认无误后，用菜单 4 选 2 / --allow-move 才是真飞）\n", flush=True)
        flight = Flight(live, remote_cmd=rc)
        flight.start()
        keys = Keys()
        try:
            run_yolo_loop(a, live, moving, flight, keys, yf, off_frames, off_fps)
        finally:
            try:
                yf.close()
            except Exception:
                pass
            flight.close()
        return

    print("=" * 70)
    print("  飞行控制台   模式：%s   注入：%s" % (
        "连飞机" if live else "桌面演练",
        "**会真的动**" if moving else "只打印(dry-run)"))
    print("=" * 70)
    print("  I = 问一次窗户（不动飞机）      U = 执行一步（一步一停）")
    print("  Esc = 退出控制台")
    print("  其余键全部原样转发：WASD / R F / Q E / 空格 / T / G / M / L / X / 1-5")
    print("  （Y / Enter / C 也全部透传 —— fly.sh、preflight、arm 的确认要它们）")
    print()

    offline = []
    idx = 0
    if not live:
        import bench_lat_crop as L
        fr = L.load_frames()
        for k in sorted(fr, key=lambda q: fr[q]["d"])[:6]:      # 从最远开始
            f = dict(fr[k])
            f["_z"] = L.FX * L.DOT_D / f["d"]
            offline.append((k, f))
        idx = max(0, min(len(offline) - 1,
                         next((i for i, (k, _) in enumerate(offline) if k == a.frame), 0)))

    print("加载三路融合定位器…（首次 20~45 s：要 import transformers + 加载两个模型）", flush=True)
    t0 = time.time()
    wf = WindowFinder()

    _spin_stop = threading.Event()

    def _spin():
        # 2026-11-26 修：预热完成后要**停**，否则会在"预热完成"之后再补打一行
        #   "…还在加载"，看着像卡住（实机冒烟时就是这么被误会的）。
        while not _spin_stop.wait(5.0):
            if not wf._warm.is_alive():
                return
            print("    …还在加载（已 %.0f s）" % (time.time() - t0), flush=True)

    threading.Thread(target=_spin, daemon=True).start()
    ok = wf.wait_ready(300)
    _spin_stop.set()
    print("预热 %s（%.1f s）\n" % ("完成" if ok else "失败", time.time() - t0), flush=True)
    adv = Advisor(wf)

    flight = Flight(live, remote_cmd=a.remote_cmd)
    flight.start()
    keys = Keys()

    # 2026-11-26 加：明确的"可以按键了"提示。
    #   原来预热完直接进 while 等键、一个字都不打，操作者会以为程序卡死。
    print("=" * 70)
    print("  就绪 —— 可以按键了（下面没有提示符，这是正常的）")
    print("    I   = 问一次窗户（取图+推理在后台，不卡键盘）")
    print("    U   = 执行一步（%s）" % ("**会真的注入按键**" if moving else "只打印 dry-run"))
    print("    Esc = 退出控制台（飞机保持当前状态）")
    print("  其余键原样转发给远端：%s" % flight.remote_cmd)
    print("=" * 70, flush=True)

    try:
        while True:
            k = keys.get()
            if k is None:
                time.sleep(0.01)
                continue
            # ── Esc：退出控制台（不用 Q，Q 在手动段是左转）──────────────
            if k == "\x1b":
                print("\n▌ 退出控制台（飞机保持当前状态，不会降落）")
                break
            # ── I：问一次（任何阶段都安全；取图+推理都在后台线程，不卡键盘）──────
            if k == "i":
                if adv.busy:
                    print("\n▌ 上一问还没回来，等它", flush=True)
                    continue
                adv.ask_async(lambda: grab_frame(live, offline, idx))
                continue
            # ── U：执行一步（只在手动段允许）────────────────────────────
            if k == "u":
                if not adv.advice or adv.advice.get("state") != "ok":
                    print("\n▌ 还没有可用建议 —— 先按 I", flush=True)
                    continue
                if live and moving and not flight.manual_ok:
                    print("\n▌ 现在不是手动段（阶段=%s），不执行。"
                          "等你看到「段 manual」再按 U" % flight.stage, flush=True)
                    continue
                plan = adv.advice.get("_plan") or {"lines": ["无计划"], "bursts": []}
                print("\n▌ 执行计划：", flush=True)
                for ln in plan["lines"]:
                    print("▌    " + ln, flush=True)
                if not plan["bursts"]:
                    print("▌    （没有要执行的动作）", flush=True)
                    continue
                if not moving:
                    print("▌    → dry-run：没有真的发按键。要真动请加 --allow-move", flush=True)
                    continue
                aborted = None
                for key, sec in plan["bursts"]:
                    print("▌    注入 %s %.2f s" % (key.upper(), sec), flush=True)
                    st, kk = flight.burst(key, sec, keypoll=keys.get)
                    if st == "key":
                        print("▌    ★ 注入被 %r 打断 —— 已松手（飞机 0.3 s 内停住）" % kk, flush=True)
                        aborted = kk
                        break
                if aborted is None:
                    print("▌    执行完毕", flush=True)
                    adv.advice = None
                else:
                    # 把打断注入的那个键照常处理掉（Esc 退出 / X 停桨 / L 降落 / 其它透传）
                    if aborted == "\x1b":
                        print("\n▌ 退出控制台（飞机保持当前状态，不会降落）")
                        break
                    adv.advice = None
                    if live and aborted and aborted != "?":
                        flight.send(aborted)
                        print("▌    已转发 %r" % aborted, flush=True)
                continue
            # ── N：桌面演练换帧 ────────────────────────────────────────
            if k == "n" and not live:
                idx = (idx + 1) % len(offline)
                print("▌ 换到 帧%d" % offline[idx][0], flush=True)
                continue
            # ── 其余键：**一律透传**（含 Y / Enter / C / Q / 数字）────────
            if live and k and k != "?":
                flight.send(k)
    except KeyboardInterrupt:
        pass
    finally:
        flight.close()
        wf.close()
        print("已退出")


if __name__ == "__main__":
    # 控制台程序：**跟随当前控制台编码**（chcp 936 → gbk），只把编不出的字符替换掉。
    #   不要强行 utf-8 —— 那会让 cmd 窗口里的中文变乱码。
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    main()
