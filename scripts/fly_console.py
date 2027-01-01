# -*- coding: utf-8 -*-
"""fly_console.py —— 一站式控制台：一个命令行 + 一个网页

它干什么
──────────────────────────────────────────────────────────────
  · 独占一个 SSH 会话跑飞行脚本（默认 source…; bash ~/fly.sh）
  · 本地键（自己消费、不转发；其余键**全部原样转发**给飞机）：
        I      8091 /raw.jpg 无叠框左图+帧号/帧龄 → YOLO(8098) 检测窗户候选
        1-9    候选有效期内选候选（交接后只作 B 窗口备用选窗，绑定所见帧）
        B      合并开关
        O      连续跟踪/远距接近（窗户手动段或 check 的 [仅联调] 分支；默认按 8.5 m
               估算观察位；到点停发+空格，停稳后按 T 交接；新协议 p+ , / .，约 20 Hz）
        U      旧环视巡逻（窗户模式已停用，以免补发 Q/E）；仅旧非窗户手动段保留
        N / [  离线换帧（仅离线演练；--live 时透传）；P 已空出给飞机/文豪
        Esc    退出控制台（不发给飞机）
        T      先停远距、发一次空格并等停稳回显，再单独发 t；等宿主回报进入
               窗户流程后才清远距候选/锁定（等待期间停远距移动，失败可重试）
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
  · 默认 dry-run：O 只跟踪/显示，不发任何控制键
  · 远距只在 drive「[窗户] 手动 WASD/RF/QE」或 check「[仅联调]」后启用；
    文本确认阶段保留 FLY 大写，进入快捷键模式才归一化
  · O 用 p 一次 + ,/./ 约 20 Hz；不发 W/QE/RF；观测龄 >0.45 s、发送断档 >=0.3 s、
    失锁/坏框/手动段退出立即停发且不自动恢复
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
from far_tracker import (FarTracker, FlowTracker,            # noqa: E402
                         appearance_score, enable_log_kf, filter_by_appearance,
                         reset_to_cv_kf)
from far_protocol import FarSender                  # noqa: E402  p + ,/., 发送门控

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
    请求必须绑定操作员当时看到的那帧序号 + 窗格布局；GCS 若发现画面已更新就
    拒绝并提示重选（避免联排窗重排/重分割时点到邻格）。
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
        seq = s.get("seq")
        sig = s.get("panes_sig")
        if seq is None or not sig:
            print("\n▌ 数字选窗：地面端状态没有帧号/窗格签名（旧版 GCS？）—— 请用 B 窗口鼠标点选，"
                  "或更新 window_gcs_far.py 后重试", flush=True)
            return True
        if n < 1 or n > cnt:
            print("\n▌ 近端窗格没有 #%d（当前 %d 个；看网页画面里的金色框编号）" % (n, cnt), flush=True)
            return True
        with open(click_p, "w", encoding="utf-8") as f:
            json.dump({"pane": n, "seq": int(seq), "panes": cnt, "panes_sig": sig,
                       "t": time.time()}, f)
        print("\n▌ 已请求近端窗格 #%d（绑定显示帧 seq=%s，窗格 %d 个）→ 等 READY 后按 K，"
              "再 1.5 秒内回车确认" % (n, seq, cnt), flush=True)
        return True
    except Exception:
        return False


SSH_KEY = str(Path.home() / ".ssh" / "dsh_drone")
DRONE = "visbot@192.168.2.20"
SNAP_RAW = "http://127.0.0.1:8091/raw.jpg?q=95"
OBS_TIMEOUT_S = 1.2
FULL_REANCHOR_S = 0.8
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")   # #36 起飞机终端会用 ANSI 擦行/上移/清屏

# ── 按键注入参数（跟文豪的手动段对齐；改这里）──────────────────────
# 旧的手动/巡逻估算值（--legacy 用）；窗户远距新协议的实际合速度以机载
# TELEOP_XY_SPEED（示例 0.4 m/s）为准，由 Flight 从远端日志解析，不能拿这个 1.6 推算位移。
TELEOP_XY_SPEED = 1.6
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


# 一步的动作量限幅
MAX_FWD_M = 4.0
FWD_STEP_M = 4.0            # 旧 --legacy 控制台的“前进 4 m”（默认 YOLO 路径的 U 已改为环视，不用它）
MAX_DZ_M = 2.0
MAX_YAW_DEG = 25.0

# ── YOLO_LOOP_V1 ── 新交互的阈值
#   交接观察位：**单窗宽像素**（不依赖测距）。2026-12-25 按文豪 #46 新流程：
#   手动交接区间 7–10 m；2026-12-30 文豪建议先按 **8.5 m** 停稳回放验证，停靠目标 4 m。
#   到观察位停发+空格，停稳后按 T 交接；之后他用同帧右目+位姿复核。
#   窗宽估算只用于“到观察位就停发”，不代替双目测距，也不触发自动前飞/盲走。
#   8.5 m 对应：f(1566.1) × 1.5 m ÷ 8.5 m ≈ 276 px（仅对单窗 1.5 m 的粗估）。
STOP_WIN_PX = 276          # 兜底值（8.5 m）；运行时按 --stop-m 重算
MAX_APPROACH_S = 300.0     # 与机载 WINDOW_TASK_TIMEOUT 统一：O 最长 300 s（纯查看也一样）

# ── 环视巡逻（U）── 2026-12-24：U 改成“原地转一圈找窗”（原来的前进 4 m 取消）
SWEEP_STEP_DEG = 45.0      # 每档右转角度（水平 FOV 62.6°，45° 一档有重叠）
SWEEP_SETTLE_S = 0.5       # 转完一档后的停稳等待（s）
SWEEP_MIN_SCORE = 0.50     # “像窗户”的最低 YOLO score
SWEEP_MIN_W_PX = 24        # “像窗户”的最小单窗宽（px，≈100 m 处的窗宽）



# ══════════════════════════════════════════════════════════════════
# 键盘（Windows 原生，不依赖 termios）
# ══════════════════════════════════════════════════════════════════
class Keys(object):
    """Windows 控制台键盘。

    这里**保留大小写原样**返回；本地热键用一份 .lower() 副本判断，转发给远端
    时再按阶段决定是否归一化。文豪的 drive 在起飞确认处严格比较 "FLY"，不能
    在地面就把大写 FLY 改成小写。Shift+数字（!@#...）也必须保持原符号。
    """

    def __init__(self):
        import msvcrt
        self.m = msvcrt

    def get(self):
        """返回一个原始字符（保留大小写），没有则 None。"""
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
            return ch.decode("ascii", "ignore")
        except Exception:
            return None


def _outgoing_char(k, shortcut_mode):
    """转发给远端的字符副本。

    文本确认/起飞提示阶段保留原始大小写（FLY 必须大写）；只有已经进入机载
    快捷键模式（手动段 / 窗户 check / 已交接）才把字母归一化为小写。本地热键
    始终用单独的 .lower() 副本判断，不改这里返回的原字符。
    """
    if k and shortcut_mode and len(k) == 1 and k.isascii() and k.isalpha():
        return k.lower()
    return k


class KeyPump(object):
    """O 期间的独立读键线程：取图/推理/等待都不阻塞接管输入。"""

    def __init__(self, keys, on_key, poll=0.005):
        self.keys = keys
        self.on_key = on_key
        self.poll = poll
        self._stop = threading.Event()
        self._event = threading.Event()
        self.thread = None

    def start(self):
        if self.thread is not None:
            return
        self._stop.clear()
        self._event.set()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="o-keys")
        self.thread.start()

    def stop(self):
        self._stop.set()
        self._event.clear()

    def join(self, timeout=0.25):
        th = self.thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout)

    def _loop(self):
        while not self._stop.is_set():
            try:
                k = self.keys.get()
            except Exception:
                k = None
            if k:
                try:
                    self.on_key(k)
                except Exception as exc:
                    print("\n▌ O 按键处理异常（已忽略）: %r" % (exc,), flush=True)
                continue
            self._event.wait(self.poll)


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
        self._wlock = threading.RLock()
        # ── 阶段跟踪（只根据远端输出判断，绝不猜）──────────────────
        #   pre     : 还没进手动段（fly.sh 的 yes 确认、preflight 的 c、arm 的重试都在这里）
        #   manual  : 手动段 —— **只有这个阶段才允许注入按键**
        #   commit  : 冲刺确认段 —— G 要透传给他
        #   auto    : Detect / Approach / Dash / Land 等自动段
        #   patrol  : 巡逻段（#28: patrol_transit / patrol_scan / patrol_review）
        self.stage = "pre"
        self.manual_ok = False
        self.commit_ok = False
        # 窗户新流程（PR #47 6732663a）单独识别的回显：
        #   window_manual_ok : 看过 "[窗户] 手动 ..."（drive 手动段）
        #   window_check_ok  : 看过 "[仅联调]"（独立 check 入口；没有手动段回显）
        #   window_flow_t    : 最近一次进入 "[窗户] PATROL/SELECT/..." 阶段的时间
        self.window_manual_ok = False
        self.window_check_ok = False
        self.window_mode = False          # 本进程是窗户模式（drive 或 check），直到退出
        self.window_stage = ""
        self.window_stage_t = 0.0
        self.window_flow_t = 0.0
        self.far_enabled_t = 0.0
        self.far_stopped_t = 0.0
        # 机载实际远距合速度（示例 0.4 m/s）；旧控制台常量 1.6 不能用来推算位移
        self.teleop_xy_speed = 0.4
        self.window_task_timeout = 300.0

    def alive(self):
        if not self.live:
            return True
        return self.p is None or self.p.poll() is None

    @property
    def far_ready(self):
        """当前是否允许发 p+方向：窗户手动段，或 check 的 [仅联调] 分支。"""
        return bool((self.window_manual_ok or self.window_check_ok) and self.alive())

    @property
    def shortcut_mode(self):
        """已进入机载快捷键模式（字母可小写化）；文本确认阶段保持原样。"""
        return bool(self.manual_ok or self.window_check_ok
                    or self.window_stage in ("PATROL", "SELECT", "OBSERVE", "READY",
                                             "PENDING", "APPROACH", "DOCKED", "HOLD"))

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
        now = time.time()
        # 机载手动段会打印「合速度 ≤0.4 m/s，P 或直接 T 起共 300s」；只用于显示/看门狗。
        mspd = re.search(r"合速度\s*[^0-9]{0,4}([0-9]+(?:\.[0-9]+)?)\s*m/s", s)
        if mspd:
            try:
                self.teleop_xy_speed = max(0.05, float(mspd.group(1)))
            except ValueError:
                pass

        # 窗户新流程的专属回显：drive 是 "[窗户] 手动 ..."；check 是 "[仅联调]"。
        if ("结束仅联调" in s) or ("视觉源或局部定位失效" in s):
            self.window_check_ok = False
        if "[仅联调]" in s:
            self.window_check_ok = True
            self.window_mode = True
            if "远距 start" in s:
                self.far_enabled_t = now
            if ("远距 stop" in s) or ("远距 timeout" in s):
                self.far_stopped_t = now
        if "[窗户]" in s:
            self.window_mode = True
            if "远距已启用" in s:
                self.far_enabled_t = now
            if ("远距已停发" in s) or ("远距已停" in s):
                self.far_stopped_t = now
            # 精确匹配手动段标题；不能把启动提示
            # "[窗户] T 搜索，点选后 SSH 按 K 并回车，M / 移动键回手动" 误当手动段。
            if re.search(r"\[窗户\]\s*手动(?:\s|$)", s):
                self.window_manual_ok = True
                self.window_stage = "MANUAL"
                self.window_stage_t = now
                self.stage, self.manual_ok, self.commit_ok = "manual", True, False
            else:
                mstage = re.search(
                    r"\[窗户\]\s+(PATROL|BRAKE|SELECT|OBSERVE|READY|PENDING|APPROACH|DOCKED|HOLD|MANUAL)\b",
                    s)
                if mstage:
                    stg = mstage.group(1)
                    self.window_stage = stg
                    self.window_stage_t = now
                    if stg != "MANUAL":
                        self.window_manual_ok = False
                        self.manual_ok = False
                        self.window_flow_t = now
                    else:
                        self.window_manual_ok = True
                        self.manual_ok = True
                elif self.window_stage in ("PATROL", "SELECT", "OBSERVE", "READY",
                                           "PENDING", "APPROACH", "DOCKED", "HOLD"):
                    # 进入窗户流程后，即使再打印 "[窗户] 远距..." 也保持非手动段判定。
                    pass

        if "[gate]" not in s and "[窗户]" not in s:
            return
        old = self.stage
        if "[gate]" in s and (
                ("段 manual" in s) or ("── 手动段" in s) or ("★ 手动段:" in s)):
            self.stage, self.manual_ok, self.commit_ok = "manual", True, False
        elif "[gate]" in s and (
                ("按 **Y** 冲刺" in s) or ("按 G 冲刺" in s)
                or ("按 G " in s and "冲刺" in s)):
            self.stage, self.manual_ok, self.commit_ok = "commit", False, True
            self.window_manual_ok = False
        elif "[gate]" in s and ("段 patrol" in s):
            # 巡逻段（patrol_transit / patrol_scan / patrol_review）—— 不是手动段，U/O 不该注入
            self.stage, self.manual_ok, self.commit_ok = "patrol", False, False
            self.window_manual_ok = False
        elif "[gate]" in s and (
                ("★ T →" in s) or ("段 wait" in s) or ("段 align" in s) or
                ("段 dash" in s) or ("段 brake" in s) or ("段 hold" in s) or \
                ("→ 冲刺" in s) or ("刹停" in s) or ("自动降落" in s) or ("AUTO.LAND" in s)):
            self.stage, self.manual_ok, self.commit_ok = "auto", False, False
            self.window_manual_ok = False
            if "★ T →" in s:
                # 宿主接受 T 的即时回显（drive 的 WindowStep 阶段行稍后才到）；
                # 控制台用它确认“已接管”，随后仍会看到 [窗户] PATROL/SELECT。
                self.window_flow_t = now
        if "[gate]" in s and ("这一次放弃" in s or "放弃:" in s or "回手动段" in s):
            # 任务放弃/回手动：旧远距授权立即失效；下一次 [窗户] 手动 行会重新置位。
            self.window_manual_ok = False
            self.manual_ok = False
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
        if not ch:
            return
        with self._wlock:
            if self.p and self.p.poll() is None:
                try:
                    self.p.stdin.write(ch)
                    self.p.stdin.flush()
                except Exception as e:
                    print("[console] 注入失败: %s" % e, flush=True)

    def send_text(self, s):
        """只允许半角可打印 ASCII（远距协议 p/,/./ 与空格）；不带回车。"""
        if not s:
            return
        if any(not (0x20 <= ord(c) <= 0x7E) for c in s):
            raise ValueError("远距协议只允许半角 ASCII")
        self.send(s)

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
        self.window_manual_ok = False
        self.window_check_ok = False
        try:
            if self.p and self.p.poll() is None:
                self.p.terminate()
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════
# 主循环
# ══════════════════════════════════════════════════════════════════
def grab_frame(live, offline_frames, idx):
    img, tag, _meta = grab_frame_meta(live, offline_frames, idx)
    return img, tag


def grab_frame_meta(live, offline_frames, idx):
    """取一帧并返回 (bgr, tag, meta)。

    live 时从 8091 的 /raw.jpg 取**无叠框的校正左图**（不再使用 /snapshot.jpg，
    避免 YOLO/KLT 跟到自己画的框），同时读取原始帧号、采集时间和帧龄：
      meta = {"seq": int, "capture": float|None, "age": float, "stage": str, "recv": mono}
    """
    if not live:
        k, f = offline_frames[idx]
        return (f["clean"], "帧%d %.1fm" % (k, f.get("_z", 0)),
                {"seq": int(k), "capture": None, "age": 0.0,
                 "stage": "offline", "recv": time.monotonic()})
    import urllib.request
    import urllib.error
    req = urllib.request.Request(SNAP_RAW, headers={"Cache-Control": "no-cache"})
    try:
        with urllib.request.urlopen(req, timeout=OBS_TIMEOUT_S) as r:
            raw = r.read()
            hdrs = r.headers
    except urllib.error.HTTPError as exc:
        raise RuntimeError("8091 /raw.jpg HTTP %s（请更新地面端 window_gcs_far.py）"
                           % exc.code)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("8091 /raw.jpg 解码失败")
    # 8091 /raw.jpg 给的是 960×540 校正左目原图（YOLO/KLT 用）；旧控制台、
    # advice 叠加、F_PX(1566≈1920 宽) 和 8.5m→276px 都是 1920 基准。
    # 这里只在控制台内存里无叠框等比放大到 1920×1080，保持判据/显示坐标一致；
    # 绝不能直接拿 960 原图套 276px（那会把 8.5m 目标变成约 4.25m 才停）。
    if img.shape[1] >= 2 * img.shape[0]:       # 兼容旧并排双目：只取左目
        img = np.ascontiguousarray(img[:, :img.shape[1] // 2])
    if img.shape[1] != 1920 or img.shape[0] != 1080:
        img = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    seq_s = hdrs.get("X-Frame-Seq")
    age_s = hdrs.get("X-Frame-Age")
    if seq_s is None or age_s is None:
        raise RuntimeError("8091 /raw.jpg 缺少 X-Frame-Seq/X-Frame-Age（旧版 GCS？）")
    try:
        seq = int(seq_s)
    except (TypeError, ValueError):
        raise RuntimeError("8091 /raw.jpg 帧号非法: %r" % (seq_s,))
    try:
        age = max(0.0, float(age_s))
    except (TypeError, ValueError):
        raise RuntimeError("8091 /raw.jpg 帧龄非法: %r" % (age_s,))
    capture = None
    cap_s = hdrs.get("X-Frame-Capture")
    if cap_s not in (None, "", "nan", "NaN"):
        try:
            v = float(cap_s)
            capture = v if np.isfinite(v) else None
        except (TypeError, ValueError):
            capture = None
    stage = hdrs.get("X-Frame-Stage") or ""
    meta = {"seq": seq, "capture": capture, "age": age,
            "stage": stage, "recv": time.monotonic()}
    cap_s2 = ("%.3f" % capture) if capture is not None else "-"
    return (img, "raw seq=%s cap=%s age=%.2fs stage=%s" % (seq, cap_s2, age, stage or "-"),
            meta)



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
    # 交接观察位（米）→ 单窗像素宽。文豪 2026-12-30 建议先按 **8.5 m** 回放；
    # 这是基于单窗宽的粗估（f=1566.1, 窗 1.5 m），不是双目测距；联排窗/合框必须现场
    # 用垂距核对，不能把某个像素数当固定真值。最终停靠前会双目复核。
    stop_m = float(getattr(a, "stop_m", 8.5) or 8.5)
    if stop_m < 8.0 or stop_m > 9.0:
        print("▌ ⚠ --stop-m %.2f 超出建议的 8–9 m；交接距离仍以现场/双目复核为准" % stop_m,
              flush=True)
    stop_px = int(round(F_PX * WIN_M / max(1.0, stop_m)))
    # 新协议不再盲走、不再定时发 W；blind_max 仅为旧参数兼容保留，永远不会触发。
    watchdog = bool(getattr(a, "watchdog", True))
    st = {"cands": None, "tracker": None, "sel": None, "idx": 0,
          "frame": None, "t_sel": 0.0, "quit": False, "t_adv": 0.0, "handoff": False,
          "handoff_pending": False, "t_phase": None, "t_sent_t": 0.0,
          "far_stop_needed": False, "far_space_t": 0.0, "stop_retry_allowed": False,
          "frame_meta": None, "det_busy": False, "det_done": None}

    def grab():
        if live:
            return grab_frame_meta(live, offline_frames or [], 0)
        k, f = offline_frames[st["idx"] % len(offline_frames)]
        return (f["clean"], "帧%d" % k,
                {"seq": int(k), "capture": None, "age": 0.0,
                 "stage": "offline", "recv": time.monotonic()})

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
    print("  I = 检测出候选    1-9/#0/Shift+1..0 = 选 #1..#20    B = 合并开关    O = 连续跟踪/远距（默认 8.5 m 停发；p + , / .）")
    print("  U = 旧环视（窗户模式已停用，不再补发 Q/E/R/F；仅旧非窗户手动段保留）")
    print("  N/[ = 离线换帧    Esc = 退出")
    print("  T：O 中只打断（发空格）；停稳后再按 T，确认停稳→单发 t→等宿主接受才清选择")
    print("  其余键全部原样转发：WASD / R F / Q E / 空格 / M / L / X / Y / V / 回车")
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
                _meta = None
                if _i is None:                       # I 键：取图也放后台（grab_frame 自带 5 s 超时）
                    try:
                        _i, _tag_out, _meta = grab()
                    except Exception as e:
                        print("\n▌ 取图失败: %s: %s" % (type(e).__name__, e), flush=True)
                        return
                    if _i is None:
                        print("\n▌ 取到空图", flush=True)
                        return
                    st["frame"] = _i
                    st["frame_meta"] = _meta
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

    def _send_key(ch):
        """主循环透传：文本确认保留大小写，快捷键模式用归一化后的副本。"""
        if live and ch and ch != "?":
            flight.send(_outgoing_char(ch, flight.shortcut_mode))

    def _clear_far_selection(text):
        st.update({"cands": None, "tracker": None, "sel": None, "handoff": True,
                   "handoff_pending": False, "t_phase": None,
                   "far_stop_needed": False, "far_space_t": 0.0,
                   "stop_retry_allowed": False})
        try:
            _w, _h = ((st["frame"].shape[1], st["frame"].shape[0])
                      if st["frame"] is not None else (1920, 1080))
            write_advice_yolo([], None, merge, None, None, _w, _h, text=text)
        except Exception:
            pass

    def _service_t():
        """非阻塞服务 T 时序：空格停稳确认 → 单发 t → 等宿主进入窗户流程才清选择。"""
        phase = st.get("t_phase")
        if not phase:
            return
        now = time.time()
        if phase == "stop_wait":
            if flight.far_stopped_t >= float(st.get("t_stop_wait_from", now)) - 0.05:
                st["t_phase"] = "handoff_wait"
                st["t_sent_t"] = now
                st["stop_retry_allowed"] = False
                flight.send("t")
                print("\n▌ T：已确认远距停稳 → 单独发 t；等待宿主进入窗户流程"
                      "（确认前保留远距选择、不再发方向）", flush=True)
            elif now > float(st.get("t_stop_wait_deadline", now + 1.5)):
                st["t_phase"] = None
                st["handoff_pending"] = False
                st["stop_retry_allowed"] = True
                print("\n▌ T：1.5 s 内没看到『远距已停发/stop』回显 → 未发 t；"
                      "选择保留；重按 T 会重新发一次空格再等停稳", flush=True)
        elif phase == "handoff_wait":
            if flight.window_check_ok:
                # 独立 check 的 bench 接受 T 时静默，没有 B 窗口/窗户阶段回显；
                # 这里不算 drive 的“宿主已接管”，不清远距选择。
                st["t_phase"] = None
                st["handoff_pending"] = False
                print("\n▌ check 模式：T 已发出（bench 静默接受，无 B 窗口/无窗户阶段回显）；"
                      "保留远距选择，不按 drive 接管清除", flush=True)
                return
            if flight.window_flow_t >= float(st.get("t_sent_t", now)) - 0.05:
                _clear_far_selection("已交接（等待宿主接管后清空）")
                print("\n▌ 宿主已进入窗户流程 → 现在才清空远距选择；"
                      "B 窗口 SELECT 点单格，READY 后 K + 回车确认", flush=True)
            elif now - float(st.get("t_sent_t", now)) > 4.0:
                # 不再立刻判失败：宿主接受行可能比预期晚到（网络/显示刷新）。
                # 保留选择并继续观察 8 s，仍不自动重发、不恢复前进。
                st["t_phase"] = "handoff_late"
                print("\n▌ T：4 s 内没看到宿主接受回显 → 先保留远距选择，继续观察 8 s "
                      "迟到接受；不会自动重发 t、不会恢复前进", flush=True)
        elif phase == "handoff_late":
            if flight.window_flow_t >= float(st.get("t_sent_t", now)) - 0.05:
                _clear_far_selection("已交接（迟到接受后清空）")
                print("\n▌ 宿主迟到接受 T → 现在才清空远距选择；"
                      "B 窗口 SELECT 点单格，READY 后 K + 回车确认", flush=True)
            elif now - float(st.get("t_sent_t", now)) > 12.0:
                st["t_phase"] = None
                st["handoff_pending"] = False
                print("\n▌ T：12 s 内仍未看到宿主接受回显 → 保留远距选择；"
                      "不会自动恢复前进，可停稳后重试 T", flush=True)

    while True:
        if st.get("quit"):                 # U 注入中 / O 自动接近中按 Esc 置的退出标记（以前设了没人看）
            print("\n▌ 退出控制台（飞机保持当前状态）", flush=True)
            break
        _service_t()
        if (st.get("handoff") and not st.get("handoff_pending")
                and flight.window_manual_ok):
            # 窗户保持结束/回退后宿主重新打印 [窗户] 手动：允许下一轮远距选择
            st["handoff"] = False
            st["far_stop_needed"] = False
            print("\n▌ 飞机已回到窗户手动段 → 可重新 I/选号/O（上一轮远距选择仍为空闲）",
                  flush=True)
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
        kl = k.lower() if isinstance(k, str) else k
        # 2026-12-30：H = 显示/隐藏在网页识别画面里的文豪近端框（本地键，不转发飞机，
        # 也不打断 U/O 自动流程；旧远距框仍由 I 触发，两层允许重叠）。
        if kl == "h":
            _toggle_newview()
            continue
        if st.get("sweep_active"):
            # 环视在后台线程转（2026-12-24）：主循环始终在读键 → 任何键都让环视停转；
            # 'l' 等飞行键照常往下透传给飞机（保证“任何时候 L 都能降落”）。
            _sev = st.get("sweep_stop")
            if _sev is not None and not _sev.is_set():
                _sev.set()
                print("\n▌ 环视：收到按键 %r → 停止转（该键照常处理）" % k, flush=True)
            if kl == "\x1b":
                _t0 = time.time()
                while st.get("sweep_active") and time.time() - _t0 < 1.0:
                    time.sleep(0.02)
                print("\n▌ 退出控制台（飞机保持当前状态）")
                break
            if kl in "iubogt" or _cand_no_for_key(k) is not None:
                # 2026-12-30：等环视真正停下后继续处理这个键（I 可立即重新检测 / T 可交接），
                # 不再要求用户再按一次。
                _t0 = time.time()
                while st.get("sweep_active") and time.time() - _t0 < 1.5:
                    time.sleep(0.02)
                print("▌ 环视已停：继续处理按键 %r" % k, flush=True)
            elif kl not in "lx":
                # 2026-12-30：WASD/RF/QE/空格等手动键也必须等环视转停后再交飞机，
                # 避免自动 e 和手动键混在一批；L/X 紧急键不等，立即往下透传。
                _t0 = time.time()
                while st.get("sweep_active") and time.time() - _t0 < 1.5:
                    time.sleep(0.02)
            # 其它键（l / w a s d r f q e / 空格 / ...）→ 走下面的正常处理（透传给飞机）
        if kl == "\x1b":
            print("\n▌ 退出控制台（飞机保持当前状态）")
            break
        # ---- I：检测 ----
        if kl == "i":
            # 2026-12-30：T 交接后（新 host 窗户流程）不能再靠 I 重置 handoff；
            # 交接前随时按 I 都会重新取图检测，不受影响。
            if st.get("handoff"):
                print("\n▌ 已交接给窗户流程：不再用远距 I 检测；H 可选把文豪画面叠到网页；"
                      "请在 B 检测窗口点选目标窗格（或按数字 1/2.. 等价点窗格中心）；"
                      "READY 后按 K+回车确认", flush=True)
                continue
            if st.get("handoff_pending"):
                print("\n▌ T 正在等待宿主接管/停稳确认：保留远距选择，暂不重检；"
                      "请稍候（失败后会自动解除等待，可重试 T）", flush=True)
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
            if st.get("handoff_pending"):
                print("\n▌ T 正在等待宿主接管确认：暂不选窗/不改远距选择，请稍候", flush=True)
                continue
            if st.get("handoff"):
                if flight.window_mode:
                    # 窗户流程数字只作“备用选窗格”。画面已更新/未到 SELECT/
                    # 窗格对不上时提示重选，绝不把数字透传给飞机当成别的东西。
                    if kl.isdigit() and kl != "0" and _try_pane_click(kl):
                        continue
                    print("\n▌ 近端选窗画面未就绪或已更新，未发送数字；请重看 B 窗口后"
                          "用鼠标点单格（或稍后重按数字）", flush=True)
                    continue
                _send_key(k)
                continue
            if live and moving and not flight.manual_ok and not flight.window_check_ok:
                _send_key(k)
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
                print("▌   → 已隐藏其它框，只留绿色跟踪框；按 O 才会每帧持续更新（纯查看不发控制；真飞到 %.1f m 停）"
                      % stop_m, flush=True)
                print("▌     不按 O 时框停在锁定位置；按 WASD 自己靠近也请按 O 启动连续跟踪；到观察位按 T 交接",
                      flush=True)
                push_advice(text="锁定 #%d" % no)
                continue
            if cl is not None:
                print("\n▌ 候选已过期（>%.0f s），选号键按原样透传；要选请重按 I"
                      % CandidateList.TTL, flush=True)
            _send_key(k)
            continue
        # ---- B：合并开关 ----
        if kl == "b":
            if st.get("handoff_pending"):
                print("\n▌ T 正在等待宿主接管确认：暂不切换合并/重检，请稍候", flush=True)
                continue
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
        if kl == "u":
            if st.get("handoff_pending"):
                print("\n▌ T 正在等待宿主接管确认：暂不环视，请稍候", flush=True)
                continue
            if live and (flight.window_manual_ok or flight.window_check_ok):
                print("\n▌ 窗户新协议：U 环视停用（不再发 Q/E/R/F）。"
                      "请用 I → 选号 → O；方向由机载按 , / . 平滑处理", flush=True)
                continue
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
                                img, tag, _meta = grab()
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

        # ---- O：连续跟踪 + 远距协议（p 一次，然后 , / . 约 20 Hz）----
        if kl == "o":
            if live and st.get("handoff_pending"):
                print("\n▌ T 正在等待停稳/宿主接管确认：暂不重新进入 O；失败解除后可重试", flush=True)
                continue
            # 已交接 → 透传给飞机；真飞且既不在手动段、也不在 check [仅联调] → 透传
            # （例如巡逻提示 "no" 的 o）。drive 的远距只认 [窗户] 手动 回显。
            if live and (st.get("handoff") or (moving and not flight.manual_ok
                                              and not flight.window_check_ok)):
                _send_key(kl)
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
            if moving and not flight.far_ready:
                print("\n▌ 未收到窗户手动段回显（drive 的『[窗户] 手动』）或独立 check 回显"
                      "（『[仅联调]』）—— 不进入 O、不发 p；请先核对 WINDOW_LIVE 与阶段",
                      flush=True)
                continue
            max_appr = 300.0
            if not live:
                # 离线回放可短一点便于调试；真机/纯查看统一 300 s，不再有 30/60 s 截断
                max_appr = max(1.0, float(getattr(a, "max_approach_s", 300.0) or 300.0))
            print("\n▌ 连续跟踪/远距（单窗宽 ≥%d px ≈ %.1f m / 跟丢 / 按键 即停；最长 %.0f s）"
                  % (stop_px, stop_m, max_appr), flush=True)
            if not moving:
                print("▌   纯查看：只跟踪/显示，不发任何控制键（最长 300 s）；"
                      "使用 8091 /raw.jpg 无叠框左图 + 帧号/帧龄", flush=True)
            else:
                print("▌   新协议：新帧确认目标后发一次 p + 首个方向；之后每拍只发 , 左前 / "
                      "/ 正前 / . 右前（约 20 Hz）；不补 W/QE/RF", flush=True)
                print("▌   p 后等『远距已启用 / 远距 start』回显；未见到就停，不自动重发 p", flush=True)
            reason = "达到上限(%.0f s)" % max_appr
            t_start = time.monotonic()
            pushed = 0
            # 2027-01-01：每轮 O 都从 CV-KF 重新衡量帧率；若上次没重新选窗、
            # 直接再按 O，先还原运动模型，避免上一轮的 log-KF 残留到高帧率轮。
            reset_to_cv_kf(tr)
            w_hist = []                      # (t, wpx) 用于"没在接近"看门狗
            stall = {"n": 0}
            flow = FlowTracker()
            app_gray = None                  # 上一成功帧的灰度/框：重锚外观核验模板
            app_box = None
            low_kf_on = False                # 本轮是否已切到低帧率 log-KF
            app_rej = 0
            flow_run = 0
            yolo_miss = 0
            last_full_t = time.monotonic()
            frame_dt_ema = None
            prev_seq = None
            prev_seq_t = None
            flow_cap = 8 if moving else 15   # 连续光流兜底帧上限，防长期漂移
            o_warned = [False]
            st["far_stop_needed"] = False
            st["far_space_t"] = 0.0
            st["stop_retry_allowed"] = False
            try:
                start_seq = (st.get("frame_meta") or {}).get("seq")
            except Exception:
                start_seq = None
            round_wall = time.time()
            sender = None
            if moving:
                def _far_gate():
                    return (flight.far_ready,
                            flight.far_enabled_t >= round_wall,
                            flight.alive())

                sender = FarSender(send_fn=flight.send, gate_fn=_far_gate)
                try:
                    sender.begin_round(threaded=True, min_seq=start_seq)
                except Exception as exc:
                    sender.stop()
                    print("\n▌ 上一轮远距发送线程仍未退出，暂不进入 O（请稍后重按 O）: %r"
                          % (exc,), flush=True)
                    continue
            o_ctl = {"active": True, "reason": None, "stop_sent": False,
             "round_wall": round_wall}
            revoke_cn = {
                "tracking_invalid": "新帧跟踪无效/读框异常（已停发）",
                "tracking_lost": "新帧跟踪失锁（已停发）",
                "stale_observation": "超过 0.45 s 没有新的有效观测（已停发）",
                "send_gap": "发送线程间隔 ≥0.3 s（已停发，不恢复）",
                "no_enable_echo": "p 后未看到『远距已启用/start』回显（已停发，不重发 p）",
                "left_manual_or_check": "已退出手动段 / [仅联调] 分支（已停发）",
                "remote_exit": "远端 SSH 进程已退出（已停发）",
                "sender_error": "发送线程异常（已停发）",
                "bad_direction": "方向字符非法（已停发）",
            }

            def _mark_space():
                if moving and sender is not None and sender.p_sent:
                    st["far_space_t"] = time.time()
                    o_ctl["stop_sent"] = True

            def _handle_o_key(ch):
                """O 独立读键线程：接管/紧急键立即行动；不依赖取图或推理。

                任何会结束 O 的键都先撤销发送线程（并由发送器互斥地转发/空格），
                之后主循环/发送线程都不可能补发旧方向。"""
                kk = ch.lower() if isinstance(ch, str) else ch
                if not o_ctl.get("active"):
                    # O 正在收尾的极短窗口里，紧急键仍必须送出去，不能被吞掉
                    if kk == "\x1b":
                        st["quit"] = True
                    elif kk in ("l", "x"):
                        if moving:
                            flight.send(kk)
                    elif kk == "h":
                        _toggle_newview()
                    elif kk != "o":
                        # 其余键交给主循环按原语义处理（不丢键、不乱序）
                        st.setdefault("defer", []).append(ch)
                    return

                if kk == "h":
                    _toggle_newview()
                    return
                if kk == "o":
                    if not o_warned[0]:
                        o_warned[0] = True
                        print("\n▌ O 进行中（再按 O 忽略）；要停按其它键（L/X 立即透传）",
                              flush=True)
                    return
                if kk in (",", ".", "/", "p"):
                    # 方向/p 只由发送线程按目标偏差自动发；键盘上的这两个字符不重复注入
                    return
                o_ctl["active"] = False
                if kk == "\x1b":
                    if sender is not None:
                        p_was = sender.p_sent
                        sender.request_stop(send_space=True, reason="esc")
                        if p_was:
                            _mark_space()
                    st["quit"] = True
                    o_ctl["reason"] = "Esc 退出（已停发远距）"
                    return
                if kk in ("l", "x"):
                    if sender is not None:
                        sender.takeover_send(kk)      # 先撤销自动输出，再立即转发
                    elif moving:
                        flight.send(kk)
                    o_ctl["stop_sent"] = True
                    o_ctl["reason"] = "紧急接管 %s（立即转发，已停自动发送）" % kk.upper()
                    return
                if kk == "t":
                    # 活动中直接 T：只打断远距；发一次空格，不转发 t。停稳后由用户再按 T。
                    if sender is not None:
                        if sender.p_sent:
                            sender.takeover_send(" ")
                            _mark_space()
                        else:
                            sender.revoke("t_interrupt")
                    elif moving:
                        flight.send(" ")
                    o_ctl["reason"] = ("T 中断远距（已发空格，未发 t）；"
                                       "停稳后请再按一次 T 交接")
                    return
                if (kk in "iubogt" or _cand_no_for_key(ch) is not None
                        or ((not live) and kk in ("n", "["))):
                    if sender is not None:
                        p_was = sender.p_sent
                        sender.request_stop(send_space=True, reason="local_key")
                        if p_was:
                            _mark_space()
                    elif moving:
                        flight.send(" ")
                    st.setdefault("defer", []).append(ch)
                    o_ctl["reason"] = "本地键 %r 中断（已停发，按键稍后交给主循环）" % ch
                    return
                # 其它按键 = 人工接管/手动控制键：撤销后立即转发这个键本身
                out = _outgoing_char(ch, True)
                if sender is not None:
                    sender.takeover_send(out)
                elif moving:
                    flight.send(out)
                if moving and out == " ":
                    _mark_space()
                o_ctl["stop_sent"] = True
                o_ctl["reason"] = "手动接管 %r（已停发自动方向）" % out

            pump = KeyPump(keys, _handle_o_key)
            pump.start()

            try:
                while True:
                    if o_ctl.get("reason"):
                        reason = o_ctl["reason"]
                        break
                    if not o_ctl.get("active"):
                        reason = "O 已停止"
                        break
                    if time.monotonic() - t_start > max_appr:
                        reason = "超时(%.0f s)" % max_appr
                        break
                    if moving and not flight.alive():
                        reason = "远端 SSH 进程已退出（停发）"
                        break
                    if moving and not flight.far_ready:
                        reason = "已退出手动段/[仅联调] 分支（停发）"
                        o_ctl["no_t"] = True
                        break
                    if sender is not None and sender.revoked_reason:
                        reason = revoke_cn.get(sender.revoked_reason,
                                              "发送端停止: %s" % sender.revoked_reason)
                        if sender.revoked_reason in ("left_manual_or_check", "remote_exit"):
                            o_ctl["no_t"] = True
                        break
                    if (sender is not None and not sender.p_sent
                            and time.monotonic() - t_start > 3.0):
                        # 按 O 后必须在 3 s 内拿到新帧有效目标；GCS 重启/帧号不前进/
                        # 帧龄一直过旧时别让 O 空等 300 s。
                        reason = ("O 后 3 s 内没有新帧确认目标（可能帧号未前进/帧龄过旧/跟踪无效）"
                                  "；请重按 I 重新检测后再 O")
                        break
                    if (moving and sender is not None and sender.p_sent
                            and flight.far_stopped_t > max(round_wall, flight.far_enabled_t)):
                        # 机载窗户回执失效/0.3s 方向断流/超时/人工接管后会主动停远距；
                        # 地面必须同步停发，不能继续对已停的会话发方向。
                        reason = ("机载远距已停发（回执失效/断流/超时/接管）—— 已同步停发；"
                                  "继续远距须重新按 O 发 p，不会自动补发")
                        o_ctl["host_stopped"] = True
                        break
                    if not live:
                        # 离线演示：每次迭代推进 1 帧（快速播放，方便看效果）
                        st["idx"] = (st["idx"] + 1) % len(offline_frames)
                    try:
                        img, tag, meta = grab()
                    except Exception as e:
                        reason = "取图失败（停发）: %s" % e
                        break
                    if img is None:
                        time.sleep(0.05)
                        continue
                    st["frame"] = img
                    st["frame_meta"] = meta
                    # 估计**源帧**间隔（只在新 seq 到达时更新）：仅低帧率时加 0.8 s
                    # 全图重锚；10/30 fps 仍按每 10 帧，避免 10 fps 下过度重锚反而跳框。
                    try:
                        seq_now = meta.get("seq")
                        recv_now = float(meta.get("recv"))
                    except Exception:
                        seq_now, recv_now = None, None
                    if seq_now is not None and seq_now != prev_seq and recv_now is not None:
                        if prev_seq is not None and prev_seq_t is not None:
                            dt_src = recv_now - prev_seq_t
                            if 0.005 < dt_src < 5.0:
                                frame_dt_ema = (dt_src if frame_dt_ema is None
                                                else 0.7 * frame_dt_ema + 0.3 * dt_src)
                        prev_seq, prev_seq_t = seq_now, recv_now
                    low_fps = frame_dt_ema is not None and frame_dt_ema >= 0.13
                    if low_fps and not low_kf_on:
                        # 2027-01-01：低帧率（<=7.7 fps）才切 log-size + 阻尼 KF(tau=1.5 s)；
                        # 30/10 fps 保持原 CV-KF。5 fps 离线 A/B：tau=1.5 时 4/4 到达，
                        # 30->5 fps 中途降帧 8/8 到达；tau=0.5/1.0 会漂窗，tau=4.0 会让 v3 不到点。
                        enable_log_kf(tr)
                        low_kf_on = True
                        print("\n▌ 低帧率（源帧间隔≈%.2f s）→ 切换 log-size/阻尼 KF(tau=1.5 s)；"
                              "全图重锚帧启用外观核验" % frame_dt_ema, flush=True)
                    # 高/低分两段关联（ByteTrack 思路）：低分框只用于关联，不用于发现新目标。
                    # 取图/推理都在这个线程里，接管键由 KeyPump 另一个线程读取；
                    # 发送线程按帧龄与接管状态自行停发，不会被这里的 0.8 s 推理卡住。
                    # 每 10 帧全图重锚；连续靠光流/coast 时提前全图重锚（低帧率时更稳）
                    # 低帧率（源帧间隔≥0.13 s，约≤7.7 fps）时每 0.8 s 额外全图重锚：
                    # 5 fps 原来 10 帧要等 2 s，ROI 尺度累计偏小；离线 5 fps 回放
                    # 实测 v3 从 241→353 px、v4 不丢帧率 89%→100%；6/7.5 fps 也都
                    # 在到点前不丢并到达 276 px。10 fps 实测 0.8 s 重锚反而让 v3
                    # 提前丢，所以只对低帧率启用（10/30 fps 仍按每 10 帧）。
                    t_full = time.monotonic()
                    use_full = ((pushed % 10 == 0)
                                or (low_fps and t_full - last_full_t >= FULL_REANCHOR_S)
                                or (flow_run >= 3) or (yolo_miss >= 3))
                    if use_full:
                        last_full_t = t_full
                    st["det_busy"] = True
                    try:
                        if use_full:
                            r = yf.detect(img, conf=0.05, merge=merge,
                                          merge_gap=a.merge_gap, topk=20, timeout=8.0)
                        else:
                            rx1, ry1, rx2, ry2 = _roi_for_box(img.shape, tr.box)
                            crop = img[ry1:ry2, rx1:rx2]
                            rr = yf.detect(crop, conf=0.05, imgsz=640, merge=False,
                                           topk=20, timeout=8.0)
                            rr["boxes"] = [[b[0] + rx1, b[1] + ry1,
                                            b[2] + rx1, b[3] + ry1, b[4]]
                                           for b in rr.get("boxes", [])]
                            r = rr
                    except Exception as e:
                        reason = "YOLO 检测失败（停发）: %s: %s" % (type(e).__name__, e)
                        break
                    finally:
                        st["det_busy"] = False
                    try:
                        high = [b for b in r["boxes"] if b[4] >= a.yolo_conf]
                        low = [b for b in r["boxes"] if 0.05 <= b[4] < a.yolo_conf]
                    except Exception as e:
                        reason = "检测结果结构异常（停发）: %s: %s" % (type(e).__name__, e)
                        break
                    gray_now = None
                    if use_full and app_gray is not None and app_box is not None:
                        # 2027-01-01：只在全图重锚帧做外观/上下文核验（阈值 0.30，
                        # 4 段校准：正样本 102/104 保留、负样本 143/2488 误收）。
                        try:
                            gray_now = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                            high, low, rej = filter_by_appearance(
                                high, low, tr, app_gray, app_box, gray_now, th=0.30)
                            app_rej += int(rej)
                        except Exception:
                            pass
                    try:
                        ok, tsrc = tr.update(high, low)
                    except Exception as e:
                        reason = "跟踪更新异常/读框失败（停发）: %s: %s" % (type(e).__name__, e)
                        break
                    # 2026-12-30：YOLO 短时漏检 → KLT 光流兜底（视频里“连续 21 帧无观测”）
                    if ok:
                        flow_run = 0
                        try:
                            if gray_now is None:
                                gray_now = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                            flow.reset(gray_now, tuple(tr.box))
                        except Exception:
                            pass
                    # 远段（单窗宽<160px≈>15m）容错更高：光流兜底帧数放宽（真飞 12 / 纯查看 20）；
                    # 近段保持严格（真飞 8 / 纯查看 15），避免临近交接时被光流带偏。
                    far_now = tr.window_width_px() < 160.0
                    flow_cap_now = ((12 if moving else 20) if far_now else flow_cap)
                    if not ok and flow_run < flow_cap_now:
                        try:
                            if gray_now is None:
                                gray_now = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                            prop = flow.step(gray_now) if flow.ready else None
                        except Exception:
                            prop = None
                        if prop is not None:
                            # 优先采用与光流预测框重合的 YOLO 框（刷新尺度），否则用光流框
                            chosen, best = None, 0.35
                            for b in r["boxes"]:
                                v = _box_iou_xyxy(prop, b)
                                if v > best:
                                    best, chosen = v, b[:4]
                            if (chosen is not None and app_gray is not None
                                    and gray_now is not None):
                                try:
                                    sa = appearance_score(app_gray, app_box,
                                                          gray_now, chosen)[2]
                                    if sa < 0.22 and _box_iou_xyxy(prop, chosen) < 0.7:
                                        chosen = None
                                except Exception:
                                    pass
                            box_use = chosen if chosen is not None else prop
                            try:
                                tr.accept(box_use, source="flow")
                            except Exception as e:
                                reason = "光流框更新异常（停发）: %s: %s" % (
                                    type(e).__name__, e)
                                break
                            ok, tsrc = True, "flow"
                            flow_run += 1
                            try:
                                flow.reset(gray_now, tuple(tr.box))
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
                    if ok:
                        # 外观核验模板只跟着“成功帧”走（含光流兜底帧）
                        try:
                            if gray_now is None:
                                gray_now = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                            app_gray = gray_now
                            app_box = [float(v) for v in tr.box]
                        except Exception:
                            pass
                    try:
                        wpx = float(tr.window_width_px())
                    except Exception as e:
                        reason = "读取跟踪框宽异常（停发）: %s: %s" % (type(e).__name__, e)
                        break
                    if not np.isfinite(wpx) or wpx <= 0:
                        reason = "跟踪框宽非法（停发）"
                        break
                    # 把这一帧（原始帧号 + 帧龄 + 跟踪结果）交给远距发送器。
                    # 同一帧号重复返回不会续期；开始发送后，新帧失锁/坏框/超时立即停发。
                    if sender is not None:
                        try:
                            box_now = tr.box if ok else None
                            lost_now = bool(getattr(tr, "lost", False))
                            sender.observe(
                                meta.get("seq"), bool(ok),
                                box_now, img.shape[1],
                                source_age=float(meta.get("age") or 0.0),
                                lost=lost_now)
                        except Exception:
                            sender.revoke("observe_error")
                        if sender.revoked_reason:
                            # 接管键先撤销发送器，再转发；这里的 revoked_reason
                            # 是 "takeover"，要优先用按键线程留下的更具体原因。
                            reason = o_ctl.get("reason") or revoke_cn.get(
                                sender.revoked_reason,
                                "发送端停止: %s" % sender.revoked_reason)
                            if sender.revoked_reason in ("left_manual_or_check", "remote_exit"):
                                o_ctl["no_t"] = True
                            break
                    if not ok and tr.lost:
                        reason = getattr(tr, "reason", "") or (
                            "跟丢（连续 %d 帧没检到）" % tr.missed)
                        break
                    if ok and wpx >= stop_px:
                        reason = ("到达观察位（单窗宽 %.0f px ≥ %d px ≈ %.1f m）"
                                  % (wpx, stop_px, stop_m))
                        break
                    # 看门狗（真飞自动前进时）：按**实际经过时间 + 位移**判断，不数样本。
                    # 2 s 窗口仍没接近记一次，连续两次才停。预期前进位移按机载
                    # TELEOP_XY_SPEED（示例 0.4 m/s）算（斜向取 /√2），不用控制台 1.6。
                    # 远距 1 px 框宽误差会被放大成较大距离误差：用 1.5σ 上界判断，
                    # 50 m 附近不会因几像素抖动误停；近距离/不前进时仍能停。
                    now = time.monotonic()
                    centering = False
                    if live and moving and watchdog and sender is not None \
                            and sender.p_sent and sender.echo_seen and ok and wpx > 0:
                        w_hist.append((now, wpx))
                        w_hist = [x for x in w_hist if now - x[0] <= 8.0]
                        base = next((x for x in w_hist if now - x[0] >= 2.0), None)
                        if base is not None and base[1] > 0:
                            dt = now - base[0]
                            d0 = F_PX * WIN_M / max(1.0, base[1])
                            d1 = F_PX * WIN_M / max(1.0, wpx)
                            moved = d0 - d1
                            comp = float(flight.teleop_xy_speed)
                            if sender.side in (",", "."):
                                comp /= math.sqrt(2.0)
                            expect = comp * dt
                            sigma = (d1 * d1) / max(1.0, F_PX * WIN_M)  # 1 px 框宽误差
                            upper = moved + 1.5 * sigma
                            if expect > 0.05 and upper < 0.30 * expect:
                                stall["n"] += 1
                                if stall["n"] >= 2:
                                    reason = (
                                        "%.1f s 内估距最多近了 %.2f m（含框宽误差；按机载 %.2f m/s "
                                        "预期约 %.2f m）→ 连续两次可能没在接近，先停发" %
                                        (dt, upper, comp, expect))
                                    break
                            else:
                                stall["n"] = 0
                    else:
                        w_hist = []
                        stall["n"] = 0
                    push_advice(ms={"total": round(r["ms"], 1)},
                                text=("接近中 %.0f px" % wpx)
                                + ("（光流）" if (ok and tsrc == "flow") else "")
                                + (" 侧向:%s" % sender.side if (sender is not None and sender.side) else ""),
                                track_state=("live" if ok else "coast"))
                    if pushed % 10 == 0:
                        print("▌   %s  单窗宽 %5.0f px  估距 %5.1f m%s"
                              % (tag, wpx, F_PX * WIN_M / max(1.0, wpx),
                                 ("  方向 %s" % sender.side) if (sender is not None and sender.side) else ""),
                              flush=True)
                    pushed += 1
            finally:
                pump.stop()
                pump.join(0.2)
                if sender is not None:
                    if (moving and not o_ctl.get("stop_sent") and not o_ctl.get("no_t")
                            and not o_ctl.get("host_stopped")):
                        p_was = sender.p_sent
                        sender.request_stop(send_space=True, reason="o_end")
                        if p_was:
                            st["far_space_t"] = time.time()
                    sender.stop()
                    st["far_stop_needed"] = bool(moving and sender.p_sent
                                                 and not o_ctl.get("no_t")
                                                 and not o_ctl.get("host_stopped"))
                else:
                    st["far_stop_needed"] = False
            try:
                _wlast = float(tr.window_width_px())
                _dlast = tr.dist_m()
            except Exception:
                _wlast, _dlast = 0.0, 0.0
            print("▌ O 停止：%s；最后单窗宽 %.0f px，估距 %.1f m%s"
                  % (reason, _wlast, _dlast,
                     ("；p 已发一次，方向共 %d 次，启用回显=%s"
                      % (sender.send_count, sender.echo_seen)) if sender is not None else ""),
                  flush=True)
            try:
                push_advice(ms={}, text=("已停止：%s" % reason)[:30], track_state="stop")
            except Exception:
                pass
            if "观察位" in reason:
                print("▌   ★ 已到观察位：已停方向发送；请确认停稳后按 T 交接"
                      "（若已发空格，会先等停稳回显再单发 t）", flush=True)
            elif moving and sender is not None and sender.p_sent:
                print("▌   远距已停发；可接管/检查回显。若要交接，按 T（先等停稳确认再单发 t）",
                      flush=True)
            continue
        # ---- 离线换帧 ----
        if kl == "n" and not live:
            st["idx"] = (st["idx"] + 1) % len(offline_frames)
            st["frame"] = offline_frames[st["idx"]][1]["clean"]
            print("▌ 换到 %s" % offline_frames[st["idx"]][0], flush=True)
            continue
        if kl == "[" and not live:
            st["idx"] = (st["idx"] - 1) % len(offline_frames)
            st["frame"] = offline_frames[st["idx"]][1]["clean"]
            print("▌ 换到 %s" % offline_frames[st["idx"]][0], flush=True)
            continue
        # ---- T：停发/停稳确认 → 单发 t → 等宿主进入窗户流程后才清选择 ----
        if kl == "t":
            if st.get("handoff_pending"):
                if st.get("t_phase") == "handoff_late":
                    print("\n▌ T 已发出，正在观察迟到接受（未确认前保留远距选择、"
                          "不自动重发）；若宿主进入流程会自动清选择", flush=True)
                else:
                    print("\n▌ T 正在等待停稳/宿主确认（未确认前保留远距选择）；请稍候", flush=True)
                continue
            if live and moving and flight.window_mode and not flight.far_ready:
                print("\n▌ 窗户模式当前不在手动段/[仅联调]（stage=%s）—— 不发 T；"
                      "等回到 [窗户] 手动 后重试" % flight.stage, flush=True)
                continue
            if not (live and moving):
                # 离线演练 / 纯查看：不注入、没有宿主；只做本地模拟清空
                _clear_far_selection("已交接 T（离线/纯查看，不注入）")
                print("\n▌ T：离线/纯查看不注入（没有宿主确认）；本地演示候选已清空",
                      flush=True)
                continue
            soon = time.time()
            need_stop = bool(st.get("far_stop_needed"))
            confirmed = bool(float(st.get("far_space_t", 0)) > 0
                             and flight.far_stopped_t >= float(st.get("far_space_t", 0)) - 0.05)
            if need_stop and not confirmed:
                retry_space = bool(st.get("stop_retry_allowed"))
                st["handoff_pending"] = True
                st["t_phase"] = "stop_wait"
                st["t_stop_wait_deadline"] = soon + 1.5
                st["stop_retry_allowed"] = False
                if float(st.get("far_space_t", 0)) > 0 and not retry_space:
                    st["t_stop_wait_from"] = float(st["far_space_t"])
                    print("\n▌ T：此前已发过空格，正在等『远距已停发/stop』回显；"
                          "确认停稳后再单发 t（不重复发空格）", flush=True)
                else:
                    flight.send(" ")            # 单独一次空格；不带 t
                    st["far_space_t"] = time.time()
                    # 接受 T 按下之后到达的任何停发回显（含上一次空格的迟到回显），
                    # 避免“宿主其实已停、空格回执晚到”时反复等不到第二次回显。
                    st["t_stop_wait_from"] = min(float(st["far_space_t"]), soon)
                    if retry_space:
                        print("\n▌ T：上一次 1.5 s 内没看到停稳回显，已重新发一次空格；"
                              "等停稳回显后再单独发 t", flush=True)
                    else:
                        print("\n▌ T：先停发送线程、发一次空格；等停稳回显后再单独发 t",
                              flush=True)
                continue
            # 远距从未启动，或空格后的停稳已确认：允许直接单发 t（直接测近端也走这里）
            st.update({"handoff_pending": True, "t_phase": "handoff_wait",
                       "t_sent_t": soon, "stop_retry_allowed": False})
            flight.send("t")
            print("\n▌ T 已单独发 t；等待宿主进入窗户流程。确认前保留远距选择、"
                  "不再发方向；失败不会自动恢复前进", flush=True)
            continue
        # ---- G：窗户救援（转发后同样清空）----
        if kl == "g":
            _send_key(k)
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
        _send_key(k)
        if live and (not moving) and kl in ("l", "x", "m", "v"):
                _hint = {"l": "L 降落", "x": "X 停桨", "m": "M 暂停", "v": "V 重设巡逻 A"}
                print("▌ dry-run：%s 只是回显（没有飞机任务，不会真的生效）" % _hint[kl],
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
    ap.add_argument("--stop-m", type=float, default=8.5,
                    help="交接观察位(米，单窗宽估算)：默认 8.5（约 276 px @ 单窗 1.5 m）。"
                         "联排窗合框/实际垂距需现场核对；停靠前由机载双目复核")
    ap.add_argument("--blind-push", type=float, default=0.0,
                    help="已废弃：窗户新协议不再在判丢后盲走；保留参数仅为兼容旧命令")
    ap.add_argument("--auto-center", action="store_true",
                    help="已废弃：窗户新协议由机载按 , / . 保持高度/航向并平滑切向，"
                         "控制台不再补发 Q/E/R/F")
    ap.add_argument("--no-watchdog", dest="watchdog", action="store_false",
                    help="关掉「按实际经过时间+位移判断没在接近就停发」的看门狗（默认开）")
    ap.add_argument("--max-approach-s", type=float, default=300.0,
                    help="O 最长秒数：真机/纯查看固定 300（与机载共用时限一致）；仅离线回放可调小")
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
            kl = k.lower() if isinstance(k, str) else k
            # ── Esc：退出控制台（不用 Q，Q 在手动段是左转）──────────────
            if kl == "\x1b":
                print("\n▌ 退出控制台（飞机保持当前状态，不会降落）")
                break
            # ── I：问一次（任何阶段都安全；取图+推理都在后台线程，不卡键盘）──────
            if kl == "i":
                if adv.busy:
                    print("\n▌ 上一问还没回来，等它", flush=True)
                    continue
                adv.ask_async(lambda: grab_frame(live, offline, idx))
                continue
            # ── U：执行一步（只在手动段允许）────────────────────────────
            if kl == "u":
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
                    if isinstance(aborted, str) and aborted.lower() == "\x1b":
                        print("\n▌ 退出控制台（飞机保持当前状态，不会降落）")
                        break
                    adv.advice = None
                    if live and aborted and aborted != "?":
                        flight.send(_outgoing_char(aborted, flight.shortcut_mode))
                        print("▌    已转发 %r" % aborted, flush=True)
                continue
            # ── N：桌面演练换帧 ────────────────────────────────────────
            if kl == "n" and not live:
                idx = (idx + 1) % len(offline)
                print("▌ 换到 帧%d" % offline[idx][0], flush=True)
                continue
            # ── 其余键：**一律透传**（含 Y / Enter / C / Q / 数字）────────
            if live and k and k != "?":
                flight.send(_outgoing_char(k, flight.shortcut_mode))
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
