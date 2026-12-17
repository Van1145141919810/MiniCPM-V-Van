# -*- coding: utf-8 -*-
"""yolo_finder.py —— 控制台侧的 YOLO 客户端 + 候选编号 + 目标跟踪。

设计要点
  · YOLO 跑在 `venv_yolo` 的常驻进程里（`scripts/yolo_worker.py`，端口 8098），
    主控制台（mcpv 环境）通过一行一个 JSON 跟它说话 → 不用在主环境装 torch。
  · `CandidateList` 把"按 I 那一刻的框"**冻结成编号**（#1..#N，按分数排序），
    这样操作员按数字选的时候，编号不会因为下一帧刷新而漂移。
  · `Track` 只跟"被选中的那一个框"：IoU ≥0.3 或（中心距≤0.6×尺寸 且 尺度比≤2.0）。
"""
from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]           # …/MiniCPM-V
WORKER = ROOT / "scripts" / "yolo_worker.py"
VENV_PY = ROOT / "venv_yolo" / "Scripts" / "python.exe"
DEFAULT_WEIGHTS = ROOT / "eval" / "wlab" / "weights" / "yolo26_dsE1280.pt"
PORT = 8098

# ── 视觉参数（2026-12-06 核对）──────────────────────────────────────
#   控制台取的是 8091 的 `src=raw` 左目 → 用**原始左目 K1 的 fx**（1566.1488），
#   不是校正后的 P1（1626.6183）。两者差 3.9%，之前用错导致距离高估。
F_PX = 1566.1488          # px，原始左目 fx（1920 宽）
WIN_M = 1.5               # m，窗宽标称值（交接只用于显示，判据用像素）
DOT_D_M = 0.20            # m，我们自己打印的红点直径（20 cm，尺子量过）
#   注意：红点不是我们检测的（文豪负责），这里只用于"HUD 提示红点多大"的换算。


def _jpeg_b64(bgr, q=90):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("jpeg 编码失败")
    return base64.b64encode(buf.tobytes()).decode()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class YoloFinder(object):
    def __init__(self, weights=None, port=PORT, timeout=120.0, autostart=True):
        self.weights = str(weights or DEFAULT_WEIGHTS)
        self.port = port
        self.timeout = timeout
        self.sock = None
        self.f = None
        self._buf = b""
        self.n = 0
        self.proc = None
        if autostart:
            self.ensure_server()

    # ---------- 连接/拉起服务 ----------
    def _try_connect(self, t=0.5):
        try:
            s = socket.create_connection(("127.0.0.1", self.port), timeout=t)
            try:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # 去 Nagle
            except Exception:
                pass
            s.settimeout(self.timeout)
            self.sock, self.f, self._buf = s, None, b""
            return True
        except Exception:
            self.sock = self.f = None
            return False

    def ensure_server(self, wait_s=90.0):
        if self._try_connect():
            return True
        if not VENV_PY.exists():
            raise RuntimeError("找不到 venv_yolo: %s" % VENV_PY)
        env = dict(os.environ)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        log = open(str(Path(os.environ.get("TEMP", ".")) / "yolo_worker.log"), "w",
                   encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [str(VENV_PY), str(WORKER), "--listen", str(self.port), "--weights", self.weights],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env, cwd=str(ROOT))
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if self._try_connect():
                try:
                    self.call({"cmd": "ping"}, timeout=5)
                except Exception:
                    pass
                return True
            time.sleep(0.4)
        return False

    def call(self, obj, timeout=None):
        if self.sock is None and not self._try_connect():
            raise RuntimeError("YOLO 服务未连接（8098）")
        self.n += 1
        obj = dict(obj)
        obj.setdefault("id", self.n)
        if timeout:
            self.sock.settimeout(timeout)
        self.sock.sendall((json.dumps(obj, ensure_ascii=True) + "\n").encode("utf-8"))
        # 自己维护读缓冲（socket.recv 批量读，避免逐字节 readline）
        while b"\n" not in self._buf:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise RuntimeError("YOLO 服务断开")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8", "replace"))

    def close(self):
        try:
            if self.f:
                self.f.close()
        except Exception:
            pass
        try:
            if self.sock:
                self.sock.close()
        except Exception:
            pass

    # ---------- 检测 ----------
    def _detect_once(self, bgr, conf, imgsz, merge, merge_gap, topk, timeout):
        r = self.call({"cmd": "detect", "img": _jpeg_b64(bgr),
                       "conf": float(conf), "imgsz": int(imgsz),
                       "merge": bool(merge), "merge_gap": float(merge_gap),
                       "weights": self.weights, "topk": int(topk)}, timeout=timeout)
        if not r.get("ok"):
            raise RuntimeError("检测失败: %s" % r.get("err"))
        return r

    def _kill_port_owner(self):
        """worker 不是本进程拉起的（start_yolo.bat 独立启动）时 self.proc 为 None → 按端口找 PID 杀掉。"""
        try:
            out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=8).stdout
        except Exception:
            return False
        killed = False
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[1].endswith(":%d" % self.port) and parts[3].upper() == "LISTENING":
                try:
                    pid = int(parts[4])
                except Exception:
                    continue
                if pid == os.getpid():
                    continue
                try:
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=8)
                    killed = True
                except Exception:
                    pass
        return killed

    def restart(self, wait_s=60.0):
        """服务卡死（常见：闲置很久后 CUDA 上下文失效）→ 杀掉重拉一次。"""
        self.close()
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.kill()
        except Exception:
            pass
        if self.proc is None:
            # 2026-12-17: worker 可能是 start_yolo.bat 起的（self.proc 是 None）→ 以前根本杀不掉，
            # 重试还会打到同一个卡死的服务 → 再次超时 → 控制台崩（flight_0046 实测）。现在按端口杀。
            self._kill_port_owner()
            time.sleep(0.5)
        self.proc = None
        self.sock = None
        self._buf = b""
        if not self._try_connect():
            return self.ensure_server(wait_s)
        return True

    def detect(self, bgr, conf=0.20, imgsz=1280, merge=True,
               merge_gap=0.15, topk=9, timeout=30.0):
        try:
            return self._detect_once(bgr, conf, imgsz, merge, merge_gap, topk, timeout)
        except (TimeoutError, OSError, RuntimeError) as e:
            print("[yolo] 检测异常(%s: %s) → 重启服务并重试一次" % (type(e).__name__, e),
                  flush=True)
            if not self.restart():
                raise
            return self._detect_once(bgr, conf, imgsz, merge, merge_gap, topk, timeout)


class Candidate(object):
    __slots__ = ("no", "box", "score", "members", "member_widths")

    def __init__(self, no, box, score, members=None, member_widths=None):
        self.no = no
        self.box = box
        self.score = score
        self.members = members or []
        self.member_widths = member_widths or []

    def window_width_px(self):
        """这一"樘"里单扇窗的典型宽度（合并组才有意义）。"""
        if self.member_widths:
            ws = sorted(self.member_widths)
            return ws[len(ws) // 2]
        return self.box[2] - self.box[0]


class CandidateList(object):
    """按 I 那一刻冻结的候选清单（编号固定，10 s 过期）。"""
    TTL = 10.0

    def __init__(self, resp, merge=True, topk=9):
        self.t = time.time()
        self.merge = merge
        self.cands = []
        if merge and resp.get("groups"):
            items = resp["groups"]
            items = sorted(items, key=lambda g: -g[5])[:topk]
            allboxes = resp.get("boxes") or []
            for i, g in enumerate(items, 1):
                mw = [(allboxes[k][2] - allboxes[k][0]) for k in g[4] if k < len(allboxes)]
                self.cands.append(Candidate(i, g[:4], g[5], g[4], mw))
        else:
            for i, b in enumerate(resp.get("boxes", [])[:topk], 1):
                self.cands.append(Candidate(i, b[:4], b[4], []))
        self.ms = resp.get("ms")

    def valid(self):
        return (time.time() - self.t) < self.TTL and bool(self.cands)

    def get(self, no):
        for c in self.cands:
            if c.no == no:
                return c
        return None

    def left(self):
        return max(0, self.TTL - (time.time() - self.t))


class TargetTracker(object):
    """只跟被选中的那一个框，掉帧保持（max_lost），返回最新框。

    ★三个防漂移约束（2026-12-06 实测教训：v1 摇镜头时会一步步"漂"到小目标上）
      1) 单帧尺度变化 > max_scale_step 的候选**不认**（防止一步跳到 1/2 大小）
      2) 连续靠"中心距兜底"匹配超过 max_fallback_run 帧 → 判定跟丢
      3) 框宽缩到历史最大值的 max_shrink 以下、且持续 3 帧 → 判定跟错
    ★合并组注意：组宽 ≠ 单窗宽，距离用 win_ratio 折算。
    """

    def __init__(self, box, member_widths=None, max_lost=15, alpha=0.55,
                 max_scale_step=1.35, max_fallback_run=3, max_shrink=0.85):
        self.box = np.array(box[:4], dtype=np.float64)
        self.missed = 0
        self.hits = 1
        self.max_lost = max_lost
        self.alpha = alpha
        self.max_scale_step = max_scale_step
        self.max_fallback_run = max_fallback_run
        self.max_shrink = max_shrink
        self.bad = False
        self.reason = ""
        self.fallback_run = 0
        self.shrink_run = 0
        gw = max(1.0, self.box[2] - self.box[0])
        self.max_w = gw
        if member_widths:
            ws = sorted(member_widths)
            self.win_ratio = float(ws[len(ws) // 2]) / gw
        else:
            self.win_ratio = 1.0

    def update(self, boxes):
        best, bj, best_fb = 0.0, -1, False
        tw = max(1.0, self.box[2] - self.box[0]); th = max(1.0, self.box[3] - self.box[1])
        tcx, tcy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        for j, b in enumerate(boxes):
            bw = max(1.0, b[2] - b[0]); bh = max(1.0, b[3] - b[1])
            ratio = max(bw / tw, tw / bw)
            if ratio > self.max_scale_step:      # 尺度突变 → 不认
                continue
            v = iou(self.box, b)
            d = float(np.hypot((b[0] + b[2]) / 2 - tcx, (b[1] + b[3]) / 2 - tcy))
            if v >= 0.3:
                s, fb = 1.0 + v, False
            elif d <= 0.6 * min(tw, th) and ratio <= 1.5:
                s, fb = 0.9, True
            else:
                continue
            if s > best:
                best, bj, best_fb = s, j, fb
        if bj >= 0:
            b = np.array(boxes[bj][:4], dtype=np.float64)
            self.box = self.alpha * b + (1 - self.alpha) * self.box
            self.missed = 0
            self.hits += 1
            self.fallback_run = self.fallback_run + 1 if best_fb else 0
            w = self.width_px()
            if w > self.max_w:
                self.max_w = w
                self.shrink_run = 0
            elif w < self.max_shrink * self.max_w:
                self.shrink_run += 1
            else:
                self.shrink_run = 0
            if self.fallback_run >= self.max_fallback_run:
                self.bad, self.reason = True, "连续 %d 帧只靠中心距勉强匹配（可能跟错）" % self.fallback_run
            elif self.shrink_run >= 3:
                self.bad, self.reason = True, ("框宽从 max %.0f px 缩到 %.0f px → 目标变小/跟错"
                                               % (self.max_w, w))
            return True
        self.missed += 1
        return False

    @property
    def lost(self):
        return self.missed > self.max_lost or self.bad

    def width_px(self):
        return float(self.box[2] - self.box[0])

    def window_width_px(self):
        """单扇窗的估计像素宽（合并组按 win_ratio 折算）。"""
        return max(1.0, self.width_px() * self.win_ratio)

    def dist_m(self, f_px=F_PX, win_m=WIN_M):
        return f_px * win_m / self.window_width_px()
