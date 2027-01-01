# -*- coding: utf-8 -*-
"""far_protocol.py —— 文豪 PR #47 6732663a 的远距 SSH 键盘协议（地面端）。

协议要点（见 docs/validation/2026-12-30-window-live.md「远距键盘接口」）：
  · 新开一轮 O：先用**新帧**确认目标，向 SSH 发一次小写 p，紧接着首个方向；
  · 之后约 20 Hz，每拍只发一个字符：`,` 左前、`/` 正前、`.` 右前；
  · 只发半角 ASCII，不带回车；不再发 W / Q E / R F；
  · 机载 0.3 s 收不到方向、回执失效、人工接管后都会停止；迟到方向键不能恢复；
  · 机载从首次接受 p 起共 300 s；停发、重发 p、T 交接都不续期。

本模块只负责「发送端门控」：它不知道 UI，也不会自己重新开始一轮。取图/跟踪/按键
线程把观测和接管告诉它，它保证：
  · p 每轮只发一次，未收到启用回显不重发；
  · 旧帧 / 重复帧号 / 失锁 / 读框异常 / 地面离开手动段，立即停发且不再自行恢复；
  · 接管键（L/X/空格/M/手动键/T）与发送线程互斥：撤销后立即转发，不会补发旧方向。
"""
from __future__ import annotations

import math
import threading
import time

FAR_DIRECTIONS = (",", "/", ".")
DEFAULT_HZ = 20.0
DEFAULT_DEADZONE = 0.06
DEFAULT_MAX_OBS_AGE = 0.45
DEFAULT_ECHO_GRACE = 1.2


def valid_box(box, frame_w):
    """有限、正面积、中心在画面内的框才可用于方向决策。"""
    if box is None:
        return False
    try:
        x1, y1, x2, y2 = (float(box[i]) for i in range(4))
        w = float(frame_w)
    except (TypeError, ValueError, IndexError):
        return False
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, w)):
        return False
    if w <= 0 or x2 <= x1 or y2 <= y1:
        return False
    cx = (x1 + x2) / 2.0
    return 0.0 <= cx <= w


def decide_side(box, frame_w, deadzone=DEFAULT_DEADZONE):
    """目标中心相对画面中心：左 -> ','，中 -> '/'，右 -> '.'。"""
    if not valid_box(box, frame_w):
        raise ValueError("invalid target box")
    x1, _, x2, _ = (float(box[i]) for i in range(4))
    cx = (x1 + x2) / 2.0
    ex = (cx - float(frame_w) / 2.0) / max(1.0, float(frame_w))
    dz = max(0.0, float(deadzone))
    if ex < -dz - 1e-9:
        return ","
    if ex > dz + 1e-9:
        return "."
    return "/"


class FarSender(object):
    """远距方向发送器：一轮 O 一个实例；线程可由 `begin_round(threaded=True)` 启动。

    `gate_fn()` 应返回 `(far_ready, enabled_echo, alive)`：
      far_ready    : 机载当前仍在允许远距的窗户手动段，或 check 的 [仅联调] 分支；
      enabled_echo : 本轮 p 之后已看到「远距已启用 / 远距 start」回显；
      alive        : SSH 子进程仍存活。

    `echo_grace` 秒内没看到启用回显就撤销，且**不会自动重发 p**。发送线程每拍
    只发 `,` `/` `.` 中一个；p + 首个方向一次性发出；不会发 W/QE/RF。
    """

    def __init__(self, send_fn, gate_fn=None, clock=time.monotonic,
                 hz=DEFAULT_HZ, deadzone=DEFAULT_DEADZONE,
                 exit_deadzone=None,
                 max_obs_age=DEFAULT_MAX_OBS_AGE, echo_grace=DEFAULT_ECHO_GRACE,
                 on_revoke=None):
        self._send = send_fn
        self._gate_fn = gate_fn
        self._clock = clock
        self.hz = float(hz)
        self.deadzone = float(deadzone)
        # 2027-01-01 闭环简化仿真（5 fps、200 ms 延迟、WindowJog 0.4 m/s/0.25 s）：
        # 方向决策加 3% 回滞（进入偏左/右仍 6%，回到 "/" 需进入 ±3%）后，平均居中
        # 偏差 6.9%->5.2%、停止时 5.4%->2.9%，方向切换 0.59->0.06 次/s；故默认回滞
        # 为 deadzone 的一半（0.06->0.03），可用 exit_deadzone 覆盖。
        self.exit_deadzone = min(self.deadzone,
                                 float(exit_deadzone) if exit_deadzone is not None
                                 else 0.5 * self.deadzone)
        self.max_obs_age = float(max_obs_age)
        self.echo_grace = float(echo_grace)
        self._on_revoke = on_revoke
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread = None
        self.round_id = 0
        self._active = False
        self._started = False
        self._revoked = False
        self._revoked_reason = ""
        self._echo_seen = False
        self._p_time = None
        self._seq = None
        self._min_seq = None
        self._obs_t = None
        self._source_age = 0.0
        self._box = None
        self._side = None
        self._frame_w = 0.0
        self._valid = False
        self._last_send_t = None
        self.send_count = 0
        self._space_sent = False
        self._takeover_sent = False

    # ── 只读状态（打印/验收用）──────────────────────────────────────
    @property
    def p_sent(self):
        with self._lock:
            return bool(self._started)

    @property
    def echo_seen(self):
        with self._lock:
            return bool(self._echo_seen)

    @property
    def revoked_reason(self):
        with self._lock:
            return self._revoked_reason

    @property
    def active(self):
        with self._lock:
            return self._active

    @property
    def side(self):
        with self._lock:
            return self._side

    def state(self):
        with self._lock:
            return {
                "round_id": self.round_id, "active": self._active,
                "p_sent": self._started, "echo_seen": self._echo_seen,
                "revoked": self._revoked_reason, "seq": self._seq,
                "side": self._side, "valid": self._valid,
                "send_count": self.send_count,
                "last_send_t": self._last_send_t,
                "p_time": self._p_time,
            }

    # ── 生命周期 ────────────────────────────────────────────────────
    def begin_round(self, threaded=True, min_seq=None):
        """开始一轮 O。开始时不发送，等 observe() 收到**新帧**的有效目标再说。

        min_seq 是操作员按 O 前已经看过的最后一帧 seq；<= min_seq 的旧帧
        不能用来发 p（要求 O 后先用新帧确认目标）。
        """
        # 先停止上一轮线程（不能持锁 join：旧线程的 tick 也要拿这把锁）。
        with self._lock:
            old = self._thread
        if old is not None and old.is_alive() and old is not threading.current_thread():
            self._stop_evt.set()
            old.join(timeout=0.5)
            if old.is_alive():
                raise RuntimeError("上一轮远距发送线程未退出")
        with self._lock:
            self.round_id += 1
            self._active = True
            self._started = False
            self._revoked = False
            self._revoked_reason = ""
            self._echo_seen = False
            self._p_time = None
            self._seq = None
            self._min_seq = None if min_seq is None else int(min_seq)
            self._obs_t = None
            self._source_age = 0.0
            self._box = None
            self._side = None
            self._frame_w = 0.0
            self._valid = False
            self._last_send_t = None
            self.send_count = 0
            self._space_sent = False
            self._takeover_sent = False
            self._stop_evt.clear()
            self._thread = None
            if threaded:
                self._thread = threading.Thread(
                    target=self._loop, name="far-send-%d" % self.round_id, daemon=True)
                self._thread.start()
            return self.round_id

    def observe(self, seq, ok, box, frame_w, source_age=0.0, now=None, lost=False):
        """喂入一个新帧的跟踪结果。重复/回退帧号不续期，也不改变方向。

        返回 True 表示这是一帧新的观测（无论有效与否）。
        已开始发送后，失锁/坏框会立即撤销并停发；开始发送前允许继续等待新帧确认。
        """
        if seq is None:
            return False
        try:
            seq_i = int(seq)
        except (TypeError, ValueError):
            return False
        now = self._clock() if now is None else float(now)
        with self._lock:
            if not self._active:
                return False
            if self._min_seq is not None and seq_i <= self._min_seq:
                return False
            if self._seq is not None and seq_i <= self._seq:
                return False
            self._seq = seq_i
            if not bool(ok):
                # 失锁（tr.lost）立即停；单纯 KF coast 不刷新观测时间，
                # 保留上一有效方向，最多发到 max_obs_age（默认 0.45 s）就停。
                if lost:
                    self._valid = False
                    self._box = None
                    self._side = None
                    self._revoke_locked("tracking_lost")
                elif not self._started:
                    self._valid = False
                    self._box = None
                    self._side = None
                return True
            if not valid_box(box, frame_w):
                self._valid = False
                self._box = None
                self._side = None
                if self._started:
                    self._revoke_locked("tracking_invalid")
                return True
            self._frame_w = float(frame_w)
            self._box = tuple(float(v) for v in box[:4])
            raw = decide_side(self._box, self._frame_w, self.deadzone)
            prev = self._side
            if prev in (",", ".") and raw != prev and raw == "/":
                inner = decide_side(self._box, self._frame_w, self.exit_deadzone)
                self._side = prev if inner == prev else raw
            else:
                self._side = raw
            self._obs_t = now
            self._source_age = max(0.0, float(source_age or 0.0))
            self._valid = True
            return True

    def tick(self, now=None):
        """一次门控/发送检查；线程内每 5 ms 调一次，测试可直接调用。"""
        now = self._clock() if now is None else float(now)
        with self._lock:
            if self._stop_evt.is_set() or not self._active or self._revoked:
                return None
            far_ready, echo, alive = self._gate(now)
            if not alive:
                self._revoke_locked("remote_exit")
                return None
            if not far_ready:
                self._revoke_locked("left_manual_or_check")
                return None
            if self._started:
                if echo:
                    self._echo_seen = True
                if not self._valid or self._obs_t is None:
                    self._revoke_locked("tracking_invalid")
                    return None
                age = self._source_age + max(0.0, now - self._obs_t)
                if age > self.max_obs_age:
                    self._revoke_locked("stale_observation")
                    return None
                # 机载 0.3 s 收不到方向就会停止远距；若地面发送线程自身卡了
                # >=0.3 s，恢复后不能继续发方向假装没断（主机已经停了）。
                if self._last_send_t is not None and now - self._last_send_t >= 0.3:
                    self._revoke_locked("send_gap")
                    return None
                if not self._echo_seen and self._p_time is not None \
                        and now - self._p_time > self.echo_grace:
                    self._revoke_locked("no_enable_echo")
                    return None
                step = 1.0 / max(1.0, self.hz)
                if self._last_send_t is None or now - self._last_send_t >= step - 1e-9:
                    self._send_dir_locked(self._side)
                    self._last_send_t = now
                return self._side
            # 还没发 p：等第一次新帧的有效目标。无效观测在发 p 前不撤销。
            if echo and self._p_time is None:
                # 极少数情况下回显先到（例如手动残留的 start）；不据此提前发 p。
                pass
            if not self._valid or self._obs_t is None:
                return None
            age = self._source_age + max(0.0, now - self._obs_t)
            if age > self.max_obs_age:
                return None
            if not self._valid or self._side not in FAR_DIRECTIONS:
                return None
            # p 与首个方向一次性发出（同一笔写入，无回车）。此后 p 不再发。
            self._send("p" + self._side)
            self._started = True
            self._p_time = now
            self._last_send_t = now
            self._echo_seen = bool(echo)
            self.send_count += 1
            return self._side

    def _gate(self, now):
        if self._gate_fn is None:
            return True, True, True
        try:
            g = self._gate_fn()
            if isinstance(g, dict):
                return bool(g.get("far_ready")), bool(g.get("enabled_echo")), bool(g.get("alive", True))
            far_ready, echo, alive = g
            return bool(far_ready), bool(echo), bool(alive)
        except Exception:
            return False, False, False

    def _send_dir_locked(self, side):
        if side not in FAR_DIRECTIONS:
            self._revoke_locked("bad_direction")
            return
        self._send(side)
        self.send_count += 1

    def _revoke_locked(self, reason):
        if self._revoked:
            return
        self._revoked = True
        self._revoked_reason = reason
        self._active = False
        self._valid = False
        self._stop_evt.set()
        cb = self._on_revoke
        if cb is not None:
            try:
                cb(reason)
            except Exception:
                pass

    def revoke(self, reason="stopped"):
        with self._lock:
            self._revoke_locked(reason)

    def request_stop(self, send_space=True, reason="stop"):
        """停发送线程并可选发一次空格（到观察位/中断时用）。返回空格发出时刻。"""
        with self._lock:
            self._revoke_locked(reason)
            if send_space and self._started and not self._space_sent and not self._takeover_sent:
                self._space_sent = True
                self._send(" ")
                return self._clock()
        return None

    def takeover_send(self, ch):
        """接管键：先撤销自动输出，再立即转发该键；之后不可能补发旧方向。"""
        with self._lock:
            self._revoke_locked("takeover")
            self._takeover_sent = True
            if ch == " ":
                self._space_sent = True
            self._send(ch)

    def stop(self):
        with self._lock:
            self._revoke_locked("stopped")
            th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=0.5)

    def _loop(self):
        while not self._stop_evt.is_set():
            try:
                self.tick()
            except Exception:
                with self._lock:
                    self._revoke_locked("sender_error")
                break
            self._stop_evt.wait(0.005)
