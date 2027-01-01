# -*- coding: utf-8 -*-
"""无硬件端到端模拟：I → 选号 → O(p+方向) → T 中断 → 停稳后 T → 宿主确认。"""
import contextlib
import io
import sys
import threading
import time
import types
import unittest
import unittest.mock
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import fly_console as fc  # noqa: E402


class TimedKeys(object):
    """主循环和 O KeyPump 共用的按键队列（按绝对单调时钟放行）。"""

    def __init__(self, events):
        self.q = deque((t0, ch) for t0, ch in events)
        self.lock = threading.Lock()
        self.start = time.monotonic()

    def get(self):
        with self.lock:
            if self.q and time.monotonic() >= self.start + self.q[0][0]:
                return self.q.popleft()[1]
        return None


class SimYolo(object):
    def detect(self, frame, conf=0.2, merge=True, merge_gap=0.15, topk=20,
               imgsz=None, timeout=None):
        if imgsz == 640:
            h, w = frame.shape[:2]
            boxes = [[w / 2 - 45, h / 2 - 45, w / 2 + 45, h / 2 + 45, 0.9]]
        else:
            boxes = [[430.0, 200.0, 530.0, 300.0, 0.9]]
        return {"boxes": boxes, "ms": 5.0}


class SimFlight(fc.Flight):
    def __init__(self):
        super().__init__(live=False)
        self.sent = []
        self.sent_t = []
        self.sent_mono = []
        self._plock = threading.Lock()

    def alive(self):
        return True

    def send(self, ch):
        now = time.time()
        with self._plock:
            self.sent.append(ch)
            self.sent_t.append((now, ch))
            self.sent_mono.append((time.monotonic(), ch))
            # 模拟机载回显：p 后启用；空格后停发确认；t 后进入窗户流程
            if ch.startswith("p"):
                self.far_enabled_t = now
            if ch == " ":
                self.far_stopped_t = now
            if ch == "t":
                # 真实 drive 的即时接受行；window_flow_t 应由 _scan 解析 it 得到
                self._scan("[gate] ★ T → 开始找窗，画面点选，SSH K 回车授权")

    def send_text(self, s):
        self.send(s)


class SimFlightCheck(SimFlight):
    """check（bench）模式：T 静默接受，不产生 [gate] ★ T → 或 [窗户] 阶段。"""

    def send(self, ch):
        if ch == "t":
            now = time.time()
            with self._plock:
                self.sent.append(ch)
                self.sent_t.append((now, ch))
                self.sent_mono.append((time.monotonic(), ch))
            return
        super().send(ch)


class SimFlightLateAck(SimFlight):
    """T 已被宿主接受，但接受回显在 4 s 后才到（验证迟到接受不清错状态）。"""

    def send(self, ch):
        if ch == "t":
            now = time.time()
            with self._plock:
                self.sent.append(ch)
                self.sent_t.append((now, ch))
                self.sent_mono.append((time.monotonic(), ch))
            threading.Timer(
                4.6, lambda: self._scan("[gate] ★ T → 开始找窗，画面点选，SSH K 回车授权")
            ).start()
            return
        super().send(ch)


class SimFlightNoEnableEcho(SimFlight):
    """机载静默忽略 p（例如新鲜度不满足）：不发远距启用回显。"""

    def send(self, ch):
        if ch.startswith("p"):
            with self._plock:
                self.sent.append(ch)
                self.sent_t.append((time.time(), ch))
                self.sent_mono.append((time.monotonic(), ch))
            return
        super().send(ch)


class SimFlightManualExit(SimFlight):
    """发 p 后 0.3 s 模拟宿主左侧放弃并离开手动段（手动段闲置/放弃）。"""

    def send(self, ch):
        super().send(ch)
        if ch.startswith("p"):
            threading.Timer(
                0.3,
                lambda: self._scan(
                    "[gate] 放弃: 手动段 120s 没有按键 —— 请求就地降落")
            ).start()


class SimFlightHostStop(SimFlight):
    """发 p 后 0.3 s 模拟机载回执失效/断流而主动停发远距。"""

    def send(self, ch):
        super().send(ch)
        if ch.startswith("p"):
            threading.Timer(
                0.3,
                lambda: self._scan(
                    "[窗户] 远距已停发，停稳后单按 T 交接，继续远距须重新 P")
            ).start()


class LoopSimTest(unittest.TestCase):
    def test_i_select_o_p_directions_t_interrupt_then_t_after_stop(self):
        flight = SimFlight()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        self.assertTrue(flight.far_ready)

        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"),
                          (2.0, "t"), (2.7, "t"), (3.6, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:          # 线程内异常带回主线程
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=12.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()

        joined = "".join(flight.sent)
        self.assertEqual(joined.count("p"), 1, joined)
        self.assertNotIn("w", joined)
        for bad in "wqerfWQERF":
            self.assertNotIn(bad, joined)
        # 自动方向只允许 , / .；p 只出现一次；t 只在停稳之后单发一次
        auto = "".join(c for c in flight.sent if c in ",/.")
        self.assertTrue(auto)
        self.assertEqual(joined.count("t"), 1, flight.sent)
        self.assertEqual(joined.count(" "), 1, flight.sent)
        space_t = next(t for t, c in flight.sent_t if c == " ")
        t_t = next(t for t, c in flight.sent_t if c == "t")
        self.assertGreater(t_t, space_t)
        last_dir_t = max(t for t, c in flight.sent_t if c in ",/.")
        self.assertLess(last_dir_t, t_t)
        self.assertIn("T 中断远距", out)
        self.assertIn("宿主已进入窗户流程", out)

    def test_l_is_forwarded_during_blocked_grab_and_no_old_direction_resumes(self):
        flight = SimFlight()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"),
                          (1.5, "L"), (2.9, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()
        slow = {"used": False, "done": 0.0}

        def fake_grab(live, offline_frames, idx):
            within = False
            with lock:
                counter["n"] += 1
                seq = counter["n"]
                if any(c.startswith("p") for c in flight.sent) and not slow["used"]:
                    slow["used"] = True
                    within = True
            if within:
                time.sleep(0.8)             # 模拟取图卡 0.8 s
                slow["done"] = time.monotonic()
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=12.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        self.assertTrue(slow["used"])
        l_time = next(t for t, c in flight.sent_mono if c == "l")
        event_time = keys.start + 1.5
        self.assertLess(l_time - event_time, 0.25,
                        "L 在取图阻塞期间没有立即转发")
        self.assertLess(l_time, slow["done"])
        dir_after = [t for t, c in flight.sent_mono if c in ",/." and t > l_time]
        self.assertEqual(dir_after, [], "接管后仍补发了旧方向")

    def test_check_mode_t_is_sent_but_does_not_claim_drive_handoff(self):
        flight = SimFlightCheck()
        flight._scan("[仅联调] 不解锁，不发设定点。P 预览远距，T 找窗，M 取消，J 退出联调")
        self.assertTrue(flight.far_ready)
        self.assertTrue(flight.window_check_ok)
        self.assertFalse(flight.manual_ok)
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"),
                          (2.0, "t"), (2.7, "t"), (3.5, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "CHECK", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=12.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        joined = "".join(flight.sent)
        self.assertEqual(joined.count("p"), 1, flight.sent)
        self.assertEqual(joined.count("t"), 1, flight.sent)
        self.assertEqual(joined.count(" "), 1, flight.sent)
        self.assertIn("check 模式：T 已发出", out)
        self.assertIn("保留远距选择", out)
        self.assertNotIn("宿主已进入窗户流程", out)
        self.assertNotIn("w", joined)

    def test_late_t_ack_still_clears_selection_after_4s_wait(self):
        flight = SimFlightLateAck()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"),
                          (2.0, "t"), (2.7, "t"), (9.0, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=16.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        joined = "".join(flight.sent)
        self.assertEqual(joined.count("t"), 1, flight.sent)
        self.assertIn("4 s 内没看到宿主接受回显", out)
        self.assertIn("宿主迟到接受 T", out)
        self.assertIn("现在才清空远距选择", out)

    def test_direct_t_without_o_sends_single_t_and_waits_for_accept(self):
        flight = SimFlight()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.2, "t"), (2.4, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=10.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        self.assertEqual(flight.sent, ["t"])
        self.assertIn("T 已单独发 t", out)
        self.assertIn("宿主已进入窗户流程", out)

    def test_missing_enable_echo_stops_without_repeating_p(self):
        flight = SimFlightNoEnableEcho()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"), (3.0, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=10.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        joined = "".join(flight.sent)
        self.assertEqual(joined.count("p"), 1, flight.sent)
        self.assertIn("p 后未看到", out)
        self.assertIn("不重发 p", out)

    def test_m_key_takeover_stops_far_without_extra_space(self):
        flight = SimFlight()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"),
                          (1.7, "m"), (2.6, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=10.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        self.assertEqual(flight.sent[-1], "m", flight.sent)
        self.assertEqual(flight.sent.count("m"), 1)
        self.assertNotIn(" ", flight.sent)
        self.assertNotIn("w", "".join(flight.sent))

    def test_manual_exit_stops_far_and_does_not_send_space(self):
        flight = SimFlightManualExit()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"), (2.6, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=10.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        self.assertNotIn(" ", flight.sent)
        self.assertIn("已退出手动段", out)

    def test_o_aborts_after_3s_if_no_new_frame_ever_confirms_target(self):
        flight = SimFlight()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"), (4.8, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            # 始终返回同一帧号：min_seq 会拒绝它；O 应在 3 s 后放弃而不是空等
            with lock:
                seq = 1
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=10.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        self.assertEqual(flight.sent, [])
        self.assertIn("3 s 内没有新帧确认目标", out)

    def test_host_initiated_far_stop_also_stops_console(self):
        flight = SimFlightHostStop()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"), (2.4, "\x1b")])
        frame = np.zeros((540, 960, 3), np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": 1.0, "age": 0.0,
                     "stage": "MANUAL", "recv": time.monotonic()})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=10.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        self.assertNotIn(" ", flight.sent)
        self.assertIn("机载远距已停发", out)
        self.assertEqual("".join(flight.sent).count("p"), 1)

    def test_low_fps_switch_and_reanchor_appearance_gate_are_wired(self):
        """5 fps 源帧 -> 切换 log-KF；后续全图重锚调用外观核验（不改变协议）。"""
        flight = SimFlight()
        flight._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        keys = TimedKeys([(0.0, "i"), (0.8, "1"), (1.1, "o"), (3.2, "\x1b")])
        rng = np.random.RandomState(11)
        frame = rng.randint(0, 255, (540, 960, 3), dtype=np.uint8)
        counter = {"n": 0}
        lock = threading.Lock()

        def fake_grab(live, offline_frames, idx):
            with lock:
                counter["n"] += 1
                seq = counter["n"]
                recv = 1000.0 + 0.2 * seq          # 等价 5 fps 源帧
            return (frame.copy(), "sim seq=%d" % seq,
                    {"seq": seq, "capture": recv, "age": 0.0,
                     "stage": "MANUAL", "recv": recv})

        args = types.SimpleNamespace(
            yolo_conf=0.20, merge_gap=0.15, stop_m=8.5, blind_push=0.0,
            watchdog=True, auto_center=False, max_approach_s=300.0,
            no_merge=False)
        buf = io.StringIO()
        err = []
        calls = {"log": 0, "app": 0}
        orig_log = fc.enable_log_kf
        orig_app = fc.filter_by_appearance

        def log_wrap(tr, *a, **k):
            calls["log"] += 1
            return orig_log(tr, *a, **k)

        def app_wrap(*a, **k):
            calls["app"] += 1
            return orig_app(*a, **k)

        def runner():
            try:
                fc.run_yolo_loop(args, True, True, flight, keys, SimYolo())
            except Exception as exc:
                err.append(exc)

        with unittest.mock.patch.object(fc, "grab_frame_meta", side_effect=fake_grab), \
                unittest.mock.patch.object(fc, "enable_log_kf", side_effect=log_wrap), \
                unittest.mock.patch.object(fc, "filter_by_appearance", side_effect=app_wrap), \
                contextlib.redirect_stdout(buf):
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            th.join(timeout=10.0)
            if th.is_alive():
                with keys.lock:
                    keys.q.appendleft((0.0, "\x1b"))
                th.join(timeout=3.0)
        self.assertFalse(err, err)
        self.assertFalse(th.is_alive(), "simulation did not exit")
        out = buf.getvalue()
        self.assertIn("低帧率", out)
        self.assertGreaterEqual(calls["log"], 1)
        self.assertGreaterEqual(calls["app"], 1)
        self.assertEqual("".join(flight.sent).count("p"), 1)


if __name__ == "__main__":
    unittest.main()
