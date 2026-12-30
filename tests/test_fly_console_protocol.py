# -*- coding: utf-8 -*-
"""fly_console 的键盘大小写、远距回显判定、原始帧元数据与数字选窗绑定测试。"""
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from collections import deque
from email.message import Message
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import fly_console as fc  # noqa: E402
from far_protocol import FarSender  # noqa: E402


class FakeMsvcrt(object):
    def __init__(self, chars):
        self.chars = deque(chars)

    def kbhit(self):
        return bool(self.chars)

    def getch(self):
        return self.chars.popleft()


class FakeKeys(object):
    def __init__(self, items):
        self.q = deque(items)
        self.lock = threading.Lock()
        self.now = time.monotonic()

    def get(self):
        with self.lock:
            if self.q and time.monotonic() >= self.now:
                return self.q.popleft()
        return None


class _Resp(object):
    def __init__(self, data, headers):
        self._data = data
        self.headers = headers

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def jpeg_bytes():
    img = np.zeros((540, 960, 3), np.uint8)
    img[:, :] = (10, 20, 30)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return buf.tobytes()


class KeysCaseTest(unittest.TestCase):
    def test_keys_preserve_case_and_symbols(self):
        k = fc.Keys()
        k.m = FakeMsvcrt([b"F", b"L", b"Y", b"!", b")", b"\r"])
        self.assertEqual([k.get() for _ in range(6)], ["F", "L", "Y", "!", ")", "\r"])

    def test_outgoing_only_lowercases_in_shortcut_mode(self):
        self.assertEqual(fc._outgoing_char("F", False), "F")
        self.assertEqual(fc._outgoing_char("!", False), "!")
        self.assertEqual(fc._outgoing_char("F", True), "f")
        self.assertEqual(fc._outgoing_char("!", True), "!")


class FlightEchoTest(unittest.TestCase):
    def test_preflight_text_keeps_case(self):
        f = fc.Flight(live=False)
        self.assertFalse(f.shortcut_mode)
        self.assertFalse(f.far_ready)

    def test_old_gate_manual_does_not_enable_far(self):
        f = fc.Flight(live=False)
        f._scan("[gate] ★ 手动段: W前 S后 A左 D右 | R升 F降 | 空格悬停 | T = 开始")
        self.assertTrue(f.manual_ok)
        self.assertTrue(f.shortcut_mode)
        self.assertFalse(f.window_manual_ok)
        self.assertFalse(f.far_ready)

    def test_window_manual_enables_far_then_select_stops_it(self):
        f = fc.Flight(live=False)
        f._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | J=正常降落")
        self.assertTrue(f.window_manual_ok)
        self.assertTrue(f.far_ready)
        self.assertEqual(f.window_stage, "MANUAL")
        self.assertTrue(f.shortcut_mode)
        f._scan("[窗户] SELECT unknown 垂距 None 确认目标后 K 回车")
        self.assertFalse(f.window_manual_ok)
        self.assertFalse(f.far_ready)
        self.assertEqual(f.window_stage, "SELECT")
        self.assertGreater(f.window_flow_t, 0.0)
        self.assertTrue(f.shortcut_mode)

    def test_check_echo_enables_far_without_relaxing_drive(self):
        f = fc.Flight(live=False)
        f._scan("[仅联调] 不解锁，不发设定点。P 预览远距，T 找窗，点选后 K 回车看建议，M 取消，J 退出")
        self.assertTrue(f.window_check_ok)
        self.assertTrue(f.far_ready)
        self.assertTrue(f.shortcut_mode)
        self.assertFalse(f.window_manual_ok)
        f._scan("[仅联调] 远距 start")
        self.assertGreater(f.far_enabled_t, 0.0)
        f._scan("[仅联调] 远距 stop")
        self.assertGreater(f.far_stopped_t, 0.0)
        f._scan("[仅联调] 远距 timeout")
        self.assertGreater(f.far_stopped_t, 0.0)

    def test_window_far_logs_are_not_confused_with_manual_or_flow(self):
        f = fc.Flight(live=False)
        f._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动")
        f._scan("[窗户] 远距已启用，任务剩余 299.9s")
        self.assertTrue(f.window_manual_ok)
        self.assertEqual(f.window_stage, "MANUAL")
        self.assertGreater(f.far_enabled_t, 0.0)
        self.assertEqual(f.window_flow_t, 0.0)
        f._scan("[窗户] 远距已停发，停稳后单按 T 交接，继续远距须重新 P")
        self.assertGreater(f.far_stopped_t, 0.0)
        self.assertTrue(f.window_manual_ok)

    def test_speed_parsed_from_remote_not_local_constant(self):
        f = fc.Flight(live=False)
        f._scan("合速度 ≤0.4 m/s，P 或直接 T 起共 300s")
        self.assertAlmostEqual(f.teleop_xy_speed, 0.4)

    def test_window_flow_requires_a_stage_line(self):
        f = fc.Flight(live=False)
        f._scan("[gate] ★ T → 开始找环规划")
        self.assertEqual(f.stage, "auto")
        self.assertFalse(f.far_ready)
        self.assertGreater(f.window_flow_t, 0.0)   # T 被宿主接受的即时回显
        f._scan("[窗户] PATROL 搜索中 垂距 None")
        self.assertGreater(f.window_flow_t, 0.0)

    def test_window_startup_tip_is_not_manual_stage(self):
        f = fc.Flight(live=False)
        f._scan("[窗户] T 搜索，点选后 SSH 按 K 并回车，M / 移动键回手动，J 手动降落，L 紧急降落")
        self.assertTrue(f.window_mode)
        self.assertFalse(f.window_manual_ok)
        self.assertFalse(f.far_ready)

    def test_check_end_without_prefix_clears_check_flag(self):
        f = fc.Flight(live=False)
        f._scan("[仅联调] 不解锁，不发设定点。P 预览远距")
        self.assertTrue(f.window_check_ok)
        f._scan("视觉源或局部定位失效，结束仅联调")
        self.assertFalse(f.window_check_ok)
        self.assertFalse(f.far_ready)

    def test_gate_abort_clears_window_manual(self):
        f = fc.Flight(live=False)
        f._scan("[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动")
        self.assertTrue(f.far_ready)
        f._scan("[gate] 这一次放弃: 窗户图传、位姿或授权超时 —— 回手动段 (T 重来 / J 正常降落 / L 紧急降落)")
        self.assertFalse(f.window_manual_ok)
        self.assertFalse(f.far_ready)


class RawFrameTest(unittest.TestCase):
    def test_raw_headers_parsed(self):
        h = Message()
        h["X-Frame-Seq"] = "42"
        h["X-Frame-Capture"] = "1234.5"
        h["X-Frame-Age"] = "0.123"
        h["X-Frame-Stage"] = "SELECT"
        data = jpeg_bytes()

        def fake_urlopen(req, timeout=0):
            return _Resp(data, h)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen) as m:
            img, tag, meta = fc.grab_frame_meta(True, [], 0)
        # 原始 /raw.jpg 是 960x540；控制台内部无叠框放大到 1920x1080，沿用 F_PX
        self.assertEqual(img.shape, (1080, 1920, 3))
        self.assertEqual(meta["seq"], 42)
        self.assertAlmostEqual(meta["capture"], 1234.5)
        self.assertAlmostEqual(meta["age"], 0.123)
        self.assertEqual(meta["stage"], "SELECT")
        self.assertEqual(tag, "raw seq=42 cap=1234.500 age=0.12s stage=SELECT")
        self.assertTrue(fc.SNAP_RAW.endswith("/raw.jpg?q=95"))
        self.assertEqual(m.call_args.args[0].full_url, fc.SNAP_RAW)

    def test_missing_headers_raise_instead_of_using_old_composite(self):
        h = Message()
        h["X-Frame-Age"] = "0.1"
        data = jpeg_bytes()
        with mock.patch("urllib.request.urlopen", return_value=_Resp(data, h)):
            with self.assertRaisesRegex(RuntimeError, "X-Frame-Seq"):
                fc.grab_frame_meta(True, [], 0)

    def test_offline_meta(self):
        frames = [(7, {"clean": np.zeros((20, 30, 3), np.uint8), "_z": 12.0})]
        img, tag, meta = fc.grab_frame_meta(False, frames, 0)
        self.assertEqual(meta["seq"], 7)
        self.assertEqual(meta["stage"], "offline")
        self.assertEqual(img.shape, (20, 30, 3))


class PaneClickTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.paths = (str(d / "newview.json"), str(d / "click.json"), str(d / "state.json"))
        self._p = mock.patch.object(fc, "_newview_paths", return_value=self.paths)
        self._p.start()

    def tearDown(self):
        self._p.stop()
        self.tmp.cleanup()

    def _state(self, **kw):
        s = {"t": time.time(), "active": True, "stage": "SELECT", "panes": 2,
             "seq": 88, "panes_sig": "abcd"}
        s.update(kw)
        Path(self.paths[2]).write_text(json.dumps(s), encoding="utf-8")

    def test_click_request_binds_seq_and_layout(self):
        self._state()
        self.assertTrue(fc._try_pane_click("1"))
        req = json.loads(Path(self.paths[1]).read_text(encoding="utf-8"))
        self.assertEqual(req["pane"], 1)
        self.assertEqual(req["seq"], 88)
        self.assertEqual(req["panes"], 2)
        self.assertEqual(req["panes_sig"], "abcd")

    def test_missing_seq_is_consumed_with_prompt_not_sent_to_plane(self):
        self._state(seq=None)
        self.assertTrue(fc._try_pane_click("1"))
        self.assertFalse(Path(self.paths[1]).exists())

    def test_not_select_returns_false(self):
        self._state(stage="READY")
        self.assertFalse(fc._try_pane_click("1"))
        self.assertFalse(Path(self.paths[1]).exists())


class InputPumpTest(unittest.TestCase):
    def test_emergency_key_arrives_while_main_is_blocked(self):
        """模拟 O 主线程被 0.5 s 取图/推理卡住，L 仍必须在另一线程立即转发。"""
        sent = []
        sent_times = []

        def send(ch):
            sent.append(ch)
            sent_times.append((ch, time.monotonic()))

        sender = FarSender(send, hz=20.0)
        sender.begin_round(threaded=True)
        self.assertTrue(sender.observe(1, True, [450, 100, 550, 200], 1000,
                                       now=time.monotonic()))
        deadline = time.time() + 0.5
        while not sender.p_sent and time.time() < deadline:
            time.sleep(0.005)
        self.assertTrue(sender.p_sent)

        keys = FakeKeys([])
        pump = fc.KeyPump(keys, lambda ch: sender.takeover_send(ch.lower()))
        pump.start()
        time.sleep(0.05)
        with keys.lock:
            keys.q.append("L")
        t0 = time.monotonic()
        time.sleep(0.5)                     # 主线程被取图/推理阻塞
        pump.stop()
        pump.join()
        sender.stop()
        self.assertIn("l", sent)
        when = next(t for ch, t in sent_times if ch == "l")
        self.assertLess(when - t0, 0.25)
        self.assertEqual(sent[-1], "l")     # 接管后不会再补方向
        self.assertEqual(sender.revoked_reason, "takeover")


if __name__ == "__main__":
    unittest.main()
