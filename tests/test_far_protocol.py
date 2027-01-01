# -*- coding: utf-8 -*-
"""远距键盘协议发送端（far_protocol.py）的离线确定性测试。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from far_protocol import FarSender, decide_side, valid_box  # noqa: E402


class Gate(object):
    def __init__(self, far_ready=True, echo=True, alive=True):
        self.far_ready = far_ready
        self.echo = echo
        self.alive = alive

    def __call__(self):
        return self.far_ready, self.echo, self.alive


class Box(object):
    @staticmethod
    def mid(w=1000, x1=450, x2=550):
        return [x1, 100, x2, 200]

    @staticmethod
    def left(w=1000):
        return [200, 100, 300, 200]

    @staticmethod
    def right(w=1000):
        return [700, 100, 800, 200]


def make(gate=None, echo_grace=1.2, max_age=0.45):
    sent = []
    g = gate if gate is not None else Gate()
    s = FarSender(sent.append, gate_fn=g, hz=20.0, deadzone=0.06,
                  max_obs_age=max_age, echo_grace=echo_grace)
    s.begin_round(threaded=False)
    return s, sent, g


class SideTest(unittest.TestCase):
    def test_center_and_diagonals(self):
        self.assertEqual(decide_side(Box.mid(), 1000), "/")
        self.assertEqual(decide_side(Box.left(), 1000), ",")
        self.assertEqual(decide_side(Box.right(), 1000), ".")

    def test_deadzone_edges(self):
        self.assertEqual(decide_side([410, 0, 500, 10], 1000), "/")  # -4.5%
        self.assertEqual(decide_side([400, 0, 500, 10], 1000), "/")  # 正好 -5%（死区内）
        self.assertEqual(decide_side([500, 0, 600, 10], 1000), "/")  # +5%
        self.assertEqual(decide_side([490, 0, 600, 10], 1000), "/")
        self.assertEqual(decide_side([389, 0, 489, 10], 1000), ",")  # -6.1%
        self.assertEqual(decide_side([521, 0, 601, 10], 1000), ".")   # +6.1%

    def test_invalid_boxes(self):
        for b in (None, [0, 0, 0, 10], [10, 0, 5, 10], [float("nan"), 0, 5, 10],
                  [-200, 0, -100, 10], [1000, 0, 1200, 10]):
            self.assertFalse(valid_box(b, 1000), b)
        with self.assertRaises(ValueError):
            decide_side([0, 0, 0, 10], 1000)


class FarSenderTest(unittest.TestCase):
    def test_direction_hysteresis_enter_6pct_exit_3pct(self):
        s, sent, _g = make()

        def at(frac):
            cx = 500.0 + frac * 1000.0
            return [cx - 50.0, 100.0, cx + 50.0, 200.0]

        # 进入偏左用 6%：-8% -> ","；-4% 仍在滞回内保持 ","；-2% 才回 "/"
        self.assertEqual(s.observe(1, True, at(-0.08), 1000, now=0.00), True)
        self.assertEqual(s.tick(now=0.00), ",")
        s.observe(2, True, at(-0.04), 1000, now=0.05)
        self.assertEqual(s.tick(now=0.05), ",")
        s.observe(3, True, at(-0.02), 1000, now=0.10)
        self.assertEqual(s.tick(now=0.10), "/")
        # 从 "/" 跳到偏右超过 6% 立即换 "."；+4% 保持 "."；+2% 才回 "/"
        s.observe(4, True, at(+0.08), 1000, now=0.15)
        self.assertEqual(s.tick(now=0.15), ".")
        s.observe(5, True, at(+0.04), 1000, now=0.20)
        self.assertEqual(s.tick(now=0.20), ".")
        s.observe(6, True, at(+0.02), 1000, now=0.25)
        self.assertEqual(s.tick(now=0.25), "/")
        self.assertEqual(sent, ["p,", ",", "/", ".", ".", "/"])
        self.assertTrue(set("".join(sent)) <= {"p", ",", "/", "."})
        self.assertEqual("".join(sent).count("p"), 1)
        s.stop()

    def test_hysteresis_state_resets_each_round(self):
        s, sent, _g = make()
        s.observe(1, True, [560, 0, 660, 10], 1000, now=0.00)   # +8% -> "."
        self.assertEqual(s.tick(now=0.00), ".")
        # 新的一轮没有上一帧方向，+4% 应按 6% 门限直接回 "/"
        s.begin_round(threaded=False)
        s.observe(1, True, [490, 0, 590, 10], 1000, now=1.00)   # +4% -> "/"
        self.assertEqual(s.tick(now=1.00), "/")
        self.assertEqual(sent, ["p.", "p/"])
        s.stop()

    def test_p_once_then_one_direction_per_tick(self):
        s, sent, _g = make()
        self.assertTrue(s.observe(1, True, Box.mid(), 1000, now=0.0))
        self.assertEqual(sent, [])
        self.assertEqual(s.tick(now=0.0), "/")
        self.assertEqual(sent, ["p/"])
        self.assertEqual(s.tick(now=0.049), "/")      # 不到 1/20 s，不发
        self.assertEqual(sent, ["p/"])
        for t in (0.05, 0.10, 0.15):
            self.assertEqual(s.tick(now=t), "/")
        self.assertEqual(sent, ["p/", "/", "/", "/"])
        self.assertEqual(s.send_count, 4)
        # 每笔只可能是 p + 一个方向，绝无 W/QE/RF/回车
        joined = "".join(sent)
        self.assertTrue(set(joined) <= {"p", ",", "/", "."})
        self.assertEqual(joined.count("p"), 1)
        self.assertTrue(s.p_sent)
        s.stop()

    def test_direction_changes_left_center_right(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        s.observe(2, True, Box.left(), 1000, now=0.05)
        s.tick(now=0.05)
        s.observe(3, True, Box.right(), 1000, now=0.10)
        s.tick(now=0.10)
        self.assertEqual(sent, ["p/", ",", "."])

    def test_p_not_sent_before_first_new_frame_and_old_frame_does_not_arm(self):
        s, sent, _g = make()
        self.assertIsNone(s.tick(now=0.0))
        # 第一次返回的帧号之后，重复帧号不能续期；超过 0.65 s 就停止，但不自动重发
        s.observe(5, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        self.assertFalse(s.observe(5, True, Box.mid(), 1000, now=0.3))
        s.tick(now=0.7)
        self.assertEqual(s.revoked_reason, "stale_observation")
        self.assertEqual(sent.count("p/"), 1)

    def test_frames_already_seen_before_o_cannot_trigger_p(self):
        sent = []
        s = FarSender(sent.append, gate_fn=Gate(), hz=20.0,
                      max_obs_age=0.45, echo_grace=1.2)
        s.begin_round(threaded=False, min_seq=10)
        self.assertFalse(s.observe(9, True, Box.mid(), 1000, now=0.0))
        self.assertFalse(s.observe(10, True, Box.mid(), 1000, now=0.0))
        s.tick(now=0.0)
        self.assertEqual(sent, [])
        self.assertTrue(s.observe(11, True, Box.mid(), 1000, now=0.05))
        s.tick(now=0.05)
        self.assertEqual(sent, ["p/"])
        s.stop()
        s.tick(now=1.0)
        self.assertEqual(sent.count("p/"), 1)

    def test_source_age_counts_toward_staleness(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, source_age=0.4, now=0.0)
        s.tick(now=0.0)
        self.assertEqual(sent, ["p/"])
        s.tick(now=0.06)                  # 0.4 + 0.06 > 0.45
        self.assertEqual(s.revoked_reason, "stale_observation")
        s.tick(now=0.12)
        self.assertEqual(sent, ["p/"])

    def test_observation_age_boundary_044_ok_046_stop(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, source_age=0.2, now=0.0)
        s.tick(now=0.0)
        self.assertEqual(sent[0], "p/")
        self.assertEqual(s.revoked_reason, "")
        s.tick(now=0.24)                  # 0.2 + 0.24 = 0.44 <= 0.45
        self.assertEqual(s.revoked_reason, "")
        self.assertEqual(sent[-1], "/")
        send_count = len(sent)
        s.tick(now=0.26)                  # 0.2 + 0.26 = 0.46 > 0.45
        self.assertEqual(s.revoked_reason, "stale_observation")
        self.assertEqual(len(sent), send_count)

    def test_send_gap_over_03_stops_instead_of_resuming(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        self.assertEqual(sent, ["p/"])
        # 模拟发送线程卡 0.31 s；观测本身仍新鲜，但主机已按 0.3 s 停发。
        s.tick(now=0.31)
        self.assertEqual(s.revoked_reason, "send_gap")
        self.assertEqual(sent, ["p/"])
        s.tick(now=0.35)
        self.assertEqual(sent, ["p/"])

    def test_invalid_before_p_waits_then_starts(self):
        s, sent, _g = make()
        self.assertTrue(s.observe(1, False, None, 1000, now=0.0))
        self.assertIsNone(s.tick(now=0.1))
        self.assertEqual(sent, [])
        self.assertEqual(s.revoked_reason, "")
        s.observe(2, True, Box.mid(), 1000, now=0.2)
        s.tick(now=0.2)
        self.assertEqual(sent, ["p/"])

    def test_invalid_box_after_p_stops_and_never_resumes(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        s.observe(2, True, None, 1000, now=0.05)   # ok 但读框坏，不能当偏差 0
        s.tick(now=0.05)
        self.assertEqual(s.revoked_reason, "tracking_invalid")
        n = len(sent)
        s.observe(3, True, Box.mid(), 1000, now=0.10)
        s.tick(now=0.10)
        self.assertEqual(len(sent), n)
        self.assertEqual(s.revoked_reason, "tracking_invalid")

    def test_lost_after_p_stops_immediately(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        s.observe(2, False, None, 1000, now=0.05, lost=True)
        s.tick(now=0.05)
        self.assertEqual(s.revoked_reason, "tracking_lost")
        n = len(sent)
        s.tick(now=0.1)
        self.assertEqual(len(sent), n)

    def test_coast_keeps_last_direction_until_obs_stale(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        self.assertTrue(s.observe(2, False, None, 1000, now=0.05))   # coast 不刷新
        self.assertEqual(s.tick(now=0.20), "/")
        self.assertEqual(s.revoked_reason, "")
        self.assertEqual(s.observe(3, False, None, 1000, now=0.30), True)
        s.tick(now=0.51)
        self.assertEqual(s.revoked_reason, "stale_observation")

    def test_no_enable_echo_stops_without_resending_p(self):
        g = Gate(echo=False)
        s, sent, _g = make(gate=g, echo_grace=1.2)
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        seq = 1
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.25):
            seq += 1
            s.observe(seq, True, Box.mid(), 1000, now=t)
            s.tick(now=t)
        self.assertFalse(s.echo_seen)
        s.tick(now=1.25)
        self.assertEqual(s.revoked_reason, "no_enable_echo")
        self.assertEqual("".join(sent).count("p"), 1)
        s.tick(now=2.0)
        self.assertEqual("".join(sent).count("p"), 1)

    def test_echo_arrives_keeps_running(self):
        g = Gate(echo=False)
        s, sent, _g = make(gate=g, echo_grace=1.2)
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        g.echo = True
        s.tick(now=0.05)
        self.assertTrue(s.echo_seen)
        self.assertEqual(s.revoked_reason, "")
        self.assertEqual(sent, ["p/", "/"])

    def test_left_manual_or_dead_ssh_stops(self):
        g = Gate()
        s, sent, _g = make(gate=g)
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        g.far_ready = False
        s.tick(now=0.05)
        self.assertEqual(s.revoked_reason, "left_manual_or_check")
        n = len(sent)
        s.tick(now=0.1)
        self.assertEqual(len(sent), n)

    def test_takeover_send_stops_then_sends_exactly_key(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        s.takeover_send("l")
        self.assertEqual(sent[-1], "l")
        self.assertEqual(s.revoked_reason, "takeover")
        n = len(sent)
        s.tick(now=0.05)
        s.tick(now=0.10)
        self.assertEqual(len(sent), n)
        self.assertEqual(sent.count("l"), 1)

    def test_request_stop_sends_space_once(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        self.assertIsNotNone(s.request_stop(send_space=True, reason="arrived"))
        self.assertEqual(sent[-1], " ")
        n = len(sent)
        self.assertIsNone(s.request_stop(send_space=True, reason="again"))
        self.assertEqual(len(sent), n)
        self.assertEqual("".join(sent).count(" "), 1)

    def test_takeover_space_prevents_duplicate_request_stop(self):
        s, sent, _g = make()
        s.observe(1, True, Box.mid(), 1000, now=0.0)
        s.tick(now=0.0)
        s.takeover_send(" ")
        self.assertIsNone(s.request_stop(send_space=True, reason="again"))
        self.assertEqual("".join(sent).count(" "), 1)


if __name__ == "__main__":
    unittest.main()
