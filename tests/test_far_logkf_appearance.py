# -*- coding: utf-8 -*-
"""2027-01-01：低帧率 log-KF + 重锚外观核验的单元测试（离线，无硬件）。"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from far_tracker import (FarTracker, _KFLog, enable_log_kf,  # noqa: E402
                         reset_to_cv_kf, appearance_score, filter_by_appearance)


class FarLogKfTest(unittest.TestCase):
    def test_enable_log_kf_switches_and_tracks(self):
        tr = FarTracker([100.0, 100.0, 200.0, 200.0], win_ratio=1.0)
        ok, src = tr.update([[102.0, 102.0, 202.0, 202.0, 0.9]], [])
        self.assertTrue(ok)
        self.assertNotIsInstance(tr.kf, _KFLog)
        enable_log_kf(tr)
        self.assertIsInstance(tr.kf, _KFLog)
        self.assertEqual(tr.kf.tau, 1.5)      # 2027-01-01 A/B：tau=1.5 最优
        ok, src = tr.update([[110.0, 110.0, 210.0, 210.0, 0.9]], [])
        self.assertTrue(ok)
        b = tr.box
        self.assertTrue(np.isfinite(b).all())
        self.assertGreater(b[2] - b[0], 1.0)
        self.assertGreater(b[3] - b[1], 1.0)
        # 幂等：重复调用不重置已学到的 log-KF 状态
        kf_before = tr.kf
        enable_log_kf(tr)
        self.assertIs(tr.kf, kf_before)

    def test_log_kf_predicts_and_updates_with_five_element_box(self):
        tr = FarTracker([100.0, 100.0, 200.0, 200.0])
        enable_log_kf(tr)
        tr.predict(1.0)
        tr.kf.update([105.0, 105.0, 205.0, 205.0, 0.5])  # 带分数的检测框也可
        self.assertTrue(np.isfinite(tr.kf.box()).all())

    def test_reset_to_cv_kf_for_new_round(self):
        tr = FarTracker([100.0, 100.0, 200.0, 200.0])
        enable_log_kf(tr)
        self.assertIsInstance(tr.kf, _KFLog)
        reset_to_cv_kf(tr)
        self.assertNotIsInstance(tr.kf, _KFLog)
        ok, src = tr.update([[104.0, 104.0, 204.0, 204.0, 0.9]], [])
        self.assertTrue(ok)
        self.assertTrue(np.isfinite(tr.box).all())
        # 重置后再 enable 仍可切回 log-KF（新一轮低帧率）
        enable_log_kf(tr)
        self.assertIsInstance(tr.kf, _KFLog)


class AppearanceTest(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((540, 960), np.uint8)
        rng = np.random.RandomState(7)
        self.gray[200:300, 430:530] = (rng.rand(100, 100) * 255).astype(np.uint8)
        self.gray[200:300, 650:750] = 40
        self.gray[250, 430:530] = 255
        self.box = [430.0, 200.0, 530.0, 300.0]

    def test_same_box_scores_one_and_unrelated_box_is_lower(self):
        s_same = appearance_score(self.gray, self.box, self.gray, self.box)[2]
        self.assertGreater(s_same, 0.99)
        s_other = appearance_score(self.gray, self.box, self.gray,
                                   [650.0, 200.0, 750.0, 300.0])[2]
        self.assertLess(s_other, 0.30)

    def test_filter_keeps_overlap_and_rejects_far_distractor(self):
        tr = FarTracker(self.box, win_ratio=1.0)
        # 这个框与预测框 IoU≈0.05（能过几何预筛）但内容明显不同 → 应由外观门拒绝
        self.gray[200:300, 520:630] = 20
        high = [self.box + [0.9], [520.0, 200.0, 620.0, 300.0, 0.9]]
        kept_h, kept_l, rej = filter_by_appearance(
            high, [], tr, self.gray, self.box, self.gray, th=0.30)
        self.assertEqual(len(kept_h), 1)
        self.assertEqual(kept_h[0][:4], self.box)
        self.assertEqual(rej, 1)

    def test_empty_gray_patch_does_not_raise(self):
        z = np.zeros((540, 960), np.uint8)
        s = appearance_score(z, self.box, z, self.box)
        self.assertLessEqual(s[2], -0.99)


if __name__ == "__main__":
    unittest.main()
