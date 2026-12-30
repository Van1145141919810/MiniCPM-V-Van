# -*- coding: utf-8 -*-
"""真实本地 HTTP 端到端：GCS /raw.jpg → fly_console.grab_frame_meta()。"""
import importlib.util
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import fly_console as fc  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "wgf_integration", ROOT / "scripts" / "window_gcs_far.py")
WGF = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(WGF)


class RawHttpIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.old_snap = WGF.SNAP
        self.snap = WGF._Snapshot()
        WGF.SNAP = self.snap
        self.httpd = WGF._start_snapshot_server(0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        WGF.SNAP = self.old_snap

    def test_console_gets_clean_frame_seq_and_capture_over_http(self):
        yy, xx = np.mgrid[0:540, 0:960]
        left = np.empty((540, 960, 3), np.uint8)
        left[..., 0] = (xx % 256)
        left[..., 1] = (yy % 256)
        left[..., 2] = ((xx + yy) % 256)
        state = {"seq": 37, "stage": "SELECT", "active": True,
                 "panes": [], "t": 12345.678}
        self.assertTrue(self.snap.update(left, state, view=np.zeros_like(left),
                                         received=time.time()))
        url = "http://127.0.0.1:%d/raw.jpg?q=95" % self.port
        with mock.patch.object(fc, "SNAP_RAW", url):
            img, tag, meta = fc.grab_frame_meta(True, [], 0)
        self.assertEqual(img.shape, (1080, 1920, 3))
        ref = cv2.resize(left, (1920, 1080), interpolation=cv2.INTER_LINEAR)
        diff = float(np.mean(np.abs(img.astype(np.float32) - ref.astype(np.float32))))
        self.assertLess(diff, 4.0)                # 无叠框、无缩放的净图
        self.assertEqual(meta["seq"], 37)
        self.assertAlmostEqual(meta["capture"], 12345.678)
        self.assertEqual(meta["stage"], "SELECT")
        self.assertGreaterEqual(meta["age"], 0.0)
        self.assertIn("raw seq=37 cap=12345.678", tag)


if __name__ == "__main__":
    unittest.main()
