"""Tests for scripts/window_gcs_far.py (raw frame endpoint + frame-bound numeric pane click).

Standard library + numpy/cv2 only. No aircraft, no real windows, no fixed ports:
the HTTP tests bind 127.0.0.1:0 and close the server. All snapshot/control state is
isolated from the module globals.
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
_MOD_NAME = "window_gcs_far_under_test"
_spec = importlib.util.spec_from_file_location(_MOD_NAME, SCRIPTS / "window_gcs_far.py")
WGF = importlib.util.module_from_spec(_spec)
sys.modules[_MOD_NAME] = WGF
_spec.loader.exec_module(WGF)

Q1 = [[100, 100], [200, 100], [200, 300], [100, 300]]
Q2 = [[500, 100], [700, 100], [700, 300], [500, 300]]


def _make_frame(seed=0, shape=(540, 960, 3)):
    """Smooth synthetic BGR frame; distinct seeds give clearly distinct pixels."""
    h, w = shape[0], shape[1]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.empty(shape, np.uint8)
    img[..., 0] = np.clip(xx / (w - 1) * 200.0 + 20.0 + seed * 3.0, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(yy / (h - 1) * 200.0 + 20.0 + seed * 5.0, 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(np.mod(xx + yy + seed * 37.0, 240.0) + 8.0, 0, 255).astype(np.uint8)
    return img


def _solid(color, shape=(540, 960, 3)):
    img = np.empty(shape, np.uint8)
    img[:] = color
    return img


def _decode(jpeg_bytes):
    return cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)


def _mean_abs_diff(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def _compose_with_overlay(left, state, show):
    """Fake human-facing composer: draws a big red block on a copy."""
    out = left.copy()
    cv2.rectangle(out, (8, 8), (180, 110), (0, 0, 255), -1)
    cv2.putText(out, "OLD FAR", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def _state(seq=1, stage="SELECT", active=True, panes=None, **extra):
    d = {"seq": seq, "stage": stage, "active": active,
         "panes": list(panes) if panes is not None else [{"raw_quad": Q1}, {"raw_quad": Q2}]}
    d.update(extra)
    return d


def _hdr(headers, name):
    low = name.lower()
    for key, value in headers.items():
        if key.lower() == low:
            return value
    return None


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._saved = {name: getattr(WGF, name)
                       for name in ("SNAP", "_NEWSTATE", "_CLICK", "_NEWVIEW")}
        self.snap = WGF._Snapshot()
        WGF.SNAP = self.snap
        WGF._NEWSTATE = str(self.tmp / "cpmv_newstate.json")
        WGF._CLICK = str(self.tmp / "cpmv_click.json")
        WGF._NEWVIEW = str(self.tmp / "cpmv_newview.json")

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(WGF, name, value)
        self._tmp.cleanup()


class SnapshotCacheTest(_Base):
    def test_placeholder_has_no_raw_until_first_frame(self):
        raw, frame = self.snap.get_raw()
        self.assertIsNone(raw)
        self.assertIsNone(frame)
        view, frame2 = self.snap.get_view()
        self.assertIsNotNone(view)
        self.assertIsNone(frame2)
        raw2, view2, frame3 = self.snap.get_both()
        self.assertIsNone(raw2)
        self.assertEqual(view2, view)
        self.assertIsNone(frame3)
        meta = self.snap.meta()
        self.assertIsNone(meta["seq"])
        self.assertIsNone(meta["capture"])
        self.assertIsNone(meta["received"])
        self.assertIsNone(meta["age_ms"])
        self.assertEqual(meta["panes"], 0)
        self.assertIsNone(meta["width"])
        self.assertIsNone(meta["height"])

    def test_raw_is_clean_while_composed_has_overlay(self):
        left = _make_frame(1)
        before = left.copy()
        state = _state(seq=3, t_cap=10.5)
        received = time.time()
        ok = self.snap.update(left, state, received=received,
                              view=_compose_with_overlay(left, state, False))
        self.assertTrue(ok)
        self.assertTrue(np.array_equal(left, before), "update must not modify the input frame")
        raw, view, frame = self.snap.get_both()
        self.assertIsNotNone(frame)
        self.assertEqual(frame.seq, 3)
        self.assertEqual(frame.capture, 10.5)
        self.assertEqual(frame.capture_source, "t_cap")
        self.assertEqual(frame.stage, "SELECT")
        self.assertTrue(frame.active)
        self.assertEqual(frame.panes, 2)
        self.assertEqual(frame.width, 960)
        self.assertEqual(frame.height, 540)
        raw_img = _decode(raw)
        view_img = _decode(view)
        self.assertEqual(raw_img.shape, (540, 960, 3))
        self.assertEqual(view_img.shape, (1080, 1920, 3))
        # raw pixels approximate the input frame (JPEG q=95), no overlay
        self.assertLess(_mean_abs_diff(raw_img, left), 2.0)
        region = (slice(8, 110), slice(8, 180))
        self.assertLess(_mean_abs_diff(raw_img[region], left[region]), 8.0)
        # composed view has a red block where raw does not (BGR red channel rises)
        view_region = (slice(16, 220), slice(16, 360))
        self.assertGreater(float(view_img[view_region][..., 2].mean()),
                           float(raw_img[region][..., 2].mean()) + 80.0)
        self.assertGreater(float(view_img[view_region][..., 2].mean()), 180.0)

    def test_same_frame_replacement(self):
        f1 = _make_frame(1)
        f2 = _make_frame(2)
        self.assertTrue(self.snap.update(
            f1, _state(seq=1, t_cap=100.0), received=time.time(),
            view=_compose_with_overlay(f1, None, False)))
        r1, v1, fr1 = self.snap.get_both()
        self.assertTrue(self.snap.update(
            f2, _state(seq=2, t_cap=200.0), received=time.time(),
            view=_compose_with_overlay(f2, None, False)))
        r2, v2, fr2 = self.snap.get_both()
        self.assertIsNot(fr1, fr2)
        self.assertEqual((fr1.seq, fr2.seq), (1, 2))
        d1, d2 = _decode(r1), _decode(r2)
        self.assertLess(_mean_abs_diff(d1, f1), 2.0)
        self.assertLess(_mean_abs_diff(d2, f2), 2.0)
        self.assertGreater(_mean_abs_diff(d2, f1), 10.0)
        self.assertNotEqual(v1, v2)
        legacy, age = self.snap.get()
        self.assertEqual(legacy, v2)
        self.assertIsNotNone(age)
        self.assertGreaterEqual(age, 0.0)

    def test_failed_encode_keeps_previous_frame(self):
        f1 = _make_frame(1)
        self.assertTrue(self.snap.update(
            f1, _state(seq=1, t_cap=100.0), received=time.time(),
            view=_compose_with_overlay(f1, None, False)))

        def boom(*args, **kwargs):
            raise RuntimeError("compose failed")

        ok = self.snap.update(_make_frame(2), _state(seq=2, t_cap=200.0),
                              received=time.time(), compose=boom)
        self.assertFalse(ok)
        raw, view, frame = self.snap.get_both()
        self.assertEqual(frame.seq, 1)
        self.assertLess(_mean_abs_diff(_decode(raw), f1), 2.0)

    def test_mutating_composer_cannot_pollute_raw(self):
        left = _make_frame(1)
        original = left.copy()

        def bad_compose(img, state, show):
            img[:] = 0
            cv2.rectangle(img, (0, 0), (100, 100), (0, 0, 255), -1)
            return img

        ok = self.snap.update(left, _state(seq=4, t_cap=1.0), received=time.time(),
                              compose=bad_compose)
        self.assertTrue(ok)
        raw, view, frame = self.snap.get_both()
        self.assertEqual(frame.seq, 4)
        self.assertLess(_mean_abs_diff(_decode(raw), original), 2.0)

    def test_real_compose_does_not_modify_input(self):
        saved = (WGF._far_advice,)
        WGF._far_advice = lambda: None
        try:
            left = _make_frame(1)
            before = left.copy()
            out = WGF._compose(left, {}, False)
            self.assertIsNot(out, left)
            self.assertTrue(np.array_equal(left, before))
            out[:] = 0
            self.assertTrue(np.array_equal(left, before))
        finally:
            WGF._far_advice = saved[0]

    def test_concurrent_pair_is_always_one_frame(self):
        colors = [(20, 40, 60), (80, 120, 160), (140, 180, 220),
                  (200, 60, 100), (60, 200, 140), (240, 230, 10)]
        frames = [_solid(c) for c in colors]
        stop = threading.Event()
        errors = []

        def writer():
            i = 0
            while not stop.is_set():
                k = i % len(frames)
                ok = self.snap.update(
                    frames[k], _state(seq=1000 + k, t_cap=float(k)),
                    received=time.time(),
                    view=_compose_with_overlay(frames[k], None, False))
                if not ok:
                    errors.append("update failed at %d" % i)
                i += 1

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        seen = 0
        try:
            deadline = time.time() + 3.0
            while time.time() < deadline and seen < 60:
                raw, view, frame = self.snap.get_both()
                if frame is None:
                    continue
                rimg = _decode(raw)
                vimg = _decode(view)
                # bottom-right pixel is outside the fake overlay; view is 2x upscaled
                rp = rimg[270, 480].astype(int)
                vp = vimg[540, 960].astype(int)
                if int(np.abs(rp - vp).max()) > 30:
                    errors.append("mixed frame seq=%s raw=%s view=%s"
                                  % (frame.seq, rp.tolist(), vp.tolist()))
                    break
                seen += 1
        finally:
            stop.set()
            thread.join(timeout=3.0)
        self.assertEqual(errors, [])
        self.assertGreater(seen, 5)


class SnapshotHttpTest(_Base):
    def setUp(self):
        super().setUp()
        self.httpd = WGF._start_snapshot_server(0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        super().tearDown()

    def _request(self, path, method="GET"):
        url = "http://127.0.0.1:%d%s" % (self.port, path)
        req = urllib.request.Request(url, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            headers = dict(exc.headers.items())
            exc.close()
            return exc.code, headers, body

    def _assert_cors(self, headers):
        self.assertEqual(_hdr(headers, "Access-Control-Allow-Origin"), "*")
        expose = _hdr(headers, "Access-Control-Expose-Headers") or ""
        for name in ("X-Frame-Seq", "X-Frame-Capture", "X-Frame-Age", "X-Frame-Stage"):
            self.assertIn(name, expose)

    def test_raw_headers_and_meta_complete(self):
        left = _make_frame(1)
        state = _state(seq=7, stage="SELECT", active=True, t_cap=123.5)
        t_before = time.time()
        self.assertTrue(self.snap.update(
            left, state, received=time.time(),
            view=_compose_with_overlay(left, state, False)))

        code, headers, body = self._request("/raw.jpg")
        self.assertEqual(code, 200)
        self.assertEqual(_hdr(headers, "Content-Type"), "image/jpeg")
        self.assertEqual(_hdr(headers, "Cache-Control"), "no-store")
        self._assert_cors(headers)
        self.assertEqual(_hdr(headers, "X-Frame-Seq"), "7")
        self.assertAlmostEqual(float(_hdr(headers, "X-Frame-Capture")), 123.5)
        age = float(_hdr(headers, "X-Frame-Age"))
        self.assertGreaterEqual(age, 0.0)
        self.assertLess(age, 5.0)
        self.assertEqual(_hdr(headers, "X-Frame-Stage"), "SELECT")
        raw_img = _decode(body)
        self.assertEqual(raw_img.shape, (540, 960, 3))
        self.assertLess(_mean_abs_diff(raw_img, left), 2.0)

        code, headers, body = self._request("/snapshot.jpg")
        self.assertEqual(code, 200)
        self.assertEqual(_hdr(headers, "Content-Type"), "image/jpeg")
        self._assert_cors(headers)
        self.assertEqual(_hdr(headers, "X-Frame-Seq"), "7")
        self.assertEqual(_hdr(headers, "X-Frame-Stage"), "SELECT")
        self.assertGreaterEqual(float(_hdr(headers, "X-Frame-Age")), 0.0)
        view_img = _decode(body)
        self.assertEqual(view_img.shape, (1080, 1920, 3))
        self.assertGreater(float(view_img[16:220, 16:360][..., 2].mean()), 180.0)

        code, headers, body = self._request("/frame_meta.json")
        self.assertEqual(code, 200)
        self.assertTrue(_hdr(headers, "Content-Type").startswith("application/json"))
        self._assert_cors(headers)
        meta = json.loads(body.decode("utf-8"))
        for key in ("seq", "capture", "received", "age_ms", "stage", "active",
                    "panes", "width", "height"):
            self.assertIn(key, meta)
        self.assertEqual(meta["seq"], 7)
        self.assertEqual(meta["capture"], 123.5)
        self.assertEqual(meta["capture_source"], "t_cap")
        self.assertGreaterEqual(meta["received"], t_before - 1.0)
        self.assertLessEqual(meta["received"], time.time() + 1.0)
        self.assertGreaterEqual(meta["age_ms"], 0.0)
        self.assertEqual(meta["stage"], "SELECT")
        self.assertTrue(meta["active"])
        self.assertEqual(meta["panes"], 2)
        self.assertEqual(meta["panes_sig"], WGF._panes_sig(state["panes"]))
        self.assertEqual(meta["width"], 960)
        self.assertEqual(meta["height"], 540)

    def test_legacy_src_raw_alias_returns_clean_raw(self):
        left = _make_frame(1)
        self.snap.update(left, _state(seq=8, t_cap=1.0), received=time.time(),
                         view=_compose_with_overlay(left, None, False))
        code, headers, raw_body = self._request("/raw.jpg")
        self.assertEqual(code, 200)
        code, headers2, body = self._request("/snapshot.jpg?src=raw&w=0&q=90")
        self.assertEqual(code, 200)
        self.assertEqual(body, raw_body)
        self.assertEqual(_hdr(headers2, "X-Frame-Seq"), "8")
        img = _decode(body)
        self.assertEqual(img.shape, (540, 960, 3))
        self.assertLess(_mean_abs_diff(img, left), 2.0)
        code, headers3, body3 = self._request("/snapshot.jpg?w=0&q=90")
        self.assertEqual(code, 200)
        self.assertEqual(_decode(body3).shape, (1080, 1920, 3))

    def test_no_raw_or_meta_before_first_frame(self):
        fresh = WGF._Snapshot()
        WGF.SNAP = fresh
        code, headers, _ = self._request("/raw.jpg")
        self.assertEqual(code, 503)
        self.assertEqual(_hdr(headers, "Access-Control-Allow-Origin"), "*")
        code, headers, body = self._request("/snapshot.jpg")
        self.assertEqual(code, 200)
        self.assertEqual(_decode(body).shape, (1080, 1920, 3))
        code, headers, body = self._request("/frame_meta.json")
        self.assertEqual(code, 200)
        meta = json.loads(body.decode("utf-8"))
        self.assertIsNone(meta["seq"])
        self.assertIsNone(meta["capture"])
        self.assertIsNone(meta["received"])
        self.assertIsNone(meta["age_ms"])
        self.assertEqual(meta["panes"], 0)
        WGF.SNAP = self.snap

    def test_capture_key_fallback_and_missing_capture(self):
        left = _make_frame(1)
        self.snap.update(left, {"seq": 9, "capture_t": 77.25, "stage": "SELECT",
                                "active": True, "panes": []},
                         received=time.time(), view=_compose_with_overlay(left, None, False))
        meta = self.snap.meta()
        self.assertEqual(meta["seq"], 9)
        self.assertEqual(meta["capture"], 77.25)
        self.assertEqual(meta["capture_source"], "capture_t")
        self.assertEqual(meta["panes"], 0)

        with contextlib.redirect_stdout(io.StringIO()):
            self.snap.update(left, {"seq": 10, "stage": "APPROACH"},
                             received=time.time(), view=_compose_with_overlay(left, None, False))
        meta = self.snap.meta()
        self.assertEqual(meta["seq"], 10)
        self.assertIsNone(meta["capture"])
        self.assertEqual(meta["capture_source"], "none")
        self.assertFalse(meta["active"])
        self.assertEqual(meta["stage"], "APPROACH")
        code, headers, _ = self._request("/raw.jpg")
        self.assertEqual(code, 200)
        self.assertEqual(_hdr(headers, "X-Frame-Seq"), "10")
        self.assertEqual(_hdr(headers, "X-Frame-Capture"), "")
        self.assertEqual(_hdr(headers, "X-Frame-Stage"), "APPROACH")

        self.snap.update(left, {"capture_seq": 11, "t_cap": 5.0, "stage": "SELECT",
                                "active": True},
                         received=time.time(), view=_compose_with_overlay(left, None, False))
        meta = self.snap.meta()
        self.assertEqual(meta["seq"], 11)
        self.assertEqual(meta["capture"], 5.0)
        self.assertEqual(meta["capture_source"], "t_cap")

    def test_unknown_path_and_options(self):
        code, headers, _ = self._request("/does-not-exist")
        self.assertEqual(code, 404)
        self.assertEqual(_hdr(headers, "Access-Control-Allow-Origin"), "*")
        code, headers, _ = self._request("/raw.jpg", method="OPTIONS")
        self.assertEqual(code, 204)
        self.assertEqual(_hdr(headers, "Access-Control-Allow-Origin"), "*")
        self.assertIn("GET", _hdr(headers, "Access-Control-Allow-Methods") or "")


class ConsumeClickTest(_Base):
    def _write_click(self, payload):
        with open(WGF._CLICK, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    def _req(self, state, pane=1, **overrides):
        req = {"pane": pane, "seq": state.get("seq"),
               "panes": len(state.get("panes") or []),
               "panes_sig": WGF._panes_sig(state.get("panes") or []),
               "t": time.time()}
        req.update(overrides)
        return req

    def _consume(self, state):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ret = WGF._consume_click(state)
        return ret, buf.getvalue()

    def _click_exists(self):
        return Path(WGF._CLICK).exists()

    def test_accept_same_seq_and_frame_binding(self):
        state = _state(seq=5)
        self._write_click(self._req(state, pane=1))
        ret, out = self._consume(state)
        self.assertEqual(ret, [150, 200])
        self.assertFalse(self._click_exists())
        self.assertIn("seq=5", out)

    def test_accept_pane_two_center(self):
        state = _state(seq=6)
        self._write_click(self._req(state, pane=2))
        ret, _ = self._consume(state)
        self.assertEqual(ret, [600, 200])
        self.assertFalse(self._click_exists())

    def test_reject_old_seq_beyond_short_drift_and_delete(self):
        state = _state(seq=5)
        self._write_click(self._req(state, seq=4, t=time.time() - 2.0))
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())
        self.assertIn("画面已更新/窗格已变，请重看 B 窗口后重选", out)

    def test_accept_one_frame_drift_when_layout_signature_same(self):
        state = _state(seq=5)
        self._write_click(self._req(state, seq=4))
        ret, out = self._consume(state)
        self.assertEqual(ret, [150, 200])
        self.assertFalse(self._click_exists())
        self.assertIn("请求帧 seq=4 已前进到 seq=5", out)

    def test_reject_drift_without_signature(self):
        state = _state(seq=5)
        req = self._req(state, seq=4)
        req.pop("panes_sig")
        self._write_click(req)
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())
        self.assertIn("请重看 B 窗口后重选", out)

    def test_reject_panes_sig_mismatch_and_delete(self):
        state = _state(seq=5)
        self._write_click(self._req(state, panes_sig="0" * 32))
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())
        self.assertIn("画面已更新/窗格已变，请重看 B 窗口后重选", out)

    def test_reject_when_same_seq_but_pane_order_changed(self):
        # same seq and count, but window panes swapped: signature must stop a neighbor click
        seen_state = _state(seq=5, panes=[{"raw_quad": Q1}, {"raw_quad": Q2}])
        swapped_state = _state(seq=5, panes=[{"raw_quad": Q2}, {"raw_quad": Q1}])
        self._write_click(self._req(seen_state, pane=1))
        ret, out = self._consume(swapped_state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())
        self.assertIn("画面已更新/窗格已变，请重看 B 窗口后重选", out)

    def test_reject_expired_and_delete(self):
        state = _state(seq=5)
        self._write_click(self._req(state, t=time.time() - 9.0))
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())
        self.assertIn("画面已更新/窗格已变，请重看 B 窗口后重选", out)

    def test_reject_panes_count_mismatch(self):
        state = _state(seq=5)
        self._write_click(self._req(state, panes=3))
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())
        self.assertIn("画面已更新/窗格已变，请重看 B 窗口后重选", out)

    def test_reject_not_select_or_inactive(self):
        for state in (_state(seq=5, stage="APPROACH"), _state(seq=5, active=False)):
            self._write_click(self._req(state))
            ret, out = self._consume(state)
            self.assertIsNone(ret)
            self.assertFalse(self._click_exists())
            self.assertIn("请重看 B 窗口后重选", out)

    def test_reject_out_of_range_pane(self):
        state = _state(seq=5)
        for pane in (0, 3, 9):
            self._write_click(self._req(state, pane=pane))
            ret, out = self._consume(state)
            self.assertIsNone(ret)
            self.assertFalse(self._click_exists())
            self.assertIn("请重看 B 窗口后重选", out)

    def test_reject_missing_seq(self):
        state = _state(seq=None)
        self._write_click(self._req(state, pane=1))
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())
        self.assertIn("请重看 B 窗口后重选", out)

    def test_legacy_request_without_sig_still_frame_bound(self):
        state = _state(seq=5)
        req = {"pane": 1, "seq": 5, "panes": 2, "t": time.time()}
        self._write_click(req)
        ret, _ = self._consume(state)
        self.assertEqual(ret, [150, 200])
        self._write_click(dict(req, seq=4))
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())

    def test_reject_pane_without_quad(self):
        state = _state(seq=5, panes=[{"raw_quad": None}])
        self._write_click({"pane": 1, "seq": 5, "panes": 1,
                           "panes_sig": WGF._panes_sig(state["panes"]), "t": time.time()})
        ret, out = self._consume(state)
        self.assertIsNone(ret)
        self.assertFalse(self._click_exists())

    def test_no_request_returns_none(self):
        ret, _ = self._consume(_state(seq=5))
        self.assertIsNone(ret)


class StateAndWrapperTest(_Base):
    def test_panes_sig_rounding_and_sensitivity(self):
        p1 = [{"raw_quad": [[100.2, 100.1], [200.4, 100.3], [200.3, 300.2], [100.1, 300.4]]}]
        p2 = [{"raw_quad": [[100.4, 100.2], [200.1, 100.1], [200.2, 300.1], [100.3, 300.1]]}]
        p3 = [{"raw_quad": [[100.8, 100.1], [200.4, 100.3], [200.3, 300.2], [100.1, 300.4]]}]
        sig1 = WGF._panes_sig(p1)
        self.assertEqual(len(sig1), 32)
        self.assertEqual(WGF._panes_sig(p2), sig1)
        self.assertNotEqual(WGF._panes_sig(p3), sig1)
        self.assertNotEqual(WGF._panes_sig([{"raw_quad": Q1}, {"raw_quad": Q2}]),
                            WGF._panes_sig([{"raw_quad": Q2}, {"raw_quad": Q1}]))
        self.assertEqual(WGF._panes_sig([]), WGF._panes_sig(None))

    def test_state_payload_matches_state(self):
        state = _state(seq=17, stage="SELECT", active=True, chosen=2, t_cap=1.0)
        payload = WGF._state_payload(state, now=1234.5)
        self.assertEqual(set(payload), {"t", "active", "stage", "panes", "panes_sig",
                                        "chosen", "seq"})
        self.assertEqual(payload["t"], 1234.5)
        self.assertTrue(payload["active"])
        self.assertEqual(payload["stage"], "SELECT")
        self.assertEqual(payload["panes"], 2)
        self.assertEqual(payload["panes_sig"], WGF._panes_sig(state["panes"]))
        self.assertEqual(payload["chosen"], 2)
        self.assertEqual(payload["seq"], 17)

    def _patched(self, **overrides):
        saved = {k: getattr(WGF, k) for k in overrides}
        for key, value in overrides.items():
            setattr(WGF, key, value)
        return saved

    def test_wrapper_writes_state_and_snapshot_before_display_every_frame(self):
        seen = {"calls": []}

        def orig_call(display_self, left, state):
            with open(WGF._NEWSTATE, "r", encoding="utf-8") as fh:
                seen["state_at_display"] = json.load(fh)
            raw, view, frame = WGF.SNAP.get_both()
            seen["meta_at_display"] = WGF.SNAP.meta()
            seen["raw_at_display"] = raw
            seen["calls"].append(state["seq"])
            return None, False

        class FakeFar:
            def __init__(self):
                self.shown = []

            def show(self, img):
                self.shown.append(img.copy())

        far = FakeFar()
        call = WGF._make_call(orig_call, far)
        saved = self._patched(_compose=_compose_with_overlay,
                              _far_advice=lambda: None, _show_new=lambda: False)
        try:
            for seq in (21, 22):
                left = _make_frame(seq)
                state = _state(seq=seq, chosen=None, t_cap=1000.0 + seq)
                click, cancel = call(object(), left, state)
                self.assertIsNone(click)
                self.assertFalse(cancel)
                # at the moment Display runs (operator sees this frame), state + snapshot match it
                self.assertEqual(seen["state_at_display"]["seq"], seq)
                self.assertEqual(seen["state_at_display"]["stage"], "SELECT")
                self.assertTrue(seen["state_at_display"]["active"])
                self.assertEqual(seen["state_at_display"]["panes"], 2)
                self.assertEqual(seen["state_at_display"]["panes_sig"],
                                 WGF._panes_sig(state["panes"]))
                self.assertEqual(seen["state_at_display"]["chosen"], None)
                self.assertLess(abs(time.time() - seen["state_at_display"]["t"]), 2.0)
                self.assertEqual(seen["meta_at_display"]["seq"], seq)
                self.assertEqual(seen["meta_at_display"]["capture"], 1000.0 + seq)
                self.assertEqual(seen["meta_at_display"]["panes"], 2)
                self.assertEqual(seen["meta_at_display"]["stage"], "SELECT")
                self.assertTrue(seen["meta_at_display"]["active"])
                self.assertLess(_mean_abs_diff(_decode(seen["raw_at_display"]), left), 2.0)
                self.assertEqual(len(far.shown), seq - 20)
                self.assertEqual(far.shown[-1].shape, (540, 960, 3))
                # second write after Display keeps the same frame binding
                final = WGF._read_json(WGF._NEWSTATE)
                self.assertEqual(final["seq"], seq)
                self.assertEqual(final["panes_sig"], WGF._panes_sig(state["panes"]))
            # both calls happened back-to-back (<0.1s): both frames were written (no throttle)
            self.assertEqual(seen["calls"], [21, 22])
        finally:
            self._patched(**saved)

    def test_wrapper_numeric_click_binding_and_mouse_priority(self):
        reply = {"click": None, "cancel": False}

        def orig_call(display_self, left, state):
            return reply["click"], reply["cancel"]

        class FakeFar:
            def show(self, img):
                pass

        call = WGF._make_call(orig_call, FakeFar())
        saved = self._patched(_compose=_compose_with_overlay,
                              _far_advice=lambda: None, _show_new=lambda: False)
        try:
            left = _make_frame(3)
            state = _state(seq=23, t_cap=5.0)
            req = {"pane": 1, "seq": 23, "panes": 2,
                   "panes_sig": WGF._panes_sig(state["panes"]), "t": time.time()}
            with open(WGF._CLICK, "w", encoding="utf-8") as fh:
                json.dump(req, fh)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ret = call(object(), left, state)
            self.assertEqual(ret, ([150, 200], False))
            self.assertFalse(Path(WGF._CLICK).exists())

            # 下一帧窗格重排/签名变了：即使只差一帧也拒绝，绝不点邻格
            state2 = _state(seq=24, t_cap=5.1, panes=[{"raw_quad": Q2}, {"raw_quad": Q1}])
            with open(WGF._CLICK, "w", encoding="utf-8") as fh:
                json.dump(req, fh)
            ret, out = None, io.StringIO()
            with contextlib.redirect_stdout(out):
                ret = call(object(), _make_frame(4), state2)
            self.assertEqual(ret, (None, False))
            self.assertFalse(Path(WGF._CLICK).exists())
            self.assertIn("请重看 B 窗口后重选", out.getvalue())

            # mouse click is still the main path and discards any pending numeric request
            state3 = _state(seq=25, t_cap=5.2)
            req3 = {"pane": 1, "seq": 25, "panes": 2,
                    "panes_sig": WGF._panes_sig(state3["panes"]), "t": time.time()}
            with open(WGF._CLICK, "w", encoding="utf-8") as fh:
                json.dump(req3, fh)
            reply["click"], reply["cancel"] = [33, 44], True
            with contextlib.redirect_stdout(io.StringIO()):
                ret = call(object(), _make_frame(5), state3)
            self.assertEqual(ret, ([33, 44], True))
            self.assertFalse(Path(WGF._CLICK).exists())
        finally:
            self._patched(**saved)

    def test_wrapper_still_serves_raw_when_compose_fails(self):
        def orig_call(display_self, left, state):
            return None, False

        class FakeFar:
            def show(self, img):
                pass

        def boom(*args, **kwargs):
            raise RuntimeError("compose failed")

        call = WGF._make_call(orig_call, FakeFar())
        saved = self._patched(_compose=boom, _far_advice=lambda: None,
                              _show_new=lambda: False)
        try:
            left = _make_frame(6)
            state = _state(seq=30, t_cap=9.0)
            with contextlib.redirect_stdout(io.StringIO()):
                ret = call(object(), left, state)
            self.assertEqual(ret, (None, False))
            raw, view, frame = WGF.SNAP.get_both()
            self.assertEqual(frame.seq, 30)
            self.assertLess(_mean_abs_diff(_decode(raw), left), 2.0)
            self.assertEqual(_decode(view).shape, (1080, 1920, 3))
        finally:
            self._patched(**saved)


if __name__ == "__main__":
    unittest.main()
