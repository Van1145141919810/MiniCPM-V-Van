# -*- coding: utf-8 -*-
"""2026-12-28 回归：同形邻窗/短缺失/长全空/记忆持久/稳定化复查（文豪反馈 1、2、3）。

运行: venv_yolo\\Scripts\\python.exe glass_window\\test_tracking_memory.py
"""
import os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inspection as ins

qx = ins.qx
H, W = 540, 960


def rect(x0, y0, x1, y1):
    return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]


def cand(poly, score=0.5):
    bb = qx.quad_bbox(poly)
    return dict(polygon=poly, box=bb, area=float(cv2.contourArea(np.asarray(poly, np.float32))), score=score)


def test_pos_gate_rejects_far_same_shape():
    prev = rect(406, 158, 556, 398)                 # A（约 150×240）
    near = rect(403, 158, 553, 398)                 # 平移 3 px：同格
    far = rect(606, 158, 756, 398)                  # 远处同形窗 B（平移 200 px）
    assert ins._pos_scale_ok(near, prev) is True
    assert ins._pos_scale_ok(far, prev) is False
    big = rect(406 - 50, 158 - 60, 556 + 50, 398 + 60)   # 尺度明显不同
    assert ins._pos_scale_ok(big, prev) is False
    print("  test_pos_gate_rejects_far_same_shape PASS")


def test_rescue_ignores_far_neighbor_and_picks_near():
    prev = rect(406, 158, 556, 398)
    nearA = rect(403, 158, 553, 398)                # 与 prev 形状残差 ~3
    farB = rect(606, 158, 756, 398)                 # 完全同形（残差 0），但太远
    orig = qx.relaxed_quads
    try:
        # 只有远处 B：应救不到（不能把 B 当 A）
        qx.relaxed_quads = lambda *a, **k: [cand(farB, 0.9)]
        ins._expire_tracks(0)
        r = ins._rescue_selected(np.zeros((H, W, 3), np.uint8), [], [], prev, [], hint_box=None)
        assert r is None, "far same-shape neighbour must not be rescued as selected"
        # A(near) + B(far)：应选 A
        qx.relaxed_quads = lambda *a, **k: [cand(farB, 0.9), cand(nearA, 0.4)]
        r = ins._rescue_selected(np.zeros((H, W, 3), np.uint8), [], [], prev, [], hint_box=None)
        assert r is not None and np.allclose(r["polygon"], nearA, atol=1.0), "must pick near A not far B"
        # hint_box 指向 B 远处：nearA 也被 hint 排除 → None（提示只缩小搜索区）
        r = ins._rescue_selected(np.zeros((H, W, 3), np.uint8), [], [], prev, [], hint_box=[600, 150, 760, 400])
        assert r is None
    finally:
        qx.relaxed_quads = orig
    print("  test_rescue_ignores_far_neighbor_and_picks_near PASS")


def test_expire_and_frames_advance_on_empty_exposures():
    ins._reset_tracks()
    poly = rect(406, 158, 556, 398)
    ins._state["tracks"]["W002"] = {"box": qx.quad_bbox(poly), "seen": 0}
    ins._state["last_poly"]["W002"] = poly
    orig_det = ins.detect_boxes
    try:
        ins.detect_boxes = lambda img: ([], [])
        img = np.zeros((H, W, 3), np.uint8)
        meta = dict(size=[W, H], seq=1, t_cap=1.0)
        n = 0
        while "W002" in ins._state["tracks"] and n < 80:
            sel = "W002" if n == 0 else None
            ins.observe(img, dict(meta, selected_track_id=sel)); n += 1
        assert "W002" not in ins._state["tracks"] and "W002" not in ins._state["last_poly"], "track must age out on empty frames"
        assert n <= ins.TRACK_KEEP_FRAMES + 3, "aging took too many exposures: %d" % n
        assert ins._state["frames"] == n, "frames counter must advance every exposure"
    finally:
        ins.detect_boxes = orig_det
    print("  test_expire_and_frames_advance_on_empty_exposures PASS (expired after %d empty exposures)" % n)


def test_commit_only_updates_present_tracks():
    ins._reset_tracks()
    a = rect(406, 158, 556, 398); b = rect(100, 100, 250, 300)
    ins._state["tracks"] = {"W002": {"box": qx.quad_bbox(a), "seen": 1}, "W001": {"box": qx.quad_bbox(b), "seen": 1}}
    ins._state["last_poly"] = {"W002": a, "W001": b}
    a2 = rect(400, 158, 550, 398)
    ins._commit_tracks([dict(polygon=a2, box=qx.quad_bbox(a2))], ["W002"], 2)
    assert ins._state["last_poly"]["W001"] == b, "other track's shape memory must persist"
    assert np.allclose(ins._state["last_poly"]["W002"], a2)
    # 过期前保留，过期后连记忆一起删
    ins._expire_tracks(1 + ins.TRACK_KEEP_FRAMES)
    assert "W001" in ins._state["tracks"] and "W002" in ins._state["tracks"]
    ins._expire_tracks(2 + ins.TRACK_KEEP_FRAMES)
    assert "W001" not in ins._state["tracks"] and "W001" not in ins._state["last_poly"]
    print("  test_commit_only_updates_present_tracks PASS")


def test_validate_stabilized_requires_yolo_support():
    poly = rect(406, 158, 556, 398)
    assert ins._validate_stabilized(poly, [], [], [], W, H) is None, "no YOLO box → reject"
    box = qx.quad_bbox(poly)
    r = ins._validate_stabilized(poly, [box], [0.77], [], W, H)
    assert r is not None and abs(r[1] - 0.77) < 1e-9
    # 合并多格：替换后的候选内部含两个更小候选中心 → reject
    small1 = dict(box=[415, 180, 515, 330]); small2 = dict(box=[500, 200, 550, 300])
    assert ins._validate_stabilized(poly, [box], [0.77], [small1, small2], W, H) is None
    print("  test_validate_stabilized_requires_yolo_support PASS")


if __name__ == "__main__":
    ins._reset_tracks()
    for f in (test_pos_gate_rejects_far_same_shape, test_rescue_ignores_far_neighbor_and_picks_near,
              test_expire_and_frames_advance_on_empty_exposures, test_commit_only_updates_present_tracks,
              test_validate_stabilized_requires_yolo_support):
        f()
    print("ALL PASS")
