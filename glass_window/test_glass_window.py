# -*- coding: utf-8 -*-
"""test_glass_window.py —— 自测：四角几何/排序规则 + LSD 门控/hint 路径 + inspection.observe 契约（venv_yolo 下跑）。

    venv_yolo\\Scripts\\python.exe glass_window\\test_glass_window.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quad_extract as qx  # noqa: E402


def _load_plugin():
    spec = importlib.util.spec_from_file_location("_inspection_provider", str(HERE / "inspection.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def host_order_ok(q):
    q = np.asarray(q, float)
    e = np.roll(q, -1, axis=0) - q
    turns = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
    return (np.all(turns > 0) and q[0, 0] + q[3, 0] < q[1, 0] + q[2, 0]
            and q[0, 1] + q[1, 1] < q[2, 1] + q[3, 1])


def test_order():
    # 正对矩形（各种起点/方向）→ TL,TR,BR,BL
    base = [[100, 100], [300, 100], [300, 400], [100, 400]]
    for seq in (base, base[::-1], base[1:] + base[:1], (base[::-1])[2:] + (base[::-1])[:2]):
        q = qx.normalize_order(np.array(seq, float))
        assert host_order_ok(q), q
        assert np.allclose(q, base), q
    # 斜视梯形（上窄下宽、往右斜）
    trap = np.array([[210, 120], [340, 100], [400, 420], [150, 440]], float)
    for seq in (trap, trap[::-1], np.roll(trap, 1, axis=0), np.roll(trap[::-1], 2, axis=0)):
        q = qx.normalize_order(seq)
        assert host_order_ok(q), q
    print("  test_order PASS")


def test_valid():
    w, h = 960, 540
    ok = np.array([[100, 100], [300, 100], [300, 400], [100, 400]], float)
    assert qx.quad_valid(ok, w, h)
    # 太靠边
    assert not qx.quad_valid(ok - [95, 95], w, h)
    # 边太短
    assert not qx.quad_valid(np.array([[100, 100], [108, 100], [108, 400], [100, 400]], float), w, h)
    # 非凸（凹四边形）
    concave = np.array([[100, 100], [300, 100], [200, 200], [100, 400]], float)
    assert not qx.quad_valid(qx.normalize_order(concave), w, h)
    # 角序反了（顺时针）→ 不给过
    cw = np.array([[100, 100], [100, 400], [300, 400], [300, 100]], float)
    assert not qx.quad_valid(cw, w, h)
    print("  test_valid PASS")


def test_lsd_refit_gate():
    box = [100.0, 100.0, 200.0, 300.0]          # 20000 px²
    o = {"area": 5000.0, "box": [100.0, 100.0, 200.0, 300.0]}
    # 入口：候选 < 支持框×0.8 才放行
    ok, ba = qx.lsd_refit_gate(o, [box])
    assert ok and abs(ba - 20000.0) < 1e-6, (ok, ba)
    assert not qx.lsd_refit_gate({"area": 16000.0, "box": box}, [box])[0]   # =0.8×框 → 拒
    assert not qx.lsd_refit_gate(o, [])[0]
    assert not qx.lsd_refit_gate(o, None)[0]
    # 支持框取 bbox IoU 最大者
    ok2, ba2 = qx.lsd_refit_gate(o, [[500.0, 500.0, 600.0, 700.0], box])
    assert ok2 and abs(ba2 - 20000.0) < 1e-6
    # 出口：拟合结果须与支持框同尺度 0.9–1.6×
    assert not qx.lsd_refit_gate(o, [box], 16000.0)[0]                    # 0.8× → 拒
    assert qx.lsd_refit_gate(o, [box], 18000.0)[0]                        # 0.9× → 收
    assert qx.lsd_refit_gate(o, [box], 30000.0)[0]                        # 1.5× → 收
    assert not qx.lsd_refit_gate(o, [box], 34000.0)[0]                    # 1.7× → 拒
    # 零面积框不参与
    assert not qx.lsd_refit_gate({"area": 10.0, "box": box}, [[100.0, 100.0, 100.0, 300.0]])[0]
    print("  test_lsd_refit_gate PASS")


def test_lsd_box_to_quad():
    # 合成窗格：左/右/上用“向内暗”的极性；底部亮（合成图只测选边/求交，不代表真实场景）
    img = np.full((540, 960), 200, np.uint8)
    img[100:400, 300:460] = 30
    img[100:400, 440:460] = 200
    img[100:400, 460:620] = 30
    g = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    box = [300.0, 100.0, 460.0, 400.0]
    q = qx.lsd_box_to_quad(g, box, 960, 540)
    assert q is not None, q
    assert qx.quad_valid(q, 960, 540), q
    iou = qx.poly_iou(q, [[300, 100], [460, 100], [460, 400], [300, 400]])
    assert iou > 0.95, iou
    # 空白图找不到线 → None；非法框 → None
    assert qx.lsd_box_to_quad(np.full((540, 960), 128, np.float32), box, 960, 540) is None
    assert qx.lsd_box_to_quad(g, [300.0, 100.0, 300.0, 400.0], 960, 540) is None
    print("  test_lsd_box_to_quad PASS (iou=%.3f)" % iou)


def test_hint_supplement():
    mod = _load_plugin()
    img = np.full((540, 960), 200, np.uint8)
    img[100:400, 300:460] = 30
    img[100:400, 440:460] = 200
    img[100:400, 460:620] = 30
    g = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    box = [300.0, 100.0, 460.0, 400.0]
    # 正常：唯一 YOLO 框 + 实测边线 → 补出一个 source="hint_box" 候选
    hit = mod._hint_supplement(g, [box], [0.9], box, [], 960, 540)
    assert hit is not None and hit.get("source") == "hint_box", hit
    assert qx.poly_iou(hit["polygon"], [[300, 100], [460, 100], [460, 400], [300, 400]]) > 0.95
    # 已有完整同格候选 → 不重复补
    assert mod._hint_supplement(g, [box], [0.9], box,
                                [{"polygon": [[300, 100], [460, 100], [460, 400], [300, 400]]}],
                                960, 540) is None
    # 竞争（第二个 YOLO 框也像目标）→ 不补
    assert mod._hint_supplement(g, [box, [302.0, 100.0, 462.0, 400.0]], [0.9, 0.8], box, [], 960, 540) is None
    # 提示框与 YOLO 框匹配弱 → 不补（J2 seq40 类反例）
    assert mod._hint_supplement(g, [[360.0, 100.0, 520.0, 400.0]], [0.9], box, [], 960, 540) is None
    print("  test_hint_supplement PASS")


def test_observe_contract():
    mod = _load_plugin()
    mod.start(dict(v=1, task_id="t", attempt_id="a"))
    data_dir = HERE.parent / "eval" / "wlab" / "data" / "glass_daylight" / "extracted"
    img_path = data_dir / "balcony" / "soft-50-left.png"
    assert img_path.exists(), "dataset image missing: %s" % img_path
    img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (540, 960, 3)
    meta = dict(v=1, task_id="t", attempt_id="a", calib_id="c", seq=1, t_cap=1.0,
                size=[960, 540], view="left_rect", four_corners=True)
    items = mod.observe(img, meta)
    assert isinstance(items, list) and 0 < len(items) <= 32
    ids = set()
    for it in items:
        assert set(it) >= {"polygon", "boundary", "track_id", "score"}
        q = np.asarray(it["polygon"], float)
        assert q.shape == (4, 2) and np.isfinite(q).all()
        assert it["boundary"] == "frame_outer"
        assert 0.0 <= it["score"] <= 1.0
        assert qx.quad_valid(q, 960, 540), q
        assert host_order_ok(q)
        assert it["track_id"] not in ids, "duplicate track_id in one frame"
        ids.add(it["track_id"])
    # 同图重放：track_id 稳定
    meta2 = dict(meta, seq=2, t_cap=1.1)
    items2 = mod.observe(img, meta2)
    assert [it["track_id"] for it in items2] == [it["track_id"] for it in items]
    # 尺寸不符 → 抛错（不静默）
    try:
        mod.observe(img, dict(meta, size=[1920, 1080]))
        raise AssertionError("should raise on size mismatch")
    except ValueError:
        pass
    # 空白图：无候选 → []
    blank = np.full((540, 960, 3), 128, np.uint8)
    out = mod.observe(blank, dict(meta, seq=3, t_cap=2.0))
    assert out == [], out[:2]
    mod.cancel()
    print("  test_observe_contract PASS (items=%d)" % len(items))


if __name__ == "__main__":
    test_order()
    test_valid()
    test_lsd_refit_gate()
    test_lsd_box_to_quad()
    test_hint_supplement()
    test_observe_contract()
    print("ALL PASS")
