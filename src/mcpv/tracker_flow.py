# -*- coding: utf-8 -*-
"""tracker_flow.py —— 检测断掉时的"视觉桥接"（特征点 / 模板匹配）。

为什么需要（2026-12-06 实测）
    v2 尾段帧 1040~1063 即使 conf=0.05 也**完全没有框**。Kalman 只能预测
    运动学，但无人机在加速/转弯时线性外推会跑偏 → 需要一个不依赖检测器的
    "目标在哪"观测。两类经典做法：
      1. 特征点匹配（ORB + 相似变换 RANSAC）—— 窗户/立面是刚性纹理，
         尺度变化也能通过特征匹配估计出来（SIFT/ORB 尺度不变）
      2. 多尺度模板匹配（NCC）—— 简单、稳、对刚性窗户有效，但只在小尺度变化时好用

接口
    b = FeatureBridge(frame, box)        # 用一帧 + 框建立参考
    r = b.step(frame)                    # 返回 (box, info) 或 (None, info)
    info: {"inliers":12, "score":0.34, "scale":1.08}
"""
from __future__ import annotations

import cv2
import numpy as np


class FeatureBridge(object):
    def __init__(self, frame, box, n_features=500, min_inliers=12,
                 max_scale=1.8, refresh_every=1):
        self.n_features = int(n_features)
        self.min_inliers = int(min_inliers)
        self.max_scale = float(max_scale)
        self.orb = cv2.ORB_create(nfeatures=self.n_features, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.box = np.array(box, dtype=np.float64)
        self.box0 = np.array(box, dtype=np.float64)   # 建参考时的框（rebase 时更新）
        self.ref = None
        self.ref_kp = None
        self.ref_des = None
        self.fail = 0
        self._set_ref(frame, self.box)

    # ---------- 内部 ----------
    @staticmethod
    def _gray(frame):
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _roi(self, box, pad=0.5):
        h, w = self._gray_shape
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        pw = (x2 - x1) * pad
        ph = (y2 - y1) * pad
        return (max(0, int(x1 - pw)), max(0, int(y1 - ph)),
                min(w - 1, int(x2 + pw)), min(h - 1, int(y2 + ph)))

    def _set_ref(self, frame, box):
        g = self._gray(frame)
        self._gray_shape = g.shape
        x1, y1, x2, y2 = self._roi(box)
        if x2 - x1 < 8 or y2 - y1 < 8:
            self.ref = None
            return
        patch = g[y1:y2, x1:x2]
        kp, des = self.orb.detectAndCompute(patch, None)
        if des is None or len(kp) < self.min_inliers:
            self.ref = None
            return
        self.ref = (patch, (x1, y1))
        for k in kp:
            k.pt = (k.pt[0] + x1, k.pt[1] + y1)
        self.ref_kp, self.ref_des = kp, des

    # ---------- 对外 ----------
    def step(self, frame):
        g = self._gray(frame)
        info = {"inliers": 0, "score": 0.0, "scale": 1.0}
        if self.ref is None or self.ref_des is None:
            return None, info
        x1, y1, x2, y2 = self._roi(self.box, pad=1.2)
        roi = g[y1:y2, x1:x2]
        if roi.size == 0:
            return None, info
        kp, des = self.orb.detectAndCompute(roi, None)
        if des is None or len(kp) < 4:
            return None, info
        matches = self.matcher.match(self.ref_des, des)
        if len(matches) < 4:
            return None, info
        matches = sorted(matches, key=lambda m: m.distance)[:200]
        src = np.float32([[self.ref_kp[m.queryIdx].pt[0], self.ref_kp[m.queryIdx].pt[1]]
                          for m in matches])
        dst = np.float32([[kp[m.trainIdx].pt[0] + x1, kp[m.trainIdx].pt[1] + y1]
                          for m in matches])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0,
                                             maxIters=2000, confidence=0.995)
        if M is None:
            self.fail += 1
            return None, info
        inliers = int(inl.sum()) if inl is not None else 0
        info["inliers"] = inliers
        if inliers < self.min_inliers:
            self.fail += 1
            return None, info
        s = float(np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2))
        info["scale"] = s
        if s < 1.0 / self.max_scale or s > self.max_scale:
            self.fail += 1
            return None, info
        # M 是"参考帧坐标 → 当前帧坐标"的变换；把**建参考时的框**变换过来（不链式累乘，少漂）
        pts = np.float32([[self.box0[0], self.box0[1]],
                          [self.box0[2], self.box0[1]],
                          [self.box0[2], self.box0[3]],
                          [self.box0[0], self.box0[3]]])
        new = cv2.transform(pts.reshape(-1, 1, 2), M).reshape(-1, 2)
        box = np.array([new[:, 0].min(), new[:, 1].min(),
                        new[:, 0].max(), new[:, 1].max()], dtype=np.float64)
        # 合理性：框不能跑出画面、不能突然缩小
        h, w = g.shape
        box[0] = max(0, box[0]); box[1] = max(0, box[1])
        box[2] = min(w - 1, box[2]); box[3] = min(h - 1, box[3])
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            self.fail += 1
            return None, info
        info["score"] = inliers / max(1.0, len(matches))
        self.fail = 0
        return box, info

    # 初始化累计变换
    _ref_to_cur = None

    def rebase(self, frame, box):
        """检测恢复后，用检测框重新建立参考（消除累计漂移）。"""
        self.box = np.array(box, dtype=np.float64)
        self.box0 = np.array(box, dtype=np.float64)
        self._set_ref(frame, box)


class TemplateBridge(object):
    """多尺度模板匹配（NCC）。只适合小尺度变化，作为特征匹配的后备。"""

    def __init__(self, frame, box, scales=(0.85, 0.92, 1.0, 1.08, 1.18)):
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.box = np.array(box, dtype=np.float64)
        self.scales = scales
        self.tpl = None
        self._set_ref(g, box)

    def _set_ref(self, g, box):
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(g.shape[1], x2); y2 = min(g.shape[0], y2)
        if x2 - x1 < 10 or y2 - y1 < 10:
            self.tpl = None
            return
        self.tpl = g[y1:y2, x1:x2].copy()

    def step(self, frame, search_pad=0.6):
        info = {"score": 0.0, "scale": 1.0}
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.tpl is None:
            return None, info
        x1, y1, x2, y2 = [float(v) for v in self.box]
        tw, th = x2 - x1, y2 - y1
        px = int(round(tw * search_pad)); py = int(round(th * search_pad))
        sx1 = max(0, int(x1 - px)); sy1 = max(0, int(y1 - py))
        sx2 = min(g.shape[1], int(x2 + px)); sy2 = min(g.shape[0], int(y2 + py))
        roi = g[sy1:sy2, sx1:sx2]
        if roi.size == 0:
            return None, info
        best, bsc, bsz = -1.0, 1.0, None
        for s in self.scales:
            nw, nh = int(round(tw * s)), int(round(th * s))
            if nw >= roi.shape[1] or nh >= roi.shape[0] or nw < 8:
                continue
            tpl = cv2.resize(self.tpl, (nw, nh))
            r = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > best:
                best, bsc, bsz = mx, s, (loc, nw, nh)
        if best < 0.35:
            return None, info
        (lx, ly), nw, nh = bsz
        info["score"], info["scale"] = best, bsc
        return np.array([sx1 + lx, sy1 + ly, sx1 + lx + nw, sy1 + ly + nh], dtype=np.float64), info

    def rebase(self, frame, box):
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.box = np.array(box, dtype=np.float64)
        self._set_ref(g, box)
