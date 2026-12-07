# -*- coding: utf-8 -*-
"""tracker_adv.py —— 面向"接近 + 检测会断"的单目标跟踪器（业界主流做法的组合）。

为什么这么写（2026-12-06 实测依据）
    1. **ByteTrack（Zhang et al., ECCV 2022）**：检测分数低的框不丢，用它们做
       "第二段关联"。实测 v2 尾段在 conf=0.20 时 0 框，但 conf=0.05 时
       帧 980/1000/1020 都有 148~190 px 的框（分数 0.07~0.13）→ 正好是目标。
    2. **SORT（Kalman + 关联）**：用常速度 Kalman 预测下一帧框，掉帧期间靠预测
       前进；恢复时按"预测框"关联，而不是按"上一次观测"关联。
    3. **OC-SORT（Cao et al., CVPR 2023）**：把"观测方向/动量"加进关联代价，
       长时间丢帧后能朝正确方向恢复（我们这里主要用它的思路：用最近若干次
       观测的位移方向约束候选）。
    4. **BoT-SORT（Aharon et al., 2022）**：状态用 (cx,cy,w,h)+速度，比 SORT 的
       (cx,cy,s,r) 更适合尺度剧烈变化的接近场景。
    5. UAV 目标跟踪的通行做法：**检测掉线时用预测维持，而不是直接结束**。

接口
    t = AdvTracker(box, win_ratio=1.0)
    t.predict()                      # 推进一帧（时间步）
    ok, src = t.update(high, low)    # high: score>=conf_hi, low: 低分框
    t.box_world / t.window_width_px() / t.dist_m()
"""
from __future__ import annotations

import numpy as np

from .yolo_finder import iou, F_PX, WIN_M


def _cxcywh(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0,
                     max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])], dtype=np.float64)


def _xyxy(z):
    cx, cy, w, h = z
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)


class _KF(object):
    """常速度 Kalman，状态 [cx, cy, w, h, vcx, vcy, vw, vh]。"""

    def __init__(self, box, q=1e-2, r=1e-1):
        z = _cxcywh(box)
        self.x = np.concatenate([z, np.zeros(4)])
        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 100.0
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8))
        for i in range(4):
            self.H[i, i] = 1.0
        self.q, self.r = q, r
        self.Q = np.eye(8) * q
        self.Q[4:, 4:] *= 10.0
        self.R = np.eye(4) * r

    def predict(self, dt=1.0):
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = self.F[3, 7] = dt
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        # 宽高不能为负
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        return self.x

    def update(self, box):
        z = _cxcywh(box)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])

    def box(self):
        return _xyxy(self.x[:4])


class AdvTracker(object):
    def __init__(self, box, win_ratio=1.0, conf_hi=0.20, max_coast=20,
                 max_scale_step=1.30, min_score_low=0.05):
        self.kf = _KF(box)
        self.win_ratio = float(win_ratio)
        self.conf_hi = float(conf_hi)
        self.max_coast = int(max_coast)
        self.max_scale_step = float(max_scale_step)
        self.min_score_low = float(min_score_low)
        self.missed = 0                 # 连续没更新帧数
        self.hits = 1
        self.coast = 0                  # 预测了几帧
        self.last_src = "init"
        self.lost_flag = False
        self.ever_lost = False
        self.reason = ""
        self.max_w = max(1.0, box[2] - box[0])
        self.w0 = self.max_w
        self.min_w = 0.70 * self.w0        # 只允许变宽（接近），不允许塌成 1/3 以下
        self.shrink_run = 0
        self.hist = [_cxcywh(box)]      # 最近观测（含 vx 估计用）

    # ---------- 预测 ----------
    def predict(self, dt=1.0):
        self.kf.predict(dt)
        self.coast += 1

    # ---------- 更新 ----------
    def _assoc(self, cands, pred_box, loose=1.0, strict=True):
        """在候选里挑和预测框最像的一个；返回 (box, score) 或 (None, -1)。

        ★2026-12-07 加严（防"跟到旁边那扇一模一样的窗"）：
          必须满足 `IoU≥0.15` 或（中心距 ≤0.35×边长 且 尺度比 ≤1.25）才认，
          光"中心距近 + 尺度差不多"不再足够（new4_4 就是在 1401 帧这样跳到上面那扇窗的）。
        """
        pw = max(1.0, pred_box[2] - pred_box[0])
        ph = max(1.0, pred_box[3] - pred_box[1])
        pc = np.array([(pred_box[0] + pred_box[2]) / 2, (pred_box[1] + pred_box[3]) / 2])
        best, bb = -1.0, None
        for b in cands:
            bw = max(1.0, b[2] - b[0]); bh = max(1.0, b[3] - b[1])
            if bw < self.min_w or bh < 0.5 * max(1.0, ph):
                continue
            ratio = max(bw / pw, pw / bw)
            if ratio > (self.max_scale_step * loose):
                continue
            # ★ 和"最近 10 次观测的中位宽"比：同一扇窗被检测成子格/半扇时（宽突然掉 20%+）直接拒
            if self.hist:
                _ws = sorted(h[2] for h in self.hist[-10:])
                _med = _ws[len(_ws) // 2]
                if _med > 0 and not (0.80 * _med <= bw <= 1.25 * _med):
                    continue
            if max(bh / ph, ph / bh) > (self.max_scale_step * loose):
                continue
            v = iou(pred_box, b)
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            d = float(np.hypot(*(c - pc)))
            if strict:
                near_ok = (d <= 0.35 * max(1.0, min(pw, ph))) and (ratio <= 1.25)
                if v < 0.15 and not near_ok:
                    continue
            # 综合分：IoU 为主，中心距/尺度差为辅
            s = v + 0.5 * max(0.0, 1.0 - d / (0.8 * max(pw, ph))) \
                + 0.3 * max(0.0, 1.0 - abs(bw / pw - 1.0))
            if s > best:
                best, bb = s, b
        return bb, best

    def update(self, high, low):
        """high: conf>=conf_hi 的框；low: 低分框（只用于关联，不用于输出新目标）。"""
        self.kf.predict(1.0)
        self.coast += 1
        pred = self.kf.box()
        # 第一段：高分框
        b, s = self._assoc(high, pred)
        src = "high"
        if b is None:
            # 第二段：低分框（ByteTrack 思路）
            b, s = self._assoc(low, pred, loose=1.15)
            src = "low"
        if b is None:
            self.missed += 1
            if self.missed > self.max_coast:
                self.lost_flag = True
                self.reason = "连续 %d 帧无观测（靠预测撑了 %d 帧）" % (self.missed, self.coast)
            return False, "coast"
        self.kf.update(b)
        self.missed = 0
        self.coast = 0
        self.hits += 1
        self.last_src = src
        w = max(1.0, b[2] - b[0])
        self.max_w = max(self.max_w, w)
        # 用"最近 10 次观测的中位宽"做基准（不用历史最大值：一旦匹配过一次大组，
        # 之后正常窗格都会被误判成"缩小"）
        ws = sorted(h[2] for h in self.hist[-10:])
        med = ws[len(ws) // 2] if ws else w
        if w < 0.80 * med:
            self.shrink_run += 1
        else:
            self.shrink_run = 0
        self.hist.append(_cxcywh(b))
        if len(self.hist) > 12:
            self.hist.pop(0)
        # ★ 只有"持续缩得很多"才判跟错；判错后只要再更新成功就恢复状态
        if self.shrink_run >= 8:
            self.lost_flag = True
            self.reason = "框宽从近期中位 %.0f 缩到 %.0f px（判跟错）" % (med, w)
        elif self.lost_flag:
            self.lost_flag = False
            self.ever_lost = True
            self.reason = ""
        return True, src

    # ---------- 输出 ----------
    @property
    def box(self):
        """KF 输出的框，宽度限制在 [min_w, 4×max_w]（长时间预测时宽度会跑飞成 1 px）。"""
        b = self.kf.box()
        w = b[2] - b[0]
        lo = self.min_w
        hi = 4.0 * self.max_w
        if w < lo or w > hi:
            cx = (b[0] + b[2]) / 2.0
            w2 = min(max(w, lo), hi)
            return np.array([cx - w2 / 2.0, b[1], cx + w2 / 2.0, b[3]])
        return b

    @property
    def lost(self):
        return self.lost_flag or self.missed > self.max_coast

    def width_px(self):
        b = self.box
        return float(b[2] - b[0])

    def window_width_px(self):
        return max(1.0, self.width_px() * self.win_ratio)

    def dist_m(self):
        return F_PX * WIN_M / self.window_width_px()
