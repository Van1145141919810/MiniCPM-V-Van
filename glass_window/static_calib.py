# -*- coding: utf-8 -*-
"""旧静态（glass_daylight, truth=黑色压框外角）专用校准：可选后处理，默认不启用。

用法：环境变量 GLASS_STATIC_CALIB=1 → inspection.observe 对每个候选四边形应用本校正。
模型：11 维几何特征（面积对数、宽高比、hr/hl−1、wt/wb−1、质心、w/960、h/540、对角线比−1、角余弦 mean/std）
→ 标准化 → 二次多项式（78 维）→ 岭回归（λ=0.01）预测 8 个角点偏移 → 限幅 ±6 px → 加到预测四角。
训练：405 个 glass_daylight 静态匹配窗，真值=frame_outer 外角。按帧留一 CV：median 0.23 / p90 0.65 / P95 0.81 px。
**只适用于旧静态外框真值**；Unity 真值是玻璃中面，套用会变差（median 2.39→5.32）→ 默认关闭，勿对 Unity 启用。
"""
import json
import os

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CAL = None
_TRIED = False


def _load():
    global _CAL, _TRIED
    if _TRIED:
        return _CAL
    _TRIED = True
    try:
        d = json.load(open(os.path.join(_HERE, "calib_oldstatic.json"), encoding="utf-8"))
        _CAL = (np.asarray(d["mu"], float), np.asarray(d["sd"], float), np.asarray(d["W"], float), float(d.get("cap", 6.0)))
    except Exception:
        _CAL = None
    return _CAL


def _feat(p):
    p = np.asarray(p, float); c = p.mean(0)
    e = np.roll(p, -1, axis=0) - p; L = np.linalg.norm(e, axis=1); wt, hr, wb, hl = L
    area = abs(float(cv2.contourArea(p.astype(np.float32)))); w = .5 * (wt + wb); h = .5 * (hl + hr)
    d1 = np.linalg.norm(p[2] - p[0]); d2 = np.linalg.norm(p[3] - p[1])
    u = -e; v = np.roll(e, 1, axis=0)
    cosang = np.sum(u * v, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    return np.array([np.log(max(area, 1.)), h / max(w, 1e-6), hr / max(hl, 1e-6) - 1., wt / max(wb, 1e-6) - 1.,
                     (c[0] - 480) / 480, (c[1] - 270) / 270, w / 960, h / 540, d1 / max(d2, 1e-6) - 1., cosang.mean(), cosang.std()])


def apply(poly):
    """返回校正后的四角 ndarray（float 4x2）；模型缺失/输入异常时原样返回。"""
    cal = _load()
    if cal is None:
        return np.asarray(poly, float)
    try:
        mu, sd, W, cap = cal
        p = np.asarray(poly, float)
        if p.shape != (4, 2) or not np.isfinite(p).all():
            return p
        z = (_feat(p) - mu) / sd
        f = np.concatenate([[1.0], z, [z[i] * z[j] for i in range(len(z)) for j in range(i, len(z))]])
        off = np.clip(f @ W, -cap, cap).reshape(4, 2)
        return p + off
    except Exception:
        return np.asarray(poly, float)
