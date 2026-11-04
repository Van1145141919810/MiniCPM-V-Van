# -*- coding: utf-8 -*-
r"""MiniCPM-V 的"语义层"：判断这块区域是不是窗户、窗开着还是关着、反光强不强。

为什么要有这一层：
    CV 能给 bbox、能给像素数，但给不出"窗是开着的""玻璃反光很强"。
    这两类信息只有 VLM 能给，而它们恰好决定"这一步该不该继续靠近"。

踩过的坑（别改回去）：
    1. 第一版问法是「窗=开着/关着/看不清」，模型把选项原样抄回来
       （回答就是 "窗=关着/看不清"），根本没法解析。改成单字母 A/B/C/D 才稳。
    2. 不先问"这里是不是窗户"的话，对着白纸上的红点它会硬答"开着"。
       所以先过一道 Q_KIND 门槛。

代价：裁剪图 384×384（约 250 token），热态一次 0.8~1.3 s；
      窗户问 3 次（约 2.5 s），非窗户问 2 次（约 1.8 s）。
"""

import numpy as np

from .vlm import ask_crop

Q_KIND = "画面正中心主要是一扇窗户吗？只回答一个字母：A（是窗户）或 B（其他东西）。"
Q_OPEN = "画面正中心那个窗户是开着的吗？只回答一个字母：A（开着）或 B（关着）。"
Q_GLARE = "这块玻璃上有明显的反光（刺眼的白光）吗？只回答一个字母：C（有）或 D（没有）。"
Q_NOTE = "用一句话（不超过20字）描述画面正中心的东西。"


def _letter(text: str, allowed: str):
    t = (text or "").strip().upper()
    for ch in t[:6]:
        if ch in allowed:
            return ch
    return None


def describe_target(crop_bgr: np.ndarray, want_note: bool = False) -> dict:
    """返回 {is_window, window_state, glare, note, raw, elapsed_s}。"""
    a0, dt0 = ask_crop(crop_bgr, Q_KIND)
    is_win = _letter(a0, "AB") == "A"

    if is_win:
        a1, dt1 = ask_crop(crop_bgr, Q_OPEN)
        state = {"A": "开着", "B": "关着"}.get(_letter(a1, "AB"), "unknown")
    else:
        a1, dt1 = "skip", 0.0
        state = "n/a"

    a2, dt2 = ask_crop(crop_bgr, Q_GLARE)
    glare = {"C": "有", "D": "没有"}.get(_letter(a2, "CD"), "unknown")

    note = ""
    if want_note:
        note, _ = ask_crop(crop_bgr, Q_NOTE)
        note = note.strip().splitlines()[0][:40] if note else ""

    return {
        "is_window": is_win,
        "window_state": state,
        "glare": glare,
        "note": note,
        "raw": f"窗户={a0[:8]} / 开合={a1[:10]} / 反光={a2[:10]}",
        "elapsed_s": round(dt0 + dt1 + dt2, 1),
    }


def describe_marker(crop_bgr: np.ndarray) -> dict:
    """红点专用：这块区域中心的红物体，是标记还是别的红东西。

    和 describe_target 分开，因为问题完全不同：
    窗户问“开没开”，红点问“是不是标记”。
    """
    from . import config as C
    from .vlm import parse_verdict

    ans, dt = ask_crop(crop_bgr, C.VLM_PROMPT)
    return {
        "marker": parse_verdict(ans),      # A=标记 / B=其他 / ?=没看懂
        "raw": ans[:60],
        "elapsed_s": round(dt, 1),
    }
