# -*- coding: utf-8 -*-
"""点击 → 飞行 的交互演示（不需要飞机、不需要模型）。

画面里：
    · 黄色框 = 红点候选（CV 出的，误报没关系，不点它就行）
    · 淡绿框 = 窗户提示（纯装饰，漏了也能点）
    · 鼠标左键点任意位置 = 选中那个点
    · 屏幕上会画出准星 + 箭头，控制台打印"前/左/上 各多少米"

按键：
    n / p   下一张 / 上一张
    w       开关窗户提示框
    r       清除当前点击
    q       退出

用法：
    python scripts/demo_click.py
    python scripts/demo_click.py data/samples/win06.jpg
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcpv import config as C                      # noqa: E402
from mcpv.aim import Aimer                        # noqa: E402
from mcpv.cv import find_candidates, imread_unicode   # noqa: E402
from mcpv.windows import find_windows             # noqa: E402

MAX_W, MAX_H = 1400, 900


def fit(img):
    h, w = img.shape[:2]
    s = min(MAX_W / w, MAX_H / h, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s


def main():
    files = [Path(sys.argv[1])] if len(sys.argv) > 1 else sorted(
        f for f in C.SAMPLES_DIR.iterdir() if f.suffix.lower() == ".jpg")
    idx = 0
    show_win = True
    click = None
    state = {"img": None, "scale": 1.0, "aim": None, "cmd": None}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or state["img"] is None:
            return
        s = state["scale"]
        u, v = x / s, y / s          # 还原到原图坐标
        cmd = state["aim"].command(u, v, step_m=C.CLICK_STEP_M)
        state["click_raw"] = (int(u), int(v))
        state["cmd"] = cmd
        state["click_px"] = (x, y)
        print(f"\n点击 原图({u:.0f},{v:.0f}) → {cmd.describe()}")
        print(f"  JSON: {cmd.to_dict()}")

    cv2.namedWindow("click-to-fly", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("click-to-fly", on_mouse)

    while True:
        p = files[idx % len(files)]
        img = imread_unicode(p)
        aim = Aimer.from_config(img.shape[1], img.shape[0])
        state.update(img=img, scale=1.0, aim=aim,
                     click_raw=state.get("click_raw"), cmd=state.get("cmd"))

        view, s = fit(img)
        state["scale"] = s
        scale_back = 1.0 / s

        if show_win:
            for (x, y, w, h) in find_windows(img):
                cv2.rectangle(view, (int(x * s), int(y * s)),
                              (int((x + w) * s), int((y + h) * s)),
                              (120, 200, 120), 1)

        for c in find_candidates(img)[:C.MAX_CANDIDATES]:
            x0, y0, x1, y1 = [int(v * s) for v in c.bbox_px]
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 220, 255), 2)
            cv2.putText(view, f"cd{c.cdiff:+.2f}", (x0, max(12, y0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

        raw = state.get("click_raw")
        if raw is not None and state.get("cmd") is not None:
            cu, cv_ = int(raw[0] * s), int(raw[1] * s)
            hu, hv = aim.project_hint(raw[0], raw[1], C.CLICK_STEP_M)
            cv2.drawMarker(view, (cu, cv_), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
            cv2.arrowedLine(view, (cu, cv_), (int(hu * s), int(hv * s)),
                            (0, 0, 255), 2, tipLength=0.25)
            txt = state["cmd"].describe()
            cv2.rectangle(view, (0, 0), (view.shape[1], 34), (30, 30, 30), -1)
            cv2.putText(view, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)

        foot = f"[{p.name}]  {idx+1}/{len(files)}   n/p 切换  w 窗框  r 清除  q 退出"
        cv2.putText(view, foot, (10, view.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("click-to-fly", view)

        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k == ord("n"):
            idx += 1
            state["click_raw"], state["cmd"] = None, None
        if k == ord("p"):
            idx -= 1
            state["click_raw"], state["cmd"] = None, None
        if k == ord("w"):
            show_win = not show_win
        if k == ord("r"):
            state["click_raw"], state["cmd"] = None, None

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
