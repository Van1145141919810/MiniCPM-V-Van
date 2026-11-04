# -*- coding: utf-8 -*-
"""点击 → 飞行 的交互演示（不需要飞机、不需要模型）。

三层状态，防误点：

    ① 单击     → 预选（黄色虚线十字 / 黄框），只显示"将要飞多少"，**不发任何东西**
    ② 双击     → 锁定（变成红色实心 + 红框），进入待发状态
    ③ 回车     → 执行（演示里只播放"已发送"，真机时才接飞控）

    任何时候按 Esc / r → 取消锁定或预选

点哪里：

    · 点在**红点候选框**里   → 选中整个框（优先，因为那是真目标）
    · 点在**窗户提示框**里   → 选中整个窗户框
    · 点在空白处           → 就选那个像素（窗口框漏了也不影响）

性能：窗框和红点候选**每张图只算一次**并缓存，不随鼠标重算，
      否则一次性算 4096×3072 会把点击事件丢掉（之前就是这么翻车的）。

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

from mcpv import config as C                            # noqa: E402
from mcpv.aim import Aimer                              # noqa: E402
from mcpv.cv import find_candidates, imread_unicode     # noqa: E402
from mcpv.windows import find_windows                   # noqa: E402
from mcpv.scene import describe_target, describe_marker  # noqa: E402
from mcpv.report import make_record, save_record        # noqa: E402

MAX_W, MAX_H = 1400, 900
HIT_PAD = 8          # 命中容差（显示坐标，像素）


def fit(img):
    h, w = img.shape[:2]
    s = min(MAX_W / w, MAX_H / h, 1.0)
    return s


def hit_test(x, y, dot_boxes, win_boxes, pad=HIT_PAD):
    """返回 ('dot'|'win', box) 或 None。红点框优先。"""
    for kind, boxes in (("dot", dot_boxes), ("win", win_boxes)):
        for b in boxes:
            bx, by, bw, bh = b
            if bx - pad <= x <= bx + bw + pad and by - pad <= y <= by + bh + pad:
                return kind, b
    return None


class Demo:
    def __init__(self, files):
        self.files = files
        self.idx = 0
        self.show_win = True
        self.img = None
        self.s = 1.0
        self.aim = None
        self.win_boxes = []
        self.dot_boxes = []
        self.sel = None        # {"kind","rect","point","cmd","armed"}
        self.flash = ""

    # ---------- 载入 ----------
    def load(self):
        p = self.files[self.idx % len(self.files)]
        self.img = imread_unicode(p)
        h, w = self.img.shape[:2]
        self.s = fit(self.img)
        self.aim = Aimer.from_config(w, h)
        t0 = cv2.getTickCount()
        k = min(1.0, 2000.0 / w)                 # 缩小再算，省时间
        small = cv2.resize(self.img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1.0 else self.img
        self.win_boxes = [(int(x / k), int(y / k), int(bw / k), int(bh / k))
                          for (x, y, bw, bh) in find_windows(small)]
        # 界面用"贴身的框"，不要用给 VLM 的那个大裁剪框（否则会吞掉窗框）
        self.dot_boxes = []
        for c in find_candidates(self.img)[:C.MAX_CANDIDATES]:
            side = min(160, max(24, int(c.diameter_px * 1.6)))
            self.dot_boxes.append((int(c.cx - side / 2), int(c.cy - side / 2), side, side))
        ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000
        print(f"\n[{p.name}] {w}x{h}  窗框 {len(self.win_boxes)} 个，"
              f"红点候选 {len(self.dot_boxes)} 个（计算 {ms:.0f} ms）")
        self.sel = None

    # ---------- 选点 ----------
    def select(self, sx, sy):
        """sx,sy 是显示坐标。"""
        s = self.s
        u, v = sx / s, sy / s          # 显示坐标 → 原图坐标
        hit = hit_test(u, v, self.dot_boxes, self.win_boxes, pad=HIT_PAD / max(s, 1e-6))
        if hit:
            kind, (bx, by, bw, bh) = hit
            cu, cvv = bx + bw / 2.0, by + bh / 2.0
        else:
            kind, cu, cvv = "point", u, v
        cmd = self.aim.command(cu, cvv, step_m=C.CLICK_STEP_M)
        self.sel = {"kind": kind, "point": (cu, cvv), "cmd": cmd, "armed": False}
        print(f"  预选 {kind} @({cu:.0f},{cvv:.0f})  {cmd.describe()}")

    def arm(self):
        if self.sel:
            self.sel["armed"] = True
            self.flash = "已锁定：按 [回车] 发送，[Esc] 取消"
            print(f"  ★ 锁定 {self.sel['kind']}  → {self.sel['cmd'].describe()}")

    def fire(self):
        if not self.sel or not self.sel["armed"]:
            self.flash = "先双击锁定，再按回车"
            return
        cu, cvv = self.sel["point"]
        half = 200
        x0, y0 = max(0, int(cu - half)), max(0, int(cvv - half))
        x1 = min(self.img.shape[1], int(cu + half))
        y1 = min(self.img.shape[0], int(cvv + half))
        patch = self.img[y0:y1, x0:x1]
        patch = cv2.resize(patch if patch.size else self.img, (384, 384),
                           interpolation=cv2.INTER_LANCZOS4)
        try:
            if self.sel["kind"] == "dot":
                scene = describe_marker(patch)      # 红点：判是不是标记
            else:
                scene = describe_target(patch)      # 窗户/任意点：判是不是窗
        except Exception as e:
            scene = {"error": f"{type(e).__name__}: {e}"}
        sel = {k: v for k, v in self.sel.items() if k not in ("cmd", "armed")}
        h, w = self.img.shape[:2]
        rec = make_record(str(self.files[self.idx % len(self.files)]),
                          (w, h), sel, self.sel["cmd"], scene)
        path = save_record(rec)
        if self.sel["kind"] == "dot":
            verdict = {"A": "是标记", "B": "不是标记", "?": "没看懂"}.get(
                scene.get("marker"), scene.get("marker"))
            self.flash = f"已发送  红点判定={verdict}  → {path.name}"
        else:
            self.flash = (f"已发送  窗={scene.get('window_state')} "
                          f"反光={scene.get('glare')}  → {path.name}")
        print(f"  ▶ 发送: {self.sel['cmd'].to_dict()}")
        print(f"  ▶ 语义: {scene}")
        print(f"  ▶ 已存: {path}")

    # ---------- 绘制 ----------
    def render(self):
        s = self.s
        view = cv2.resize(self.img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

        if self.show_win:
            for (x, y, w, h) in self.win_boxes:
                cv2.rectangle(view, (int(x * s), int(y * s)),
                              (int((x + w) * s), int((y + h) * s)), (110, 190, 110), 1)

        for (x0, y0, x1, y1) in self.dot_boxes:
            cv2.rectangle(view, (int(x0 * s), int(y0 * s)),
                          (int(x1 * s), int(y1 * s)), (0, 210, 255), 2)

        if self.sel:
            cu, cvv = self.sel["point"]
            px, py = int(cu * s), int(cvv * s)
            armed = self.sel["armed"]
            color = (0, 0, 255) if armed else (0, 255, 255)
            if self.sel["kind"] != "point" and self.sel.get("rect"):
                pass
            cv2.drawMarker(view, (px, py), color,
                           cv2.MARKER_CROSS if not armed else cv2.MARKER_TILTED_CROSS,
                           34 if armed else 24, 3 if armed else 2)
            cv2.circle(view, (px, py), 26, color, 1)
            cv2.circle(view, (px, py), 44, color, 1)

        top = f"{self.sel['cmd'].describe() if self.sel else '点击选定目标（双击锁定）'}"
        if self.sel and self.sel["armed"]:
            top = "★ " + top
        cv2.rectangle(view, (0, 0), (view.shape[1], 36), (28, 28, 28), -1)
        cv2.putText(view, top, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                    (255, 255, 255), 2)

        foot = (f"[{self.files[self.idx % len(self.files)].name}] "
                f"{self.idx + 1}/{len(self.files)}  单击=预选  双击=锁定  "
                f"回车=发送  Esc=取消  n/p=切图  w=窗框  q=退出")
        cv2.putText(view, foot, (10, view.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        if self.flash:
            cv2.putText(view, self.flash, (10, view.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (60, 220, 255), 2)
        return view


def main():
    files = [Path(sys.argv[1])] if len(sys.argv) > 1 else sorted(
        f for f in C.SAMPLES_DIR.iterdir() if f.suffix.lower() == ".jpg")
    demo = Demo(files)
    demo.load()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            demo.select(x, y)
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            demo.arm()

    cv2.namedWindow("click-to-fly", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("click-to-fly", on_mouse)

    while True:
        cv2.imshow("click-to-fly", demo.render())
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        elif k in (13, 10):          # Enter
            demo.fire()
        elif k == 27:                # Esc
            demo.sel = None
        elif k == ord("r"):
            demo.sel = None
            demo.flash = ""
        elif k == ord("n"):
            demo.idx += 1
            demo.load()
        elif k == ord("p"):
            demo.idx -= 1
            demo.load()
        elif k == ord("w"):
            demo.show_win = not demo.show_win
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
