# -*- coding: utf-8 -*-
"""bench_marker_distance2.py —— 50 m 处窗户上的红点能不能识别（真实模拟版）

═══════════════════════════════════════════════════════════════════
上一版错在哪
───────────────────────────────────────────────────────────────────
上一版把整张图缩小来"模拟远距离"，结果 50 m 时整帧只剩 28x21 像素，
等于把整栋楼也一起缩没了。现实中 50 m 时整帧仍是 1920x1080，
只是**红点本身只有几个像素**。

═══════════════════════════════════════════════════════════════════
正确做法
───────────────────────────────────────────────────────────────────
拿一张 1920x1080 的真实立面图当背景，按物理公式在指定位置画一个
正确直径的红圆，再走真实链路（JPEG 压缩）测试：

    直径 d = f × 0.15 / D      f = 1566 px

  D=10 m → 23.5 px
  D=30 m →  7.8 px
  D=50 m →  4.7 px    ← 师兄问的距离
  D=80 m →  2.9 px

对每一档，分别测：
  A. 颜色检测（find_candidates）
  B. VLM（裁 384x384 送模型问"中心有没有红色圆点"）

用法：python eval/bench_marker_distance2.py
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcpv.cv import imread_unicode, find_candidates      # noqa: E402
from mcpv import config as C                            # noqa: E402

F = float(C._K1[0])
REAL = float(C.MARKER_REAL_M)
DIST = [5, 10, 20, 30, 50, 80]
W, H = 1920, 1080
CX, CY = 960, 540
MODEL = "openbmb/minicpm-v4.7:1b"


def red_count(bgr):
    """数一下红色像素（比 find_candidates 更基础，用来判"有没有痕迹"）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 80, 50), (12, 255, 255))
    m2 = cv2.inRange(hsv, (168, 80, 50), (180, 255, 255))
    return int(cv2.bitwise_or(m1, m2).sum() / 255)


def ask_vlm(crop, prompt):
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    body = json.dumps({"model": MODEL, "prompt": prompt,
                       "images": [base64.b64encode(buf.tobytes()).decode()],
                       "stream": False, "think": False, "keep_alive": "30m",
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read()).get("response", "").strip()


def main():
    bg_src = ROOT / "data" / "samples" / "win05.jpg"
    bg = imread_unicode(bg_src)
    if bg is None:
        raise SystemExit("读不到背景图")
    bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_AREA)
    # 稍微压暗，模拟玻璃；红色更接近真实标记
    bg = (bg.astype(np.float32) * 0.75).clip(0, 255).astype(np.uint8)

    print(f"背景 {bg_src.name}  画布 {W}x{H}")
    print(f"红圆实际直径 {REAL*100:.0f} cm，焦距 {F:.0f} px")
    print()
    print(f"{'距离':<6}{'理论直径':<10}{'红像素':<9}{'CV候选':<8}{'VLM怎么说'}")
    print("-" * 78)

    P = ("只看画面正中心。那里有没有一个红色圆点？"
         "只回答一个字母：A=有，B=没有。")

    for D in DIST:
        d = F * REAL / D
        canvas = bg.copy()
        r = max(1, int(round(d / 2)))
        cv2.circle(canvas, (CX, CY), r, (30, 30, 205), -1, lineType=cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        canvas = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        nred = red_count(canvas)
        try:
            cands = find_candidates(canvas)
            ncand = len(cands)
            found = any(abs(c.x + c.w / 2 - CX) < 40 and abs(c.y + c.h / 2 - CY) < 40
                        for c in cands)
        except Exception as e:
            ncand = f"异常:{type(e).__name__}"
            found = False

        # 裁 384 给 VLM（中心就是红点位置）
        half = 192
        crop = canvas[max(0, CY - half):CY + half, max(0, CX - half):CX + half]
        crop = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_AREA)
        ans = ask_vlm(crop, P)
        letter = next((c for c in ans.upper() if c in "AB"), "?")

        print(f"{D:<6}{d:<10.1f}{nred:<9}{str(ncand)+('✓' if found else '✗'):<8}"
              f"{letter}  ({ans[:18]})")
        out = ROOT / "eval" / "demo_out" / f"marker_{D}m.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), crop)

    print("\n红点是按物理尺寸严格算出来的；每档的 384x384 裁图存在 eval/demo_out/marker_*m.jpg")


if __name__ == "__main__":
    main()
