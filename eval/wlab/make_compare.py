# -*- coding: utf-8 -*-
"""make_compare.py —— 把 old / new 两段标注视频拼成左右同屏对比。

两段视频帧数/尺寸必须一致（annotate_video.py 对同一源视频输出的就是这样）。
输出：左边老方法、右边新方法，顶部各加一条标题条。

用法
  python eval\\wlab\\make_compare.py --old out\\video\\v1_old.mp4 --new out\\video\\v1_new.mp4 ^
                                     --out out\\video\\v1_compare.mp4 --width 960
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def open_cap(p):
    c = cv2.VideoCapture(str(p))
    if not c.isOpened():
        raise SystemExit("打不开 %s" % p)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960, help="每边宽度（0=原始）")
    a = ap.parse_args()

    co, cn = open_cap(a.old), open_cap(a.new)
    fps = co.get(cv2.CAP_PROP_FPS) or 10
    n = min(int(co.get(cv2.CAP_PROP_FRAME_COUNT)), int(cn.get(cv2.CAP_PROP_FRAME_COUNT)))
    w = int(co.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(co.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if a.width:
        w = a.width
        h = int(round(h * a.width / co.get(cv2.CAP_PROP_FRAME_WIDTH)))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h))
    print("compare %d 帧  %dx%d  %.1f fps -> %s" % (n, w * 2, h, fps, out))

    i = 0
    while i < n:
        ok1, f1 = co.read()
        ok2, f2 = cn.read()
        if not (ok1 and ok2):
            break
        f1 = cv2.resize(f1, (w, h), interpolation=cv2.INTER_AREA)
        f2 = cv2.resize(f2, (w, h), interpolation=cv2.INTER_AREA)
        if i == 0:
            bar = max(28, h // 24)
        for img, text, col in ((f1, "OLD  SegFormer+GDINO(short=400)", (0, 255, 0)),
                               (f2, "NEW  YOLO26", (0, 0, 255))):
            cv2.rectangle(img, (0, 0), (w, bar), (0, 0, 0), -1)
            cv2.putText(img, text, (8, int(bar * 0.75)), cv2.FONT_HERSHEY_SIMPLEX,
                        bar / 34.0, col, max(1, int(bar / 18)), cv2.LINE_AA)
        vw.write(np.hstack([f1, f2]))
        i += 1
        if i % 100 == 0:
            print("  %d/%d" % (i, n))
    co.release(); cn.release(); vw.release()
    print("完成 %s" % out)


if __name__ == "__main__":
    main()
