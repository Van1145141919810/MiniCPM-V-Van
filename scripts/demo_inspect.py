# -*- coding: utf-8 -*-
"""demo_inspect.py —— 单张图"当场问模型"，把答案烧进图里。

用途：评审会上演示「模型看什么、回答什么、花多久」，
      生成一张自带结论的说明图（给报告配图用）。

用法：
    python scripts/demo_inspect.py 图片路径
    python scripts/demo_inspect.py eval/crops/win08_w1.jpg --out eval/demo_out
"""
import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcpv.cv import imread_unicode, imwrite_unicode      # noqa: E402

MODEL = "openbmb/minicpm-v4.7:1b"
OLLAMA = "http://127.0.0.1:11434/api/generate"

QS = [
    ("是不是窗户", "只看画面正中心的主要物体。它是窗户吗？只回答一个字母：A=是窗户，B=不是窗户。", "AB"),
    ("开还是关", "只看画面正中心的这扇窗户。它现在是打开的还是关闭的？只回答一个字母：A=打开，B=关闭，C=看不清。", "ABC"),
    ("有没有反光", "只看画面正中心的这扇窗户。玻璃上有没有明显的反光（白亮的一片）？只回答一个字母：A=有，B=没有。", "AB"),
]


def ask(p: Path, prompt: str):
    body = json.dumps({"model": MODEL, "prompt": prompt,
                       "images": [base64.b64encode(p.read_bytes()).decode()],
                       "stream": False, "think": False, "keep_alive": "30m",
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(OLLAMA, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return d.get("response", "").strip(), time.time() - t0, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=str(ROOT / "eval" / "demo_out"))
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--open", action="store_true", help="跑完自动打开图")
    args = ap.parse_args()

    src = Path(args.image).resolve()
    img = imread_unicode(src)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # 统一成方形送进去（和评测/部署一致）
    h, w = img.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = cv2.resize(img[y0:y0 + side, x0:x0 + side], (args.size, args.size),
                      interpolation=cv2.INTER_AREA)
    tmp = outdir / "_tmp.jpg"
    imwrite_unicode(tmp, crop, quality=95)

    canvas_h = args.size + 40 * (len(QS) + 1)
    canvas = np.full((canvas_h, args.size, 3), 24, np.uint8)
    canvas[0:args.size] = crop

    total = 0.0
    for i, (label, prompt, allowed) in enumerate(QS):
        ans, dt, d = ask(tmp, prompt)
        total += dt
        letter = next((c for c in ans.upper() if c in allowed), "?")
        y = args.size + 34 * (i + 1)
        color = (0, 220, 0) if letter != "?" else (0, 0, 255)
        cv2.putText(canvas, f"{label}: {letter}   ({ans[:26]})   {dt:.2f}s",
                    (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    cv2.putText(canvas, f"model {MODEL}   total {total:.2f}s",
                (8, canvas_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    out = outdir / f"{src.stem}_inspect.jpg"
    imwrite_unicode(out, canvas, quality=95)
    tmp.unlink(missing_ok=True)
    print(f"总耗时 {total:.2f}s")
    print(f"说明图 {out}")
    if args.open:
        try:
            import os
            os.startfile(str(out))          # Windows：用默认看图器打开
        except Exception as e:
            print(f"（自动打开失败：{e}）")


if __name__ == "__main__":
    main()
