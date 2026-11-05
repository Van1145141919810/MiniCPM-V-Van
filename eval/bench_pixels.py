# -*- coding: utf-8 -*-
"""bench_pixels.py —— 窗宽剩几个像素时，模型开始认不出窗户？（对应文档 R01）

═══════════════════════════════════════════════════════════════════
这测的是什么
───────────────────────────────────────────────────────────────────
把一张清晰的窗户图，**先缩到 N×N、再放大回 384×384** 送给模型。
这等于模拟"远距离时窗户在画面里只剩 N 像素"的信息量。

★ 关键换算（相机 f=1566 px @1920 宽，窗宽 2 m）：
        N = f × 2 / Z   ⇒   Z = 3132 / N   （米）

    N=384 →  8 m      N=96 → 33 m     N=48 → 65 m
    N=24  →130 m      N=12 →261 m     N=8  →392 m

所以这条曲线可以直接读成：**这个模型在多少米还能认出窗户**。

⚠ 这是合成实验（降采样），不是真飞远距离实测。
   它回答"信息量够不够"，不能替代"真实远距成像质量"（大气、抖动、压缩）。
   报告里必须标明是合成的。

用法：
    python eval/bench_pixels.py                 # 用全部真窗户样本
    python eval/bench_pixels.py --max 8         # 只用前 8 张，跑得快
"""
import argparse
import base64
import csv
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcpv.cv import imread_unicode, imwrite_unicode      # noqa: E402

EVAL = ROOT / "eval"
MODEL = "openbmb/minicpm-v4.7:1b"
OLLAMA = "http://127.0.0.1:11434/api/generate"
P_GATE = ("只看画面正中心的主要物体。它是窗户吗？"
          "只回答一个字母：A=是窗户，B=不是窗户。")

SIDES = [384, 96, 48, 24, 16, 12, 8]      # 有效像素边长
F_PX = 1566.0                              # 检测相机在 1920 宽下的 fx
WIN_W_M = 2.0                              # 窗宽假设 2 m


def ask(p: Path, prompt: str):
    body = json.dumps({"model": MODEL, "prompt": prompt,
                       "images": [base64.b64encode(p.read_bytes()).decode()],
                       "stream": False, "think": False, "keep_alive": "30m",
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(OLLAMA, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return d.get("response", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=0, help="最多用几张真窗户")
    args = ap.parse_args()

    with open(EVAL / "labels.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f)
                if r["gt_is_window"] == "1" and r["kind"] == "window_candidate"]
    if args.max:
        rows = rows[:args.max]
    print(f"真窗户样本 {len(rows)} 张 × {len(SIDES)} 档 = {len(rows)*len(SIDES)} 次调用")

    tmp_dir = EVAL / "pixel_tmp"
    tmp_dir.mkdir(exist_ok=True)
    table = {n: {"hit": 0, "n": 0, "dist_m": round(F_PX * WIN_W_M / n, 1)}
             for n in SIDES}
    detail = []

    for r in rows:
        src = (EVAL / r["crop"]).resolve()
        img = imread_unicode(src)
        for n in SIDES:
            small = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
            big = cv2.resize(small, (384, 384), interpolation=cv2.INTER_NEAREST)
            tmp = tmp_dir / "_t.jpg"
            imwrite_unicode(tmp, big, quality=95)
            ans = ask(tmp, P_GATE)
            letter = next((c for c in ans.upper() if c in "AB"), "?")
            hit = (letter == "A")
            table[n]["hit"] += int(hit)
            table[n]["n"] += 1
            detail.append({"image": r["image_id"], "side": n,
                           "dist_m": table[n]["dist_m"],
                           "answer": ans[:16], "hit": int(hit)})
            print(f"  {r['image_id']:<12} {n:>4}px ({table[n]['dist_m']:>6} m) → {letter}",
                  flush=True)

    summary = []
    for n in SIDES:
        d = table[n]
        acc = 100.0 * d["hit"] / d["n"] if d["n"] else 0
        summary.append({"side_px": n, "dist_m": d["dist_m"],
                        "recognized": d["hit"], "n": d["n"], "acc": round(acc, 1)})

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EVAL / "results" / f"pixels_{stamp}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": MODEL, "note": "合成降采样，非真实远距",
                               "window_w_m": WIN_W_M, "f_px": F_PX,
                               "curve": summary, "detail": detail},
                              ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n像素数 → 识别率（窗宽按 2 m 折算距离）")
    print(f"{'有效像素':<10}{'≈距离(m)':<12}{'认出/总数':<12}{'识别率'}")
    print("-" * 46)
    for s in summary:
        print(f"{s['side_px']:<10}{s['dist_m']:<12}{s['recognized']}/{s['n']:<9}{s['acc']}%")
    print(f"\n明细 {out}")
    tmp_dir.joinpath("_t.jpg").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
