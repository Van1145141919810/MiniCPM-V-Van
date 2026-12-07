# -*- coding: utf-8 -*-
"""probe_worker.py —— 通过 TCP 连常驻模型服务(127.0.0.1:8099)跑一张/一批图。

为什么走 TCP 而不是 subprocess stdin/stdout：
    本机沙箱下 python 用管道拉子进程输出会卡住（2026-12-05 实测：worker 进程
    起来后 5 MB 工作集、0 CPU、永久阻塞）。而 window_finder 的 TCP 常驻模式
    是演示日验证过的路径，稳定。

先起服务（一次性，之后常驻）：
    D:\\Desktop\\无人系统\\MiniCPM-V\\venv_det\\Scripts\\python.exe ^
        scripts\\winseg_worker.py --listen 8099

用法：
    C:\\miniforge3\\envs\\mcpv\\python.exe eval\\wlab\\probe_worker.py --img <图> --shorts 400,800
"""
from __future__ import annotations

import argparse
import base64
import json
import socket
import time
from pathlib import Path

import cv2
import numpy as np

PORT = 8099


def imread_u(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


class Client(object):
    def __init__(self, port=PORT, timeout=600.0):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        self.s.settimeout(timeout)
        self.f = self.s.makefile("rwb", buffering=0)
        self.n = 0

    def call(self, obj):
        self.n += 1
        obj = dict(obj)
        obj.setdefault("id", self.n)
        self.f.write((json.dumps(obj, ensure_ascii=True) + "\n").encode("utf-8"))
        line = self.f.readline()
        if not line:
            raise RuntimeError("模型服务断开（8099）")
        return json.loads(line.decode("utf-8", "replace"))

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass
        try:
            self.s.close()
        except Exception:
            pass


def jpeg_b64(bgr, q=90):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("jpeg 编码失败")
    return base64.b64encode(buf.tobytes()).decode()


def fit_width(bgr, width=1920):
    h, w = bgr.shape[:2]
    if w == width:
        return bgr
    s = float(width) / w
    return cv2.resize(bgr, (width, int(round(h * s))), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--shorts", default="400,800,1200")
    ap.add_argument("--no-seg", action="store_true")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    bgr = imread_u(a.img)
    if a.width and bgr.shape[1] != a.width:
        bgr = fit_width(bgr, a.width)
    print("image %s  %dx%d" % (Path(a.img).name, bgr.shape[1], bgr.shape[0]))

    cli = Client()
    t0 = time.time()
    print("ping", cli.call({"cmd": "ping"}), "%.1fs" % (time.time() - t0))
    img = jpeg_b64(bgr)
    results = []

    if not a.no_seg:
        t = time.time()
        r = cli.call({"cmd": "detect", "img": img, "seg": True, "gdino": False})
        seg = r.get("seg") or {}
        blobs = seg.get("blobs") or []
        print("\n[SegFormer]  推理 %.1f ms (往返 %.0f ms)  blobs=%d  n_all=%s"
              % (r.get("ms", -1), (time.time() - t) * 1000, len(blobs), seg.get("n_all")))
        for b in blobs[:10]:
            print("    blob x=%4d y=%4d w=%4d h=%4d area=%6d" % tuple(b))
        if seg.get("err"):
            print("    ERR", seg["err"])
        results.append({"arm": "segformer", "ms": r.get("ms"), "n": len(blobs), "blobs": blobs[:60]})

    for sh in [int(s) for s in a.shorts.split(",") if s.strip()]:
        t = time.time()
        r = cli.call({"cmd": "detect", "img": img, "seg": False, "gdino": True, "short": sh,
                      "prompts": "window. glass window. glass door. curtain wall."})
        gd = r.get("gdino") or {}
        boxes = gd.get("boxes") or []
        print("\n[GDINO short=%d]  推理 %.1f ms (往返 %.0f ms)  boxes=%d"
              % (sh, r.get("ms", -1), (time.time() - t) * 1000, len(boxes)))
        for b in boxes[:12]:
            print("    box %6.0f %6.0f %6.0f %6.0f  sc=%.3f  %s"
                  % (b[0], b[1], b[2], b[3], b[4], b[5]))
        if gd.get("err"):
            print("    ERR", gd["err"])
        results.append({"arm": "gdino", "short": sh, "ms": r.get("ms"), "n": len(boxes), "boxes": boxes[:60]})

    cli.close()
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"img": str(a.img), "results": results},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
        print("\nsaved %s" % a.json_out)


if __name__ == "__main__":
    main()
