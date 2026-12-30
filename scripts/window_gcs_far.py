# -*- coding: utf-8 -*-
"""window_gcs_far.py —— 新窗户 GCS 启动器 + 旧远距控制台的 8091 快照桥。

新 window_live.ground 只在本机 OpenCV 窗口显示左目图（960x540）；旧 fly_console 的
I/U/O 仍从 http://127.0.0.1:8091/snapshot.jpg 取图（旧预览是并排 3840x1080，左半
1920x1080 = 左目）。这里保持旧接口：把新 GCS 收到的左图放大 2 倍放到左半，
右半留黑，旧 fly_console 不用改。T 写入 /window/control 仍由新 host 处理。

用法（cwd 必须是 UAV_window 仓库根目录）:
  python scripts/window_gcs_far.py --plugin /path/to/inspection.py
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

# 仓库根目录（由 bat 的 cwd 设置；也允许显式 --repo）
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _draw_far(img):
    """旧 fly_console 写的 advice.json → 旧远距候选框；没有候选/已交接时不画。
    这样 T 交接后旧框自动消失，B 窗口和新 host 状态接管。"""
    try:
        from advice_overlay import load_advice, draw_advice
        a = load_advice()
        if not a:
            return img
        if not (a.get("cands") or a.get("selected") or a.get("box") or a.get("dot")):
            return img
        return draw_advice(img)
    except Exception:
        return img


class _Snapshot:
    def __init__(self):
        self.lock = threading.Lock()
        self.left = None
        self.jpeg = None

    def update(self, left):
        try:
            big = cv2.resize(left, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            full = np.zeros((1080, 3840, 3), np.uint8)
            full[:, :1920] = big
            ok, buf = cv2.imencode(".jpg", full, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                with self.lock:
                    self.left = left.copy()
                    self.jpeg = buf.tobytes()
        except Exception as exc:
            print("[far-snapshot] encode failed: %r" % (exc,), flush=True)

    def get(self):
        with self.lock:
            return self.jpeg


SNAP = _Snapshot()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path.split("?", 1)[0] != "/snapshot.jpg":
            self.send_response(404)
            self.end_headers()
            return
        data = SNAP.get()
        if not data:
            self.send_response(503)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def _start_snapshot_server(port):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True, name="far-snapshot").start()
    return httpd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True, help="巡检组 inspection.py")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GLASS_FAR_PREVIEW_PORT", "8091")))
    args = ap.parse_args()

    import window_live as wl  # 必须在 cwd=UAV_window 根目录下导入

    orig_call = wl.Display.__call__

    def call(self, left, state):
        shown = _draw_far(left)  # T 之前叠加旧远距候选框；T 后 advice 空 → 自动清掉
        SNAP.update(shown)       # 新 GCS 每帧左图 → 旧 fly_console 的 8091 预览
        return orig_call(self, shown, state)

    wl.Display.__call__ = call
    httpd = _start_snapshot_server(args.port)
    print("[far-snapshot] http://127.0.0.1:%d/snapshot.jpg (左侧=新GCS左目x2)" % args.port, flush=True)
    try:
        wl.ground(args.plugin)
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
