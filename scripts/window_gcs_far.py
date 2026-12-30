"""window_gcs_far.py —— 新窗户 GCS 无窗口地面端 + 旧远距控制台的 8091 快照桥。

网页 8080「识别画面」拉 http://127.0.0.1:8091/snapshot.jpg。本脚本把新 host
（window_live.py ground）接管成**无 OpenCV 窗口**运行，并合成同一张 960x540 图：
    · 底图：新 host 左目图；按 H（旧 fly_console）后叠上文豪新流程的金色框/编号/四角候选
    · 上层：旧 fly_console 写的 advice.json 远距候选框（按 I 才出；T 后清空）
  → 两层都在网页同一块识别画面里，允许重叠，不再弹 B 窗口。

无窗口后的选窗：新 host 的 SELECT 需要点击；这里改由旧 fly_console 的数字键
（网页里金色框的 01/02… 编号）写 cpmv_click.json，本脚本把窗格中心坐标作为
click 回执发给飞机（等价鼠标点窗格中心）。仅 stage=SELECT 且 active 时生效。

状态文件（与 advice.json 同目录，默认 %TEMP%）：
  cpmv_newview.json  {"show": true/false}      H 切换文豪框是否叠进网页画面
  cpmv_newstate.json {"active","stage","panes","seq","t"}  给旧控制台判断 SELECT/窗格数
  cpmv_click.json    {"pane": N, "t": ...}     旧控制台按数字 → 本脚本转成点击
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

# 仓库根目录（由 bat 的 cwd 设置；也允许显式 --repo）
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _control_paths():
    """控制文件固定放仓库根 .window_state（旧 console 与 wrapper 同一路径；
    不依赖各进程 TEMP 解析差异，也不受 LOCALAPPDATA 沙箱写权限影响）。"""
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".window_state")
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return (os.path.join(d, "cpmv_newview.json"),
            os.path.join(d, "cpmv_click.json"),
            os.path.join(d, "cpmv_newstate.json"))


_NEWVIEW, _CLICK, _NEWSTATE = _control_paths()


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_json(path, data):
    tmp = "%s.tmp%d" % (path, os.getpid())
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass


def _show_new():
    d = _read_json(_NEWVIEW)
    return bool(isinstance(d, dict) and d.get("show"))


def _far_advice():
    """旧远距候选；没有候选/过期返回 None。"""
    try:
        from advice_overlay import load_advice
        a = load_advice()
        if not a:
            return None
        if not (a.get("cands") or a.get("selected") or a.get("box") or a.get("dot")):
            return None
        return a
    except Exception:
        return None


def _draw_far(img):
    """旧 fly_console 的 advice.json 画到 img 上；没有候选/已交接返回 None。"""
    try:
        if _far_advice() is None:
            return None
        from advice_overlay import draw_advice
        return draw_advice(img)
    except Exception:
        return None


class _Snapshot:
    def __init__(self):
        self.lock = threading.Lock()
        self.left = None
        self.t = 0.0
        # 启动占位图：网页一加载就能拿到 200（不会显示"连不上"）；首帧到达后自动替换
        try:
            img = np.zeros((1080, 3840, 3), np.uint8)
            cv2.putText(img, "waiting for window bridge 5568 ...", (1100, 540),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (200, 200, 200), 3, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            self.jpeg = buf.tobytes() if ok else None
        except Exception:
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
                    self.t = time.monotonic()
        except Exception as exc:
            print("[far-snapshot] encode failed: %r" % (exc,), flush=True)

    def get(self):
        with self.lock:
            age = (time.monotonic() - self.t) if self.t else None
            return self.jpeg, age


SNAP = _Snapshot()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self):
        if self.path.split("?", 1)[0] != "/snapshot.jpg":
            self.send_response(404)
            self.end_headers()
            return
        data, age = SNAP.get()
        if not data:
            self.send_response(503)
            self.end_headers()
            return
        self.send_response(200)
        # 网页 8080 用 fetch() 跨端口取图 → 必须有 CORS；旧 gcs_gate 预览同样带这个头
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", "X-Frame-Age, X-Det, Content-Type")
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if age is not None:
            self.send_header("X-Frame-Age", "%.3f" % age)
        self.end_headers()
        self.wfile.write(data)


def _start_snapshot_server(port):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True, name="far-snapshot").start()
    return httpd


def _status_badge(img, show, state):
    """顶部一行小字，说明当前网页图层状态（ASCII，避免字体问题）。"""
    try:
        stage = state.get("stage") or "-"
        txt = ("NEW UI: ON  stage=%s  H=toggle" % stage if show
               else "NEW UI: OFF  H=show near-window boxes")
        cv2.putText(img, txt, (max(4, img.shape[1] - 330), 18), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (max(4, img.shape[1] - 330), 18), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (0, 255, 0) if show else (0, 220, 255), 1, cv2.LINE_AA)
    except Exception:
        pass
    return img


class HeadlessDisplay:
    """替代 window_live.Display：不创建任何 OpenCV 窗口。

    - 只保存状态/消费点击请求；
    - 返回值与 Display.__call__ 一致：(click, cancel)；
    - click 为左目画面像素坐标 [x, y]（0<=x<960, 0<=y<540），由数字选窗格产生。
    """
    name = "Window inspection - HEADLESS"

    def __init__(self):
        from tools.window_seed.fpv_ui import render, _TOP
        self.render = render
        self.top = _TOP
        self.click = None
        self.last_state = None
        self._t_state = 0.0
        self._t_warn = 0.0

    def _consume_click(self, state):
        req = _read_json(_CLICK)
        if not isinstance(req, dict):
            return None
        try:
            age = time.time() - float(req.get("t", 0.0))
            stage = state.get("stage")
            active = bool(state.get("active"))
            panes = state.get("panes") or []
            if age > 8.0 or (active and stage in ("APPROACH", "DOCKED", "HOLD", "MANUAL")):
                try:
                    os.unlink(_CLICK)
                except Exception:
                    pass
                return None
            if not (active and stage == "SELECT" and panes):
                return None
            try:
                os.unlink(_CLICK)
            except Exception:
                pass
            n = int(req.get("pane", 0))
            if not 1 <= n <= len(panes):
                print("[far] 请求窗格 %d 不存在（当前 %d 个）" % (n, len(panes)), flush=True)
                return None
            quad = np.asarray(panes[n - 1]["raw_quad"], dtype=float)
            x, y = float(quad[:, 0].mean()), float(quad[:, 1].mean())
            cx, cy = int(round(x)), int(round(y))
            if not (0 <= cx < 960 and 0 <= cy < 540):
                print("[far] 窗格 %d 中心 (%.1f,%.1f) 超出画面，忽略" % (n, x, y), flush=True)
                return None
            print("[far] 窗格 %d 点击回执 -> (%d,%d) seq=%s" % (n, cx, cy, state.get("seq")),
                  flush=True)
            return [cx, cy]
        except Exception as exc:
            print("[far] 处理点击请求异常: %r" % (exc,), flush=True)
            return None

    def __call__(self, left, state):
        click = self._consume_click(state)
        self.click = click
        now = time.time()
        if now - self._t_state > 0.1:
            self._t_state = now
            _write_json(_NEWSTATE, {
                "t": now,
                "active": bool(state.get("active")),
                "stage": state.get("stage") or "",
                "panes": len(state.get("panes") or []),
                "chosen": state.get("chosen"),
                "seq": state.get("seq"),
            })
        time.sleep(0.002)
        return click, False


def _compose(left, state, show, display):
    """网页 8091 的合成帧：新 host 场景（可选）+ 旧远距框（有则叠加）。"""
    out = left
    if show:
        try:
            canvas = display.render(left, state)
            h = left.shape[0]
            scene = canvas[display.top:display.top + h]
            if scene.shape == left.shape:
                out = scene.copy()
        except Exception as exc:
            now = time.time()
            if now - getattr(display, "_t_warn", 0.0) > 5.0:
                display._t_warn = now
                print("[far] render 失败(忽略): %r" % (exc,), flush=True)
    if _far_advice() is not None:
        try:
            from advice_overlay import draw_advice
            out = draw_advice(out)
        except Exception:
            pass
    return _status_badge(out, show, state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True, help="巡检组 inspection.py")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GLASS_FAR_PREVIEW_PORT", "8091")))
    args = ap.parse_args()

    import window_live as wl  # 必须在 cwd=UAV_window 根目录下导入

    display = HeadlessDisplay()
    orig_call = HeadlessDisplay.__call__

    def call(self, left, state):
        click, cancel = orig_call(self, left, state)
        self.last_state = state
        try:
            show = _show_new()
            frame = _compose(left, state, show, self)
            SNAP.update(frame)
        except Exception as exc:
            print("[far] 合成画面失败(忽略): %r" % (exc,), flush=True)
        return click, cancel

    HeadlessDisplay.__call__ = call
    wl.Display = HeadlessDisplay       # 关键：不创建 OpenCV 窗口，不再弹 B
    httpd = _start_snapshot_server(args.port)
    print("[far-snapshot] http://127.0.0.1:%d/snapshot.jpg (网页识别画面；无 B 窗口)" % args.port,
          flush=True)
    try:
        # 5568 隧道重启/瞬断时自动重连（aircraft 侧 window_live 会接受新连接，原授权作废需重开任务）
        while True:
            try:
                wl.ground(args.plugin)
                break
            except (ConnectionError, OSError, EOFError) as exc:
                print("[far] 5568 连接断开/失败，1.5 s 后自动重连: %r" % (exc,), flush=True)
                time.sleep(1.5)
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
