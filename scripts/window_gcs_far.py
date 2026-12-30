"""window_gcs_far.py —— 新窗户 GCS 地面端（带 B 窗口）+ 旧远距控制台的 8091 快照桥。

两套画面各归各：
  · B 窗口（笔记本上新起的 OpenCV「Window inspection - LIVE」，新 host 的 Display）：
      文豪近端流程画面 + 金色框/编号/虚线；**用鼠标点击目标窗格**（SELECT 阶段），
      窗口内按键/接管逻辑与原版一致。
  · 网页 8080「识别画面」= http://127.0.0.1:8091/snapshot.jpg：
      旧 fly_console 的远距框（按 I 出候选；按数字锁定后 O 期间显示实时跟踪框
      LOCK/COAST/STOP；T 后清空）。默认不叠文豪画面。
      H（旧控制台本地键）可选：把文豪新近端画面也叠进网页（默认关，仅对照用）。

选窗有两种方式：
  1) 主方式：B 窗口鼠标点击窗格内部（新 host 原版 Display，坐标 960x540 左目）；
  2) 备用：旧控制台在 SELECT 时按数字（窗格中心）→ cpmv_click.json → 本脚本转成等价点击。

控制文件（仓库根 .window_state/）：
  cpmv_newview.json  {"show": true/false}      H：网页是否额外叠文豪画面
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
            img = np.zeros((1080, 1920, 3), np.uint8)
            cv2.putText(img, "waiting for window bridge 5568 ...", (430, 540),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (200, 200, 200), 3, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            self.jpeg = buf.tobytes() if ok else None
        except Exception:
            self.jpeg = None

    def update(self, left):
        try:
            # 2026-12-30：网页直接显示整张 16:9（1920x1080）；旧控制台 grab_frame 已兼容单幅
            big = cv2.resize(left, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            ok, buf = cv2.imencode(".jpg", big, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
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
        txt = ("WEB: +new overlay (H off) stage=%s" % stage if show
               else "WEB: old far boxes   B: near window (mouse click)")
        cv2.putText(img, txt, (max(4, img.shape[1] - 430), 18), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (max(4, img.shape[1] - 430), 18), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (0, 220, 255) if show else (200, 200, 200), 1, cv2.LINE_AA)
    except Exception:
        pass
    return img


def _consume_click(state):
    """数字选窗备用通道：旧控制台在 SELECT 时按数字写 cpmv_click.json，
    这里把对应窗格中心作为“等价点击”返回（鼠标点 B 窗口仍是主方式）。"""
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
        print("[far] 数字选窗：窗格 %d 点击回执 -> (%d,%d) seq=%s" % (n, cx, cy, state.get("seq")),
              flush=True)
        return [cx, cy]
    except Exception as exc:
        print("[far] 处理点击请求异常: %r" % (exc,), flush=True)
        return None


def _compose(left, state, show):
    """网页 8091 帧：旧远距框（I/O 实时跟踪）为主；H 打开时额外叠文豪新近端画面。
    文豪自己的近端框/鼠标选窗在 B 窗口（window_live.Display），不依赖网页。"""
    out = left
    if show:
        try:
            from tools.window_seed.fpv_ui import render, _TOP
            canvas = render(left, state)
            h = left.shape[0]
            scene = canvas[_TOP:_TOP + h]
            if scene.shape == left.shape:
                out = scene.copy()
        except Exception:
            pass
    if _far_advice() is not None:
        try:
            from advice_overlay import draw_advice
            out = draw_advice(out)
        except Exception:
            pass
    return out  # 不加网页角标，避免和旧框/跟踪框混淆；B 窗口标题栏已说明新流程


FAR_TITLE = "OLD FAR - my window (tracking)"


class _FarWindow:
    """2026-12-30：旧远距单独窗口（我的 YOLO 框/实时跟踪框），直接显示本地合成帧，
    不再依赖网页 8080/8091 的 HTTP+浏览器延迟。与文豪 B 窗口分开。"""

    def __init__(self):
        self.alive = True
        try:
            cv2.namedWindow(FAR_TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(FAR_TITLE, 1280, 720)
        except Exception as exc:
            print("[far] 创建旧远距窗口失败(仅网页可用): %r" % (exc,), flush=True)
            self.alive = False

    def show(self, img):
        if not self.alive:
            return
        try:
            if img.shape[1] != 1280 or img.shape[0] != 720:
                img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_LINEAR)
            cv2.imshow(FAR_TITLE, img)
            if cv2.getWindowProperty(FAR_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                self.alive = False
                print("[far] 旧远距窗口已关闭（网页 8091 仍在；按 C 可重开）", flush=True)
        except Exception as exc:
            self.alive = False
            print("[far] 旧远距窗口显示失败: %r" % (exc,), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True, help="巡检组 inspection.py")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GLASS_FAR_PREVIEW_PORT", "8091")))
    args = ap.parse_args()

    import window_live as wl  # 必须在 cwd=UAV_window 根目录下导入

    # 2026-12-30：B 窗口在 SELECT 时每帧 waitKey(90ms)，会拖慢整条 ground 链；
    # 在本地把等待上限压到 20ms（不改文豪文件/握手指纹），点击响应仍正常。
    _cv2_waitkey = cv2.waitKey

    def _fast_waitkey(ms=0):
        try:
            ms = int(ms)
        except Exception:
            ms = 0
        if ms > 20:
            ms = 20
        return _cv2_waitkey(ms)

    cv2.waitKey = _fast_waitkey
    farview = _FarWindow()

    # 正式链路：B 窗口（文豪地面检测窗口，鼠标点选）恢复；H 仅控制“网页是否额外叠文豪画面”，默认关
    _write_json(_NEWVIEW, {"show": False})
    orig_call = wl.Display.__call__
    prev_state_t = [0.0]

    def call(self, left, state):
        # 1) 先走新 host 自己的 Display：弹出 B 窗口、处理鼠标点击/按键、返回 (click, cancel)
        click, cancel = orig_call(self, left, state)
        # 2) 8091 网页快照：旧远距框（O 期间含实时跟踪框 track_box）；H 开才额外叠新 host 画面
        try:
            show = _show_new()
            frame = _compose(left, state, show)
            SNAP.update(frame)
            # 旧远距独立窗口：show=False 时 frame 就是“左图+旧框”，直接复用
            if show:
                far_frame = left
                if _far_advice() is not None:
                    try:
                        from advice_overlay import draw_advice
                        far_frame = draw_advice(left)
                    except Exception:
                        pass
            else:
                far_frame = frame
            farview.show(far_frame)
        except Exception as exc:
            print("[far] 合成画面失败(忽略): %r" % (exc,), flush=True)
        # 3) 给旧控制台写新 host 状态（SELECT/panes 数目），数字选窗备用
        now = time.time()
        if now - prev_state_t[0] > 0.1:
            prev_state_t[0] = now
            _write_json(_NEWSTATE, {
                "t": now,
                "active": bool(state.get("active")),
                "stage": state.get("stage") or "",
                "panes": len(state.get("panes") or []),
                "chosen": state.get("chosen"),
                "seq": state.get("seq"),
            })
        # 4) 鼠标没点、但旧控制台按了数字 → 数字选窗格中心作为等价点击
        if click is None:
            alt = _consume_click(state)
            if alt is not None:
                click = alt
        else:
            try:
                os.unlink(_CLICK)
            except Exception:
                pass
        return click, cancel

    wl.Display.__call__ = call
    httpd = _start_snapshot_server(args.port)
    print("[far-snapshot] http://127.0.0.1:%d/snapshot.jpg 网页=旧远距框；"
          "B 窗口=文豪近端框(鼠标点选)；独立窗口 '%s'=旧远距跟踪" % (args.port, FAR_TITLE),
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
