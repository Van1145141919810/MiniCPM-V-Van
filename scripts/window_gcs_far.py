"""window_gcs_far.py —— 新窗户 GCS 地面端（带 B 窗口）+ 旧远距控制台的 8091 快照/净图桥。

两套画面各归各：
  · B 窗口（笔记本上新起的 OpenCV「Window inspection - LIVE」，新 host 的 Display）：
      文豪近端流程画面 + 金色框/编号/虚线；**用鼠标点击目标窗格**（SELECT 阶段），
      窗口内按键/接管逻辑与原版一致。
  · 网页 8080「识别画面」/ 旧远距：8091 的三个 HTTP 资源（同一帧快照，原子替换）：
      /raw.jpg          净的校正左图（960x540 原尺寸，无任何旧框/文字/新 host 叠加，
                        JPEG 质量由 --raw-q / GCS_RAW_JPEG_QUALITY 配置，默认 95）。
                        YOLO/KLT 等下游输入用这个，不要用 /snapshot.jpg。
      /snapshot.jpg     合成画面（1920x1080，旧 fly_console 的远距框/文字，按 H 可额外
                        叠文豪新近端画面）——只给人看，不保证干净。
      /frame_meta.json  当前快照的帧元数据（seq/capture/received/age_ms/stage/...）。
      兼容：旧控制台的 URL 是 /snapshot.jpg?src=raw&w=0&q=90，现在带 src=raw 的请求
      等同于 /raw.jpg（净图原尺寸 q 已在编码时固定，w/q 查询参数忽略）；不带 src=raw 的
      /snapshot.jpg 仍是合成画面。

选窗有两种方式：
  1) 主方式：B 窗口鼠标点击窗格内部（新 host 原版 Display，坐标 960x540 左目）；
  2) 备用：旧控制台在 SELECT 时按数字（窗格中心）→ cpmv_click.json → 本脚本转成等价点击。
     数字请求必须绑定操作员看到的帧：{"pane","seq","panes","panes_sig","t"}；本脚本只在
     当前 state["seq"] 与 req["seq"] 相同、stage==SELECT、active、窗格数与窗格签名都
     匹配时才接受，否则删除请求并提示重选（绝不点邻格）。

控制文件（仓库根 .window_state/）：
  cpmv_newview.json  {"show": true/false}      H：网页是否额外叠文豪画面
  cpmv_newstate.json {"active","stage","panes","panes_sig","seq","t","chosen"}
                     给旧控制台判断 SELECT/窗格数并绑定操作员看到的帧（每次显示都写）
  cpmv_click.json    {"pane": N, "seq": ..., "panes": ..., "panes_sig": ..., "t": ...}
                     旧控制台按数字 → 本脚本校验帧绑定后转成点击
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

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


# ── 快照/净图缓存 ─────────────────────────────────────────────────────
_RAW_JPEG_QUALITY_DEFAULT = 95
_VIEW_JPEG_QUALITY = 85
_VIEW_SIZE = (1920, 1080)
_CLICK_MAX_AGE = 8.0
_RESELECT_PROMPT = "[far] 画面已更新/窗格已变，请重看 B 窗口后重选"
_FRAME_EXPOSE_HEADERS = ("X-Frame-Seq, X-Frame-Capture, X-Frame-Age, X-Frame-Stage, "
                         "X-Det, Content-Type")


def _frame_identity(state):
    """从本次传给 Display 的 state 取 (seq, capture, capture_source)。

    seq 优先 state["seq"]（操作员画面编号），没有再取 state["capture_seq"]。
    capture 优先 state["t_cap"]，其次 state["capture_t"]；WindowTrial 返回的
    新流程 state 用 state["t"] 表示本次采集时刻，因此最后回退到它。都没有才是 None，
    并在元数据 capture_source 里记 "none"（update 时再打印一次明确记录）。
    """
    state = state if isinstance(state, dict) else {}
    seq = state.get("seq")
    if seq is None:
        seq = state.get("capture_seq")
    capture = None
    capture_source = "none"
    for key in ("t_cap", "capture_t", "t"):
        if state.get(key) is None:
            continue
        try:
            value = float(state[key])
        except (TypeError, ValueError):
            capture_source = key + ":invalid"
            continue
        if not np.isfinite(value):
            capture_source = key + ":nonfinite"
            continue
        capture, capture_source = value, key
        break
    return seq, capture, capture_source


def _panes_sig(panes):
    """窗格签名：按顺序取各窗格 raw_quad 四角坐标四舍五入后做 md5。

    窗格数、顺序、任一角点（>=0.5 px）变化都会改变签名；没有 raw_quad 的窗格记 null。
    只用于“同一帧同一批窗格”的绑定校验，不参与点击坐标计算。
    """
    try:
        corners = []
        for pane in panes or []:
            quad = pane.get("raw_quad") if isinstance(pane, dict) else None
            if quad is None:
                corners.append(None)
                continue
            corners.append([[int(round(float(x))), int(round(float(y)))]
                            for x, y in quad])
        text = json.dumps(corners, separators=(",", ":"))
    except Exception:
        text = "invalid:" + repr(panes)[:512]
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _state_payload(state, now=None):
    """cpmv_newstate.json 的内容：与本次 Display 传入的 state 严格对应。"""
    state = state if isinstance(state, dict) else {}
    panes = state.get("panes") or []
    try:
        n_panes = len(panes)
    except Exception:
        panes, n_panes = [], 0
    return {
        "t": time.time() if now is None else float(now),
        "active": bool(state.get("active")),
        "stage": state.get("stage") or "",
        "panes": n_panes,
        "panes_sig": _panes_sig(panes),
        "chosen": state.get("chosen"),
        "seq": state.get("seq"),
    }


class _Frame:
    """一次 update 发布的完整帧快照（净图、合成图、元数据同时替换）。"""

    __slots__ = ("raw_jpeg", "view_jpeg", "seq", "capture", "capture_source",
                 "received", "stage", "active", "panes", "panes_sig",
                 "width", "height", "mono")

    def __init__(self, raw_jpeg, view_jpeg, seq, capture, capture_source, received,
                 stage, active, panes, panes_sig, width, height):
        self.raw_jpeg = raw_jpeg          # 净图 JPEG bytes（无叠框）
        self.view_jpeg = view_jpeg        # 合成图 JPEG bytes（给人看）
        self.seq = seq
        self.capture = capture
        self.capture_source = capture_source
        self.received = received          # time.time() 接收时刻（墙钟）
        self.stage = stage
        self.active = active
        self.panes = panes                # 窗格数
        self.panes_sig = panes_sig
        self.width = width
        self.height = height
        self.mono = time.monotonic()

    def age(self, now=None):
        now = time.time() if now is None else now
        return max(0.0, now - self.received)


class _Snapshot:
    def __init__(self, raw_quality=None, view_quality=_VIEW_JPEG_QUALITY):
        self.lock = threading.Lock()
        self._frame = None
        self.raw_quality = int(_RAW_JPEG_QUALITY_DEFAULT if raw_quality is None else raw_quality)
        self.view_quality = int(view_quality)
        self._warned_capture_missing = False
        # 启动占位图：网页 /snapshot.jpg 一加载就能拿到 200（不会显示"连不上"）；首帧到达后自动替换。
        # /raw.jpg 在首帧到达前返回 503，绝不把占位图当净图喂给 YOLO/KLT。
        self.placeholder = None
        try:
            img = np.zeros((_VIEW_SIZE[1], _VIEW_SIZE[0], 3), np.uint8)
            cv2.putText(img, "waiting for window bridge 5568 ...", (430, 540),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (200, 200, 200), 3, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            self.placeholder = buf.tobytes() if ok else None
        except Exception:
            self.placeholder = None

    def update(self, left, state=None, *, show=False, received=None, view=None, compose=None):
        """编码同一帧的净图与合成图并原子发布；返回 True 表示已替换。

        left 是本次 Display 的校正左图，只读使用（净图先编码，之后才可能跑叠层）。
        state 是本次传给 Display 的 state；seq/capture/panes/active/stage 都从它来。
        received 是本帧到达时刻（time.time()）；不传则用现在。
        view/compose 仅用于测试注入合成图；默认由 _compose(left, state, show) 生成。
        """
        try:
            state = state if isinstance(state, dict) else {}
            seq, capture, capture_source = _frame_identity(state)
            panes = state.get("panes") or []
            try:
                n_panes = len(panes)
            except Exception:
                panes, n_panes = [], 0
            if capture is None and not self._warned_capture_missing:
                self._warned_capture_missing = True
                print("[far-snapshot] state 无 t_cap/capture_t/t，capture 记 null (接收 seq=%r)"
                      % (seq,), flush=True)
            received = time.time() if received is None else float(received)

            # 1) 先编码净图（q 可配置）。imencode 不修改 left。
            raw_q = max(1, min(100, int(self.raw_quality)))
            ok, raw_buf = cv2.imencode(".jpg", left, [int(cv2.IMWRITE_JPEG_QUALITY), raw_q])
            if not ok:
                raise ValueError("raw JPEG encode failed")
            raw_jpeg = raw_buf.tobytes()

            # 2) 合成图（给人看）：始终在副本上画，不污染 left / 净图。
            if view is None:
                if compose is not None:
                    view = compose(left, state, show)
                else:
                    view = _compose(left, state, show)
            if view is None:
                view = np.array(left, copy=True)
            if view.shape[1] != _VIEW_SIZE[0] or view.shape[0] != _VIEW_SIZE[1]:
                wide = cv2.resize(view, _VIEW_SIZE, interpolation=cv2.INTER_LINEAR)
            else:
                wide = view
            view_q = max(1, min(100, int(self.view_quality)))
            ok, view_buf = cv2.imencode(".jpg", wide, [int(cv2.IMWRITE_JPEG_QUALITY), view_q])
            if not ok:
                raise ValueError("view JPEG encode failed")

            frame = _Frame(raw_jpeg=raw_jpeg, view_jpeg=view_buf.tobytes(),
                           seq=seq, capture=capture, capture_source=capture_source,
                           received=received, stage=str(state.get("stage") or ""),
                           active=bool(state.get("active")), panes=n_panes,
                           panes_sig=_panes_sig(panes),
                           width=int(left.shape[1]), height=int(left.shape[0]))
            # 3) 单次引用替换：/raw.jpg、/snapshot.jpg、/frame_meta.json 各取完整一帧。
            with self.lock:
                self._frame = frame
            return True
        except Exception as exc:
            print("[far-snapshot] encode failed: %r" % (exc,), flush=True)
            return False

    def get_both(self):
        """同一锁内取 (净图 bytes, 合成图 bytes, _Frame)；无首帧时返回占位/空。"""
        with self.lock:
            frame = self._frame
        if frame is None:
            return None, self.placeholder, None
        return frame.raw_jpeg, frame.view_jpeg, frame

    def get_raw(self):
        """(净图 JPEG bytes 或 None, _Frame 或 None)。首帧前净图为 None。"""
        with self.lock:
            frame = self._frame
        if frame is None or not frame.raw_jpeg:
            return None, None
        return frame.raw_jpeg, frame

    def get_view(self):
        """(合成图 JPEG bytes 或占位图, _Frame 或 None)。"""
        with self.lock:
            frame = self._frame
        if frame is None:
            return self.placeholder, None
        return frame.view_jpeg, frame

    def get(self):
        """旧接口兼容：返回 (合成图 bytes, age)。"""
        data, frame = self.get_view()
        age = None if frame is None else frame.age()
        return data, age

    def meta(self):
        with self.lock:
            frame = self._frame
        if frame is None:
            return {"seq": None, "capture": None, "capture_source": "none",
                    "received": None, "age_ms": None, "stage": "", "active": False,
                    "panes": 0, "panes_sig": None, "width": None, "height": None}
        return {"seq": frame.seq, "capture": frame.capture,
                "capture_source": frame.capture_source,
                "received": frame.received,
                "age_ms": round(frame.age() * 1000.0, 1),
                "stage": frame.stage, "active": frame.active,
                "panes": frame.panes, "panes_sig": frame.panes_sig,
                "width": frame.width, "height": frame.height}


SNAP = _Snapshot()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _cors(self):
        # 网页 8080 用 fetch() 跨端口取图 → 必须有 CORS；旧 gcs_gate 预览同样带这个头
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", _FRAME_EXPOSE_HEADERS)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def _send_bytes(self, code, body, content_type):
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_jpeg(self, data, frame):
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        # 一帧快照的帧号/采集时间/年龄/阶段：四个头总是出现，缺值写空串。
        self.send_header("X-Frame-Seq",
                         "" if frame is None or frame.seq is None else str(frame.seq))
        self.send_header("X-Frame-Capture",
                         "" if frame is None or frame.capture is None
                         else repr(float(frame.capture)))
        self.send_header("X-Frame-Age",
                         "" if frame is None else "%.3f" % frame.age())
        self.send_header("X-Frame-Stage",
                         "" if frame is None else str(frame.stage or ""))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parts = urlsplit(self.path)
        path = parts.path
        query = parse_qs(parts.query, keep_blank_values=True)
        if path == "/frame_meta.json":
            body = json.dumps(SNAP.meta(), ensure_ascii=False).encode("utf-8")
            self._send_bytes(200, body, "application/json; charset=utf-8")
            return
        # 旧 fly_console 的 SNAP_RAW=/snapshot.jpg?src=raw&w=0&q=90：带 src=raw 时按净图返回。
        legacy_raw = (path == "/snapshot.jpg"
                      and str((query.get("src") or [""])[0]).lower() == "raw")
        if path == "/raw.jpg" or legacy_raw:
            data, frame = SNAP.get_raw()
            if not data:
                self._send_bytes(503, b"raw frame not ready\n", "text/plain; charset=utf-8")
                return
            self._send_jpeg(data, frame)
            return
        if path == "/snapshot.jpg":
            # 合成画面（给人看）：保持原样；不含 /raw.jpg 的净图语义。
            data, frame = SNAP.get_view()
            if not data:
                self._send_bytes(503, b"snapshot not ready\n", "text/plain; charset=utf-8")
                return
            self._send_jpeg(data, frame)
            return
        self._send_bytes(404, b"not found\n", "text/plain; charset=utf-8")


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


def _discard_click():
    try:
        os.unlink(_CLICK)
    except Exception:
        pass


def _consume_click(state):
    """数字选窗备用通道：旧控制台在 SELECT 时按数字写 cpmv_click.json。

    请求必须绑定操作员看到的帧：{"pane": N, "seq": 画面 seq, "panes": 窗格数,
    "panes_sig": 窗格签名, "t": 时间}。
    · 同一 seq：check active/stage/panes/签名后点击；
    · seq 只前进了一小段时间（请求 ≤1 s），但当前窗格数量与签名完全一致：
      说明操作员看到的那格和签名仍是同一个目标，按当前第 N 格点击（B 窗口每帧
      更新，数字键从按下到下一帧通常会差 1 帧；严格 seq 相等会让备用通道几乎
      永远失效）。签名不一致仍拒绝并提示重选，绝不按邻格。
    · 旧控制台若未带 panes_sig（只有 pane/seq/panes/t），只在 seq 与窗格数都
      一致时接受；seq 前进时不接受无签名请求。
    """
    req = _read_json(_CLICK)
    if not isinstance(req, dict):
        return None

    def reject():
        _discard_click()
        print(_RESELECT_PROMPT, flush=True)
        return None

    try:
        now = time.time()
        try:
            age = now - float(req.get("t", 0.0))
        except (TypeError, ValueError):
            return reject()
        if not (-1.0 <= age <= _CLICK_MAX_AGE):
            return reject()
        stage = state.get("stage")
        active = bool(state.get("active"))
        panes = state.get("panes") or []
        if not (active and stage == "SELECT" and panes):
            return reject()
        cur_seq = state.get("seq")
        req_seq = req.get("seq")
        if cur_seq is None or req_seq is None:
            return reject()
        exact = (cur_seq == req_seq)
        if not exact:
            # 允许 B 窗口前进一帧的短延迟，但必须有签名、请求要新鲜、序号只能前进
            if (age > 1.0 or req.get("panes_sig") is None
                    or not isinstance(cur_seq, int) or not isinstance(req_seq, int)
                    or cur_seq < req_seq):
                return reject()
        try:
            req_panes = int(req.get("panes"))
        except (TypeError, ValueError):
            return reject()
        if req_panes != len(panes):
            return reject()
        req_sig = req.get("panes_sig")
        if req_sig is not None and str(req_sig) != _panes_sig(panes):
            return reject()
        try:
            n = int(req.get("pane", 0))
        except (TypeError, ValueError):
            return reject()
        if not 1 <= n <= len(panes):
            return reject()
        quad = panes[n - 1].get("raw_quad")
        if quad is None:
            return reject()
        quad = np.asarray(quad, dtype=float)
        x, y = float(quad[:, 0].mean()), float(quad[:, 1].mean())
        cx, cy = int(round(x)), int(round(y))
        if not (0 <= cx < 960 and 0 <= cy < 540):
            print("[far] 窗格 %d 中心 (%.1f,%.1f) 超出画面，忽略" % (n, x, y), flush=True)
            _discard_click()
            return None
        _discard_click()
        if exact:
            print("[far] 数字选窗：窗格 %d 点击回执 -> (%d,%d) seq=%s"
                  % (n, cx, cy, cur_seq), flush=True)
        else:
            print("[far] 数字选窗：请求帧 seq=%s 已前进到 seq=%s，但窗格数/签名一致；"
                  "按当前窗格 %d 点击 -> (%d,%d)" % (req_seq, cur_seq, n, cx, cy),
                  flush=True)
        return [cx, cy]
    except Exception as exc:
        print("[far] 处理点击请求异常: %r" % (exc,), flush=True)
        _discard_click()
        return None


def _compose(left, state, show):
    """网页 8091 合成帧：旧远距框（I/O 实时跟踪）为主；H 打开时额外叠文豪新近端画面。
    文豪自己的近端框/鼠标选窗在 B 窗口（window_live.Display），不依赖网页。
    始终返回新数组，不修改传入的 left（净图用）。"""
    out = np.array(left, copy=True)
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


def _make_call(orig_call, farview):
    """包装 wl.Display.__call__：B 窗口原有逻辑 + 同帧净图/合成图 + 帧绑定状态/数字选窗。

    顺序：先写 state（操作员即将看到的本帧）→ 原子发布同帧快照 → 原 Display（B 窗口
    显示/按键，SELECT 的 waitKey 已被压到 20ms）→ 再写一次 state（同一帧，只刷新 t）
    → 数字选窗校验（seq/窗格签名绑定）。
    """
    def call(self, left, state):
        received = time.time()
        # 1) 先写状态文件：每次显示都写（无 0.1s 节流），控制台读到的就是操作员正在看的帧。
        try:
            _write_json(_NEWSTATE, _state_payload(state, now=received))
        except Exception as exc:
            print("[far] 写新 host 状态失败(忽略): %r" % (exc,), flush=True)
        # 2) 同一帧的净图 + 合成图：先发布，B 窗口随后显示的就是这一帧。
        show = False
        frame = None
        try:
            show = _show_new()
            frame = _compose(left, state, show)
        except Exception as exc:
            print("[far] 合成画面失败(忽略): %r" % (exc,), flush=True)
            frame = np.array(left, copy=True)
        try:
            SNAP.update(left, state, show=show, received=received, view=frame)
            # 旧远距独立窗口：show=False 时 frame 就是“左图+旧框”，直接复用
            if show:
                far_frame = np.array(left, copy=True)
                if _far_advice() is not None:
                    try:
                        from advice_overlay import draw_advice
                        far_frame = draw_advice(far_frame)
                    except Exception:
                        pass
            else:
                far_frame = frame
            farview.show(far_frame)
        except Exception as exc:
            print("[far] 快照/旧远距窗口失败(忽略): %r" % (exc,), flush=True)
        # 3) 先走新 host 自己的 Display：弹出 B 窗口、处理鼠标点击/按键、返回 (click, cancel)
        click, cancel = orig_call(self, left, state)
        # 4) Display 返回后再写一次：seq/stage/panes/panes_sig 仍是本次传入的 state，只刷新 t。
        try:
            _write_json(_NEWSTATE, _state_payload(state))
        except Exception as exc:
            print("[far] 写新 host 状态失败(忽略): %r" % (exc,), flush=True)
        # 5) 鼠标没点、但旧控制台按了数字 → 仅当前帧绑定一致才转成窗格中心等价点击
        if click is None:
            alt = _consume_click(state)
            if alt is not None:
                click = alt
        else:
            _discard_click()
        return click, cancel
    return call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True, help="巡检组 inspection.py")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GLASS_FAR_PREVIEW_PORT", "8091")))
    ap.add_argument("--raw-q", type=int, dest="raw_q",
                    default=int(os.environ.get("GCS_RAW_JPEG_QUALITY", str(_RAW_JPEG_QUALITY_DEFAULT))),
                    help="净图 /raw.jpg 的 JPEG 质量（默认 95，也可用环境变量 GCS_RAW_JPEG_QUALITY）")
    args = ap.parse_args()

    SNAP.raw_quality = max(1, min(100, int(args.raw_q)))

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
    wl.Display.__call__ = _make_call(orig_call, farview)
    httpd = _start_snapshot_server(args.port)
    print("[far-snapshot] http://127.0.0.1:%d/raw.jpg 净图(960x540 q=%d)；"
          "/snapshot.jpg 合成(给人看)；/frame_meta.json 帧元数据；"
          "B 窗口=文豪近端框(鼠标点选)；独立窗口 '%s'=旧远距跟踪"
          % (args.port, SNAP.raw_quality, FAR_TITLE), flush=True)
    try:
        # 5568 隧道重启/瞬断时自动重连（aircraft 侧 window_live 会接受新连接，原授权作废需重开任务）
        startup_fails = 0
        while True:
            try:
                wl.ground(args.plugin)
                break
            except (ConnectionError, OSError, EOFError) as exc:
                print("[far] 5568 连接断开/失败，1.5 s 后自动重连: %r" % (exc,), flush=True)
                time.sleep(1.5)
            except RuntimeError as exc:
                # 冷启动时 torch/Ultralytics 首次 import 偶尔超过插件默认 30 s；
                # 给两次重试机会（缓存已热），其它插件错误照常抛出，不吞掉。
                if "startup_timeout" in str(exc) and startup_fails < 2:
                    startup_fails += 1
                    print("[far] 插件冷启动超时（第 %d 次），2 s 后重试: %s"
                          % (startup_fails, exc), flush=True)
                    time.sleep(2.0)
                    continue
                raise
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
