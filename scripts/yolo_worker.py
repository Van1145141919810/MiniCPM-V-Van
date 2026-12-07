# -*- coding: utf-8 -*-
"""yolo_worker.py —— 常驻 YOLO 服务（跑在 venv_yolo 里），给 fly_console 用。

为什么单独一个进程
    主控制台跑在 mcpv 环境（没有 torch/ultralytics）；YOLO 必须用自己的 venv。
    和 winseg_worker 同一套做法：**TCP + 一行一个 JSON**，模型只加载一次。
    8099 已经被 winseg 占了，这个用 **8098**。

协议
    请求 {"cmd":"ping"}
    请求 {"cmd":"detect","img":"<b64 jpg>","conf":0.20,"imgsz":1280,
          "merge":true,"merge_gap":0.15,"topk":9}
    响应 {"ok":true,"w":1920,"h":1080,"ms":37.2,
          "boxes":[[x1,y1,x2,y2,score],...],      # 原始框（按分数降序）
          "groups":[[x1,y1,x2,y2,[成员下标...]],...]}   # 合并后的窗组
"""
from __future__ import annotations

import base64
import json
import os
import socket
import sys
import time

_REAL = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n", buffering=1)
os.dup2(2, 1)

import cv2                    # noqa: E402
import numpy as np            # noqa: E402

_state = {"m": None, "weights": None}


def _log(*a):
    print("[yolo]", *a, file=sys.stderr, flush=True)


def _load(weights):
    if _state["m"] is not None and _state["weights"] == weights:
        return True
    from ultralytics import YOLO
    t = time.time()
    _state["m"] = YOLO(weights)
    _state["weights"] = weights
    _log("模型加载 %.1fs  %s" % (time.time() - t, weights))
    return True


def group_boxes(boxes, gap=0.15, max_members=12, max_grow=30.0):
    """相邻且尺寸相近的框合并成组（并查集）。返回 [[idx...],...]"""
    n = len(boxes)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    def bbox(ids):
        return (min(boxes[k][0] for k in ids), min(boxes[k][1] for k in ids),
                max(boxes[k][2] for k in ids), max(boxes[k][3] for k in ids))

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            aw, ah = a[2] - a[0], a[3] - a[1]
            bw, bh = b[2] - b[0], b[3] - b[1]
            if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
                continue
            gx = max(0.0, b[0] - a[2], a[0] - b[2])
            gy = max(0.0, b[1] - a[3], a[1] - b[3])
            if gx > gap * min(aw, bw) or gy > gap * min(ah, bh):
                continue
            ia = [k for k in range(n) if find(k) == find(i)]
            ib = [k for k in range(n) if find(k) == find(j)]
            if len(ia) + len(ib) > max_members:
                continue
            ux = bbox(ia + ib)
            area = (ux[2] - ux[0]) * (ux[3] - ux[1])
            mean_area = float(np.mean([(boxes[k][2] - boxes[k][0]) * (boxes[k][3] - boxes[k][1])
                                       for k in ia + ib]))
            if mean_area > 0 and area > max_grow * mean_area:
                continue
            union(i, j)
    groups = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(k)
    return list(groups.values())


def handle(req):
    if req.get("cmd") == "ping":
        return {"ok": True, "loaded": _state["m"] is not None,
                "weights": _state["weights"]}
    if req.get("cmd") != "detect":
        return {"ok": False, "err": "unknown cmd %r" % req.get("cmd")}
    weights = req.get("weights") or _state["weights"]
    if not weights:
        return {"ok": False, "err": "no weights"}
    _load(weights)
    raw = base64.b64decode(req["img"])
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"ok": False, "err": "decode failed"}
    h, w = bgr.shape[:2]
    conf = float(req.get("conf") or 0.20)
    imgsz = int(req.get("imgsz") or 1280)
    t = time.time()
    res = _state["m"].predict(bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    ms = (time.time() - t) * 1000
    boxes = []
    if res.boxes is not None and len(res.boxes):
        xy = res.boxes.xyxy.cpu().numpy()
        cf = res.boxes.conf.cpu().numpy()
        for b, c in zip(xy, cf):
            boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)])
    boxes.sort(key=lambda x: -x[4])
    out = {"ok": True, "w": w, "h": h, "ms": round(ms, 1), "boxes": boxes}
    if req.get("merge"):
        groups = group_boxes(boxes, float(req.get("merge_gap") or 0.15),
                             int(req.get("merge_max_members") or 12),
                             float(req.get("merge_max_grow") or 30.0))
        out["groups"] = []
        for g in groups:
            x1 = min(boxes[k][0] for k in g); y1 = min(boxes[k][1] for k in g)
            x2 = max(boxes[k][2] for k in g); y2 = max(boxes[k][3] for k in g)
            sc = max(boxes[k][4] for k in g)
            out["groups"].append([x1, y1, x2, y2, g, sc])
    out["topk"] = int(req.get("topk") or 9)
    return out


def _serve(conn):
    # ★2026-12-06：原来 makefile(buffering=0) 的 readline() 是**逐字节**读的，
    #   一张 320KB 的 jpeg 请求要 40 万次 syscall → 实测多出 700~800ms。
    #   改成带 1MB 缓冲的读句柄 + sendall 写。
    rf = conn.makefile("rb", buffering=1 << 20)
    try:
        while True:
            line = rf.readline()
            if not line:
                return
            req = json.loads(line.decode("utf-8", "replace"))
            try:
                resp = handle(req)
            except Exception as e:
                resp = {"ok": False, "err": "%s: %s" % (type(e).__name__, e)}
            resp["id"] = req.get("id")
            conn.sendall((json.dumps(resp, ensure_ascii=True) + "\n").encode("utf-8"))
    finally:
        try:
            rf.close()
        except Exception:
            pass


def main():
    port = 8098
    if "--listen" in sys.argv:
        try:
            port = int(sys.argv[sys.argv.index("--listen") + 1])
        except Exception:
            pass
    weights = None
    if "--weights" in sys.argv:
        try:
            weights = sys.argv[sys.argv.index("--weights") + 1]
        except Exception:
            pass
    _log("启动 pid=%d port=%d weights=%s" % (os.getpid(), port, weights))
    if weights:
        try:
            t = time.time(); _load(weights); _log("预热完成 %.1fs" % (time.time() - t))
        except Exception as e:
            _log("预热失败: %s: %s" % (type(e).__name__, e))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(2)
    _log("就绪 127.0.0.1:%d" % port)
    while True:
        conn, addr = srv.accept()
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # 去掉 Nagle 200ms 延迟
        except Exception:
            pass
        _log("客户端 %s" % (addr,))
        try:
            _serve(conn)
        except Exception as e:
            _log("客户端异常: %s" % e)
        finally:
            try:
                conn.close()
            except Exception:
                pass
        _log("客户端断开")


if __name__ == "__main__":
    main()
