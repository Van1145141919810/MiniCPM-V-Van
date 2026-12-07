# -*- coding: utf-8 -*-
"""bench_ladder.py —— 45 m 窗户检测：同一立面的"距离阶梯"基准。

做法（物理上可解释）
──────────────────────────────────────────────────────────────
源图 = 1920 宽的真实立面照，已人工核对的窗框真值（gt/*.json，窗口宽 180 px）。
对每个目标距离 d：窗宽应为  w_px = f * 1.50 / d   （f = 1626.6 px，即机载左目）
  · 把整幅立面缩放到 w_px，居中贴到 1920x1080 画布上（其余用模糊背景填充）
  · 真值框同比缩放 + 平移
  · 这样画布尺寸与机载帧一致，模型看到的输入尺寸/缩放比也和真实一致

⚠️ 已知偏差（报告里必须写）：长距离时立面只占画面中间一块，周边没有
   其他楼/树/天空的干扰 → 比真实 45 m 略容易。所以另用真机视频帧做真实域核对。

arms（对照臂）
  seg        SegFormer 语义分割（=当前生产方案的一半）
  gd400      GroundingDINO short=400（=当前生产默认）
  gd800      short=800
  gd400tile  4 块 960x540 平铺各跑 short=400（等效 2 倍分辨率，成本 4 倍）
  cv         src/mcpv/windows.py::find_windows（项目自带传统 CV）

输出
  out/ladder/<name>.jpg        阶梯图
  out/ladder/<name>_gt.json    真值
  out/ladder_results.json      全部框 + 指标 + 耗时
  out/ladder_summary.csv       每 (scale, arm) 一行

用法
  C:\\miniforge3\\envs\\mcpv\\python.exe eval\\wlab\\bench_ladder.py
  ... --dists 20,30,45,60,100 --arms seg,gd400,gd800,gd400tile,cv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(ROOT / "src"))

from lab_common import imread_u, imwrite_u, draw_boxes, save_gt, match, iou   # noqa: E402
from probe_worker import Client, jpeg_b64                                     # noqa: E402

F_PX = 1626.6183          # 1920 校正左目焦距
WIN_M = 1.50              # 一扇窗的名义宽度（居民楼 1.2~1.8）
CANVAS = (1920, 1080)
PROMPT = "window. glass window. glass door. curtain wall."
GD_MIN_SCORE = 0.22       # 生产值
WIN_MIN_SIDE_PX = 30      # 生产值（window_finder.WIN_MIN_SIDE_PX）


def make_case(src1920, gt_boxes, win_target_px, name):
    """把立面缩放到目标窗宽，居中贴进 1920x1080，返回 (bgr, gt_boxes_canvas)。"""
    H0, W0 = src1920.shape[:2]
    w_med = float(np.median([b[2] - b[0] for b in gt_boxes]))
    s = win_target_px / w_med
    nw, nh = int(round(W0 * s)), int(round(H0 * s))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    facade = cv2.resize(src1920, (max(1, nw), max(1, nh)), interpolation=interp)
    CW, CH = CANVAS
    # 背景：天空 + 地面（中性色）。
    # ★2026-12-05 修正：原来用"同一立面的强模糊"当背景 → 背景里仍能看出窗格，
    #   检测器会把它当窗检出，**P 被严重污染**（实测 d045 的 78 个框里 47 个落在这片假窗上）。
    #   现在改成中性天空/地面，画面里只有一处真立面。
    bg = np.zeros((CH, CW, 3), np.uint8)
    horizon = int(CH * 0.78)
    for y in range(CH):
        if y < horizon:
            k = y / max(1, horizon)
            bg[y, :] = (int(214 - 30 * k), int(207 - 26 * k), int(196 - 20 * k))
        else:
            k = (y - horizon) / max(1, CH - horizon)
            bg[y, :] = (int(124 + 32 * k), int(126 + 30 * k), int(126 + 28 * k))
    ox = (CW - nw) // 2
    oy = (CH - nh) // 2
    if nw <= CW and nh <= CH:
        bg[oy:oy + nh, ox:ox + nw] = facade
    else:                                                          # 太大就中心裁剪
        cx0 = max(0, (nw - CW) // 2)
        cy0 = max(0, (nh - CH) // 2)
        bg = facade[cy0:cy0 + CH, cx0:cx0 + CW].copy()
        ox, oy = -cx0, -cy0
    gt = []
    for b in gt_boxes:
        x1, y1, x2, y2 = [b[0] * s + ox, b[1] * s + oy, b[2] * s + ox, b[3] * s + oy]
        if x1 >= 1 and y1 >= 1 and x2 <= CW - 1 and y2 <= CH - 1:
            gt.append([float(x1), float(y1), float(x2), float(y2)])
    return bg, gt, s


def arm_seg(cli, bgr):
    t = time.time()
    r = cli.call({"cmd": "detect", "img": jpeg_b64(bgr), "seg": True, "gdino": False})
    ms = (time.time() - t) * 1000
    blobs = (r.get("seg") or {}).get("blobs") or []
    boxes = [[b[0], b[1], b[0] + b[2], b[1] + b[3], 0.30] for b in blobs]
    return boxes, ms, {"err": (r.get("seg") or {}).get("err")}


def arm_gd(cli, bgr, short):
    t = time.time()
    r = cli.call({"cmd": "detect", "img": jpeg_b64(bgr), "seg": False, "gdino": True,
                  "short": short, "prompts": PROMPT})
    ms = (time.time() - t) * 1000
    raw = (r.get("gdino") or {}).get("boxes") or []
    boxes = []
    for b in raw:
        x1, y1, x2, y2, sc, lab = b[0], b[1], b[2], b[3], b[4], b[5]
        if sc < GD_MIN_SCORE:
            continue
        boxes.append([x1, y1, x2, y2, sc, lab])
    return boxes, ms, {"n_raw": len(raw), "err": (r.get("gdino") or {}).get("err")}


def arm_gd_tile(cli, bgr, tiles=2, short=400):
    """把画面切成 tiles x tiles 小块，各自跑 GDINO，再把框拼回全图坐标。"""
    t = time.time()
    H, W = bgr.shape[:2]
    th, tw = H // tiles, W // tiles
    allb, nraw = [], 0
    for iy in range(tiles):
        for ix in range(tiles):
            sub = bgr[iy * th:(iy + 1) * th, ix * tw:(ix + 1) * tw]
            r = cli.call({"cmd": "detect", "img": jpeg_b64(sub), "seg": False, "gdino": True,
                          "short": short, "prompts": PROMPT})
            raw = (r.get("gdino") or {}).get("boxes") or []
            nraw += len(raw)
            for b in raw:
                if b[4] < GD_MIN_SCORE:
                    continue
                allb.append([b[0] + ix * tw, b[1] + iy * th, b[2] + ix * tw, b[3] + iy * th,
                             b[4], b[5]])
    # 跨块重复框：NMS 合并
    if allb:
        rects = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in allb], dtype=np.float32)
        idx = cv2.dnn.NMSBoxes(rects.tolist(), [b[4] for b in allb], 0.05, 0.55)
        idx = np.array(idx).flatten().tolist() if len(idx) else []
        allb = [allb[i] for i in idx]
    ms = (time.time() - t) * 1000
    return allb, ms, {"n_raw": nraw}


def arm_cv(bgr, min_w=48, min_h=30):
    from mcpv.windows import find_windows
    t = time.time()
    bxs = find_windows(bgr, min_w=min_w, min_h=min_h)
    ms = (time.time() - t) * 1000
    return [[float(x), float(y), float(x + w), float(y + h), 0.5] for (x, y, w, h) in bxs], ms, {}


def arm_cv_scaled(bgr):
    """把 min_w/min_h 按"目标窗宽/180"缩小 —— 检验"传统 CV 是不是只是门槛没调"。

    项目 2026-11-06 的教训：50 m 传统 CV 做不到，实为门槛按近距离调的。
    这里用阶梯已知的窗宽自动换算门槛（这是给 CV 作弊的版本，看它的上限）。
    """
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dists", default="20,30,45,60,100")
    ap.add_argument("--arms", default="seg,gd400,gd800,gd400tile,cv,cv_scaled")
    ap.add_argument("--src", default=str(LAB / "data" / "win04_1920.jpg"))
    ap.add_argument("--gt", default=str(LAB / "gt" / "win04_1920.json"))
    ap.add_argument("--outdir", default=str(LAB / "out" / "ladder"))
    ap.add_argument("--tag", default="win04")
    ap.add_argument("--iou", type=float, default=0.3)
    a = ap.parse_args()

    src = imread_u(a.src)
    gtj = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    gtd = gtj["boxes"]
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    dists = [float(x) for x in a.dists.split(",") if x.strip()]

    # 预先把每个距离的阶梯图做出来
    cases = []
    for d in dists:
        w_px = F_PX * WIN_M / d
        img, gt, s = make_case(src, gtd, w_px, "d%03d" % d)
        name = "%s_d%03d" % (a.tag, int(d))
        imwrite_u(outdir / (name + ".jpg"), img)
        save_gt(outdir / (name + "_gt.json"), {"name": name, "dist_m": d, "win_px": round(w_px, 1),
                                               "scale": round(s, 4), "canvas": list(CANVAS),
                                               "boxes": gt})
        cases.append({"name": name, "dist": d, "win_px": w_px, "img": img, "gt": gt})
        print("[case] %-14s d=%5.1f m  win=%.1f px  scale=%.3f  gt=%d 框"
              % (name, d, w_px, s, len(gt)))

    need_worker = any(x.startswith(("seg", "gd")) for x in arms)
    cli = Client() if need_worker else None
    if cli:
        cli.call({"cmd": "ping"})

    results = []
    for c in cases:
        for arm in arms:
            rec = {"case": c["name"], "dist_m": c["dist"], "win_px": round(c["win_px"], 1),
                   "arm": arm, "n_gt": len(c["gt"])}
            try:
                if arm == "seg":
                    bxs, ms, extra = arm_seg(cli, c["img"])
                    bxs = [b for b in bxs if (b[2] - b[0]) >= WIN_MIN_SIDE_PX and (b[3] - b[1]) >= WIN_MIN_SIDE_PX]
                elif arm == "gd400":
                    bxs, ms, extra = arm_gd(cli, c["img"], 400)
                elif arm == "gd800":
                    bxs, ms, extra = arm_gd(cli, c["img"], 800)
                elif arm == "gd1200":
                    bxs, ms, extra = arm_gd(cli, c["img"], 1200)
                elif arm == "gd400tile":
                    bxs, ms, extra = arm_gd_tile(cli, c["img"], 2, 400)
                elif arm == "cv":
                    bxs, ms, extra = arm_cv(c["img"])
                elif arm == "cv_scaled":
                    # 门槛按窗宽换算：最小窗宽/高 = 目标窗宽的 0.35 倍（假设窗高≈窗宽 0.85）
                    w_px = c["win_px"]
                    bxs, ms, extra = arm_cv(c["img"], min_w=int(max(6, w_px * 0.35)),
                                            min_h=int(max(6, w_px * 0.35 * 0.8)))
                else:
                    continue
                tp, fp, fn, pairs = match(c["gt"], bxs, a.iou)
                rec.update({"ms": round(ms, 1), "n_det": len(bxs), "tp": tp, "fp": fp, "fn": fn,
                            "recall": round(tp / max(1, len(c["gt"])), 3),
                            "precision": round(tp / max(1, len(bxs)), 3),
                            "boxes": [[round(float(v), 1) for v in b[:4]] for b in bxs[:80]]})
                if extra:
                    rec["extra"] = extra
                print("  %-10s %-9s det=%3d tp=%2d fp=%2d fn=%2d  R=%.2f P=%.2f  %7.0f ms"
                      % (c["name"], arm, len(bxs), tp, fp, fn,
                         rec["recall"], rec["precision"], ms))
            except Exception as e:
                rec["error"] = "%s: %s" % (type(e).__name__, e)
                print("  %-10s %-9s ERROR %s" % (c["name"], arm, e))
            results.append(rec)

    if cli:
        cli.close()
    (LAB / "out" / "ladder_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    # CSV
    lines = ["case,dist_m,win_px,arm,n_gt,n_det,tp,fp,fn,recall,precision,ms"]
    for r in results:
        lines.append(",".join(str(r.get(k, "")) for k in
                              ("case", "dist_m", "win_px", "arm", "n_gt", "n_det", "tp", "fp", "fn",
                               "recall", "precision", "ms")))
    (LAB / "out" / "ladder_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n写好 %s" % (LAB / "out" / "ladder_summary.csv"))


if __name__ == "__main__":
    main()
