# -*- coding: utf-8 -*-
"""sim_approach.py —— "45 m 一路靠近" 的仿真：跟踪会不会跟丢 + 距离估计准不准。

做法：用真实立面（win04）按距离连续渲染（例如 45 m → 20 m，每 0.5 m 一帧），
每帧跑 YOLO + 与实时版本同一套跟踪逻辑（IoU/尺度感知关联 + EMA + 连续 3 帧确认），
统计：
  · 首帧选中的"目标窗"这条 track 能否全程不断
  · 中途发生几次 ID 切换 / 有没有丢失
  · 用"框宽 × 1.5 m 窗宽"反算的距离 vs 真实距离，误差多少
输出：out/approach/sim_approach.mp4 + out/approach/sim_approach.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB.parents[1] / "src"))

from lab_common import imread_u, imwrite_u          # noqa: E402
from bench_ladder import make_case, F_PX, WIN_M    # noqa: E402
from track_video import Track, iou, group_boxes    # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(LAB / "weights" / "yolo26_dsE1280.pt"))
    ap.add_argument("--src", default=str(LAB / "data" / "win04_1920.jpg"))
    ap.add_argument("--gt", default=str(LAB / "gt" / "win04_1920.json"))
    ap.add_argument("--d-start", type=float, default=45.0)
    ap.add_argument("--d-end", type=float, default=15.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--max-lost", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--outdir", default=str(LAB / "out" / "approach"))
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    src = imread_u(a.src)
    gtd = json.loads(Path(a.gt).read_text(encoding="utf-8"))["boxes"]
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)

    ds = []
    d = a.d_start
    while d >= a.d_end - 1e-6:
        ds.append(round(d, 2)); d -= a.step

    tracks = []
    rows = []
    target_id = None
    vw = None
    fps = 5.0
    total_loss = 0
    last_target = None

    for fi, dist in enumerate(ds):
        w_px = F_PX * WIN_M / dist
        img, gt, s = make_case(src, gtd, w_px, "sim")
        # 中心附近的真值作为"目标窗"
        ctr = np.array([img.shape[1] / 2.0, img.shape[0] / 2.0])
        if target_id is None and gt:
            target_id = int(np.argmin([np.hypot((b[0] + b[2]) / 2 - ctr[0], (b[1] + b[3]) / 2 - ctr[1]) for b in gt]))
        res = model.predict(img, imgsz=1280, conf=a.conf, device=a.device, verbose=False)[0]
        fresh = []
        if res.boxes is not None and len(res.boxes):
            for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                fresh.append(([float(v) for v in b], float(c)))
        # 关联（与 track_video 相同规则）
        used = set(); pairs = []
        for tr in tracks:
            tb = tr.box
            tw = max(1.0, tb[2] - tb[0]); th = max(1.0, tb[3] - tb[1])
            tcx, tcy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
            best, bi = -1.0, -1
            for j, (b, c) in enumerate(fresh):
                if j in used:
                    continue
                v = iou(tb, b)
                bw = max(1.0, b[2] - b[0]); bh = max(1.0, b[3] - b[1])
                dd = np.hypot((b[0] + b[2]) / 2 - tcx, (b[1] + b[3]) / 2 - tcy)
                ratio = max(bw / tw, tw / bw)
                if v >= 0.3:
                    sc = 1.0 + v
                elif dd <= 0.6 * min(tw, th) and ratio <= 2.0:
                    sc = 0.9
                else:
                    continue
                if sc > best:
                    best, bi = sc, j
            if bi >= 0:
                used.add(bi); pairs.append((tr, bi))
        for tr, bi in pairs:
            tr.update(fresh[bi][0], fresh[bi][1])
        for tr in tracks:
            if not any(tr is t for t, _ in pairs):
                tr.predict()
        for j, (b, c) in enumerate(fresh):
            if j not in used:
                tracks.append(Track(b, c))
        tracks = [t for t in tracks if t.missed <= a.max_lost]

        # 目标 track：离目标窗最近的、已确认的
        tb = gt[target_id] if gt else None
        tgt = None
        if tb:
            tc = np.array([(tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2])
            cands = [t for t in tracks if t.hits >= a.min_hits]
            if cands:
                j = int(np.argmin([np.hypot((t.box[0] + t.box[2]) / 2 - tc[0], (t.box[1] + t.box[3]) / 2 - tc[1]) for t in cands]))
                tgt = cands[j]
        if last_target is not None and tgt is not None and tgt is not last_target:
            total_loss += 1
        if tgt is not None:
            last_target = tgt
        # 距离估计（用目标框宽 × 1.5 m 反算）
        est = None
        if tgt is not None:
            bw = tgt.box[2] - tgt.box[0]
            est = F_PX * WIN_M / max(1.0, bw)
        rows.append({"d_true": dist, "win_px": round(w_px, 1),
                     "n_det": len(fresh), "target_track": (tgt.disp_id if tgt and tgt.disp_id else None),
                     "track_hits": (tgt.hits if tgt else 0), "track_missed": (tgt.missed if tgt else None),
                     "d_est": (round(est, 1) if est else None),
                     "err_pct": (round(100 * (est - dist) / dist, 1) if est else None)})
        # 画一帧
        vis = img.copy()
        for t in tracks:
            if t.hits < a.min_hits:
                continue
            col = (0, 0, 255) if (tgt is not None and t is tgt) else (160, 160, 160)
            cv2.rectangle(vis, (int(t.box[0]), int(t.box[1])), (int(t.box[2]), int(t.box[3])), col, 3)
        cv2.putText(vis, "d=%.1fm  win=%.0fpx  tracks=%d  target_id=%s  est=%s" % (
            dist, w_px, len(tracks), (tgt.disp_id if tgt else None),
            ("%.1fm" % est) if est else "-"), (12, 30), FONT, 0.75, (0, 255, 255), 2)
        if vw is None:
            vw = cv2.VideoWriter(str(outdir / "sim_approach.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
        vw.write(vis)

    if vw:
        vw.release()
    (outdir / "sim_approach.json").write_text(json.dumps(
        {"weights": a.weights, "d_start": a.d_start, "d_end": a.d_end, "step": a.step,
         "conf": a.conf, "id_switches": total_loss, "frames": len(rows), "rows": rows},
        ensure_ascii=False, indent=1), encoding="utf-8")
    ok = [r for r in rows if r["d_est"] is not None]
    print("帧数 %d，目标 track 出现 %d 帧，ID 切换 %d 次" % (len(rows), len(ok), total_loss))
    if ok:
        errs = [abs(r["err_pct"]) for r in ok]
        print("距离估计误差：中位 %.1f%% / 最大 %.1f%%（假设窗宽 1.5 m）"
              % (float(np.median(errs)), max(errs)))
        for r in ok[::max(1, len(ok) // 12)]:
            print("  d真=%5.1f m  窗宽=%5.1f px  est=%5.1f m  err=%+6.1f%%  hits=%d"
                  % (r["d_true"], r["win_px"], r["d_est"], r["err_pct"], r["track_hits"]))
    print("视频 ->", outdir / "sim_approach.mp4")


if __name__ == "__main__":
    main()
