# -*- coding: utf-8 -*-
"""run_bench_yolo.py —— 一条命令：YOLO 权重 -> 两套基准预测 -> 统一口径评估。

用法:
  python run_bench_yolo.py --weights weights/yolo26_dsA_e8.pt --tag dsA_e8
  python run_bench_yolo.py --weights <pt> --tag final --conf 0.40 --iou 0.50

统一口径（lead 2026-12-05 定）: 匹配 IoU>=0.3；报 recall/precision/n_det，不报 AP；conf 默认 0.25。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

WLAB = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab")
PY = WLAB.parents[1] / "venv_yolo" / "Scripts" / "python.exe"


def run(cmd):
    print("[run]", " ".join(str(c) for c in cmd[1:]), flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or "").strip().splitlines()[-16:]
    print("\n".join(tail))
    if r.returncode != 0:
        print("[stderr]", (r.stderr or "")[-1500:])
    return r.returncode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--dirs", default="ladder,oblique")
    ap.add_argument("--device", default="0")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args(argv)

    w = Path(args.weights)
    if not w.is_absolute():
        w = WLAB / w
    tag = args.tag or w.stem
    py = PY if PY.exists() else Path(sys.executable)
    summary = {"weights": str(w), "tag": tag, "imgsz": args.imgsz, "conf": args.conf,
               "iou": args.iou, "bench": {}}
    for d in [x.strip() for x in args.dirs.split(",") if x.strip()]:
        img_dir = WLAB / "out" / d
        if not img_dir.exists():
            print(f"[skip] 目录不存在: {img_dir}")
            continue
        pred = WLAB / "out" / f"pred_{tag}_{d}.jsonl"
        ec = run([py, WLAB / "yolo_predict.py", "--weights", w, "--images", img_dir,
                  "--imgsz", args.imgsz, "--out", pred, "--device", args.device,
                  "--conf", args.conf, "--iou", args.iou, "--repeat", args.repeat])
        if ec != 0:
            summary["bench"][d] = {"error": f"predict exit={ec}"}
            continue
        evj = WLAB / "out" / f"eval_{tag}_{d}.json"
        run([py, WLAB / "eval_yolo_bench.py", "--pred", pred, "--gt-dir", img_dir,
             "--iou", 0.3, "--conf", args.conf, "--out", evj, "--quiet-rows"])
        if evj.exists():
            e = json.loads(evj.read_text(encoding="utf-8"))
            summary["bench"][d] = {"overall": e["overall"], "by_distance": e["by_distance"]}
            print(f"[{d}] overall {json.dumps(e['overall'], ensure_ascii=False)}")
            for k, v in e["by_distance"].items():
                print(f"   {d} d={k}: GT={v['gt']} n_det={v['n_det']} P={v['precision']} R={v['recall']}")
    out = WLAB / "out" / f"bench_summary_{tag}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done] summary -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
