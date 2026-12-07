# -*- coding: utf-8 -*-
"""final_bench.py —— 多模型在 ladder + oblique 上批量评测，输出「逐距离召回」「逐偏角召回」两张表。

统一口径（lead 定）：IoU>=0.3、conf=0.25；报 recall=TP/|GT|、precision=TP/|det|、n_det；不报 AP。

用法（训练期间用 CPU 推理，避免抢 GPU）:
  python final_bench.py --models A=weights/yolo26_dsA_e15.pt C=weights/yolo26_dsC1280.pt \
      --device cpu --tag cmp_ac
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
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("[stderr]", (r.stderr or "")[-1200:])
    return r.returncode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="逗号分隔 name=path")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--device", default="cpu", help="cpu（训练期间）或 0")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--dirs", default="ladder,oblique")
    args = ap.parse_args(argv)

    models = {}
    for spec in args.models.split(","):
        name, _, rel = spec.partition("=")
        p = Path(rel)
        if not p.is_absolute():
            p = WLAB / rel
        models[name.strip()] = p
    py = PY if PY.exists() else Path(sys.executable)

    results = {}
    for mname, mp in models.items():
        if not mp.exists():
            print(f"[skip] {mname}: 权重不存在 {mp}")
            continue
        results[mname] = {}
        for d in [x.strip() for x in args.dirs.split(",") if x.strip()]:
            img_dir = WLAB / "out" / d
            if not img_dir.exists():
                continue
            pred = WLAB / "out" / f"pred_{args.tag}_{mname}_{d}.jsonl"
            evj = WLAB / "out" / f"eval_{args.tag}_{mname}_{d}.json"
            print(f"[run] {mname} / {d} ...", flush=True)
            run([py, WLAB / "yolo_predict.py", "--weights", mp, "--images", img_dir,
                 "--imgsz", args.imgsz, "--out", pred, "--device", args.device,
                 "--conf", args.conf, "--iou", 0.7, "--repeat", 1])
            run([py, WLAB / "eval_yolo_bench.py", "--pred", pred, "--gt-dir", img_dir,
                 "--iou", args.iou, "--conf", args.conf, "--out", evj, "--quiet-rows"])
            if evj.exists():
                results[mname][d] = json.loads(evj.read_text(encoding="utf-8"))

    def cell(m, d, key, field):
        try:
            return results[m][d][key][field]
        except Exception:
            return None

    dist_keys = {}
    yaw_keys = {}
    odist_keys = {}
    for m in results:
        for k in results[m].get("ladder", {}).get("by_distance", {}):
            dist_keys[float(k)] = str(k)
        for k in results[m].get("oblique", {}).get("by_yaw", {}):
            yaw_keys[float(k)] = str(k)
        for k in results[m].get("oblique", {}).get("by_distance", {}):
            odist_keys[float(k)] = str(k)

    lines = []
    lines.append("## 表1 逐距离召回 Recall（ladder，IoU0.3/conf0.25）")
    hdr = "| 模型 | " + " | ".join(f"d={dist_keys[k]}m" for k in sorted(dist_keys)) + " | n_det合计 |"
    lines.append(hdr)
    lines.append("|" + "---|" * (len(dist_keys) + 2))
    for m in results:
        vals = []
        ndet = 0
        for k in sorted(dist_keys):
            r = cell(m, "ladder", "by_distance", "recall")
            e = results[m].get("ladder", {}).get("by_distance", {})
            v = e.get(dist_keys[k], {})
            vals.append(f"{v.get('recall', float('nan')):.3f}" if v else "-")
            ndet += v.get("n_det", 0)
        lines.append(f"| {m} | " + " | ".join(vals) + f" | {ndet} |")

    lines.append("")
    lines.append("## 表2 逐偏角召回 Recall（oblique，IoU0.3/conf0.25）")
    hdr = "| 模型 | " + " | ".join(f"yaw={yaw_keys[k]}°" for k in sorted(yaw_keys)) + " | 全部 |"
    lines.append(hdr)
    lines.append("|" + "---|" * (len(yaw_keys) + 2))
    for m in results:
        vals = []
        for k in sorted(yaw_keys):
            v = results[m].get("oblique", {}).get("by_yaw", {}).get(yaw_keys[k], {})
            vals.append(f"{v.get('recall', float('nan')):.3f}" if v else "-")
        ov = results[m].get("oblique", {}).get("overall", {})
        lines.append(f"| {m} | " + " | ".join(vals) + f" | {ov.get('recall', float('nan')):.3f} |")

    lines.append("")
    lines.append("## 附表 oblique 逐距离召回")
    hdr = "| 模型 | " + " | ".join(f"d={odist_keys[k]}m" for k in sorted(odist_keys)) + " |"
    lines.append(hdr)
    lines.append("|" + "---|" * (len(odist_keys) + 1))
    for m in results:
        vals = []
        for k in sorted(odist_keys):
            v = results[m].get("oblique", {}).get("by_distance", {}).get(odist_keys[k], {})
            vals.append(f"{v.get('recall', float('nan')):.3f}" if v else "-")
        lines.append(f"| {m} | " + " | ".join(vals) + " |")

    text = "\n".join(lines)
    print("\n" + text + "\n")
    out_txt = WLAB / "out" / f"final_tables_{args.tag}.md"
    out_txt.write_text(text + "\n", encoding="utf-8")
    out_json = WLAB / "out" / f"final_eval_{args.tag}.json"
    out_json.write_text(json.dumps({"conf": args.conf, "iou": args.iou,
                                    "models": {m: str(p) for m, p in models.items()},
                                    "results": results}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"[done] {out_txt}\n[done] {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
