# -*- coding: utf-8 -*-
"""offline_yolo_console.py —— 离线版"新交互"演练台（不连飞机、纯键盘模拟）。

流程（和最终控制台一致）：
    I      检测一次 → 出编号候选 #1..#9（按置信度）
    1..9   选中一个 → 锁定（绿框）
    J      合并开关（一樘 / 单窗格），切换后自动重检当前帧
    O      自动接近模拟：逐帧前进 + 跟踪 + 显示"单窗宽/估距"，到阈值自动停
    U      打印"前进 4 米"计划（不真的动）
    N / P  下一帧 / 上一帧（模拟飞机位置）
    Q/Esc  退出

还可以 --auto 跑一段脚本化流程（不需要人按键），用于回归验证：
    python scripts\\offline_yolo_console.py --video v2 --auto "i1o"
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcpv.yolo_finder import YoloFinder, CandidateList, TargetTracker   # noqa: E402

VIDEOS = {
    "v1": r"D:\Desktop\MiniCPM-V-第一阶段评测汇报\演示录像_红点跟踪到交接.mp4",
    "v2": r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45"
          r"\msg\video\2026-12\0e50d472654b29ad67386d2e159340b3.mp4",
}
STOP_WIN_PX = 168       # 单窗宽 ≥168 px ≈ 14 m → 交接（文豪红点发现上限 14 m）
MAX_STEPS = 400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="v1")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--merge", type=int, default=1)
    ap.add_argument("--merge-gap", type=float, default=0.15)
    ap.add_argument("--start", type=float, default=0.45, help="起始位置(0~1)")
    ap.add_argument("--auto", default="", help="脚本化按键序列，如 i1o")
    a = ap.parse_args()

    path = VIDEOS.get(a.video, a.video)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("打不开视频 %s" % path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cur = int(n * a.start)
    print("视频 %s  %d 帧  %.1f fps  起始帧 %d(%.1fs)"
          % (Path(path).name, n, fps, cur, cur / fps))

    print("连接 YOLO 服务…", flush=True)
    t0 = time.time()
    yf = YoloFinder()
    print("就绪（%.1f s）" % (time.time() - t0))

    st = {"merge": bool(a.merge), "cands": None, "tracker": None, "frame": None, "cur": cur}

    def read(i):
        st["cur"] = max(0, min(n - 1, i))
        cap.set(cv2.CAP_PROP_POS_FRAMES, st["cur"])
        ok, f = cap.read()
        st["frame"] = f if ok else None
        return st["frame"]

    def show(cl):
        print("\n候选（%s）：" % ("合并" if st["merge"] else "单窗格"))
        for c in cl.cands:
            print("  #%-2d score %.2f  单窗宽 %4.0f px  估距 %5.1f m  成员 %d"
                  % (c.no, c.score, c.window_width_px(),
                     1566.1488 * 1.5 / max(1.0, c.window_width_px()), len(c.members)))

    def handle(k):
        if k in ("q", "\x1b"):
            return "quit"
        if k == "n":
            read(st["cur"] + 1); print("→ 帧 %d (%.1fs)" % (st["cur"], st["cur"] / fps)); return
        if k == "p":
            read(st["cur"] - 1); print("← 帧 %d (%.1fs)" % (st["cur"], st["cur"] / fps)); return
        if k == "i":
            f = st["frame"] if st["frame"] is not None else read(st["cur"])
            t = time.time()
            r = yf.detect(f, conf=a.conf, merge=st["merge"], merge_gap=a.merge_gap)
            st["cands"] = CandidateList(r, merge=st["merge"], topk=9)
            st["tracker"] = None
            print("\n[I] %d 原始框 / %d 组，服务内 %.0f ms，端到端 %.0f ms"
                  % (len(r["boxes"]), len(r.get("groups") or []), r["ms"],
                     (time.time() - t) * 1000))
            show(st["cands"])
            return
        if k == "j":
            st["merge"] = not st["merge"]
            print("\n[J] 合并 → %s" % ("开" if st["merge"] else "关"))
            if st["frame"] is not None:
                r = yf.detect(st["frame"], conf=a.conf, merge=st["merge"], merge_gap=a.merge_gap)
                st["cands"] = CandidateList(r, merge=st["merge"], topk=9)
                show(st["cands"])
            return
        if k.isdigit() and k != "0":
            no = int(k)
            cl = st["cands"]
            if cl is None or not cl.valid():
                print("\n[数字] 没有有效候选（先按 I）")
                return
            c = cl.get(no)
            if c is None:
                print("\n[数字] 没有 #%d（当前 %d 个）" % (no, len(cl.cands)))
                return
            st["tracker"] = TargetTracker(c.box, c.member_widths)
            tr = st["tracker"]
            print("\n[锁定] #%d score %.2f  单窗宽 %.0f px  估距 %.1f m"
                  % (c.no, c.score, tr.window_width_px(), tr.dist_m()))
            return
        if k == "u":
            tr = st["tracker"]
            if tr is None:
                print("\n[U] 先 I 再按数字锁定")
                return
            print("\n[U] 计划：向机头方向前进 4.0 m（注入 W 2.50 s + 死区 0.3 s）")
            print("    当前单窗宽 %.0f px（估距 %.1f m，仅显示）" % (tr.window_width_px(), tr.dist_m()))
            return
        if k == "o":
            tr = st["tracker"]
            if tr is None:
                print("\n[O] 先 I 再按数字锁定")
                return
            print("\n[O] 自动接近模拟（单窗宽 ≥%d px 自动停，最多 %d 步）…" % (STOP_WIN_PX, MAX_STEPS))
            stopped = "达到最大步数"
            for step in range(MAX_STEPS):
                f = read(st["cur"] + 1)
                if f is None:
                    stopped = "没有画面"
                    break
                r = yf.detect(f, conf=a.conf, merge=st["merge"], merge_gap=a.merge_gap)
                ok = tr.update(r["boxes"])
                w = tr.window_width_px()
                if not ok and tr.lost:
                    stopped = "跟丢（连续 %d 帧没检到）" % tr.missed
                    break
                if w >= STOP_WIN_PX:
                    stopped = "到达交接距离"
                    break
                if step % 20 == 0:
                    print("   帧 %4d t=%5.1fs  单窗宽 %5.0f px  估距 %5.1f m %s"
                          % (st["cur"], st["cur"] / fps, w, tr.dist_m(), "" if ok else "(丢帧保持)"))
            print("\n[O] 停止：%s；最后单窗宽 %.0f px，估距 %.1f m，帧 %d(%.1fs)"
                  % (stopped, tr.window_width_px(), tr.dist_m(), st["cur"], st["cur"] / fps))
            return
        print("\n[?] 未定义按键 %r" % k)

    read(st["cur"])

    if a.auto:
        print("\n=== 脚本化流程：%s ===" % a.auto)
        for ch in a.auto:
            r = handle(ch)
            if r == "quit":
                break
        yf.close(); cap.release()
        return

    print("\n键位： I=检测  1-9=选  J=合并  O=自动接近  U=4m计划  N/P=换帧  Q=退出")
    import msvcrt
    while True:
        if msvcrt.kbhit():
            ch = msvcrt.getch()
            if ch in (b"\x00", b"\xe0"):
                if msvcrt.kbhit():
                    msvcrt.getch()
                continue
            k = ch.decode("ascii", "ignore").lower()
            if handle(k) == "quit":
                break
        time.sleep(0.02)
    yf.close(); cap.release()


if __name__ == "__main__":
    main()
