# -*- coding: utf-8 -*-
"""_patch_console.py —— 把「YOLO 交互」接进 fly_console.py（一次性脚本，可重复跑）。

做的事：
  1) import 补上 YoloFinder/CandidateList/TargetTracker/write_advice_yolo
  2) 新增 run_yolo_loop()（I / 1-9 / J / O / U 的新逻辑；其余键原样透传）
  3) main() 里加 --legacy / --yolo-weights / --yolo-conf / --offline-video 参数，
     并在非 legacy 时走新循环
  4) 旧路径**完全保留**（--legacy 一键回退）
幂等：已经patch过的标记（YOLO_LOOP_V1）存在就直接退出。
"""
from __future__ import annotations

import io
import re
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "scripts" / "fly_console.py"
MARK = "# ── YOLO_LOOP_V1 ──"

IMPORT_OLD = "from advice_overlay import draw_advice, to_advice_dict, write_advice"
IMPORT_NEW = ("from advice_overlay import draw_advice, to_advice_dict, write_advice, "
              "write_advice_yolo          # ── YOLO_LOOP_V1 ──\n"
              "from mcpv.yolo_finder import YoloFinder, CandidateList, TargetTracker")

LOOP = r'''
# ══════════════════════════════════════════════════════════════════
# 新交互（YOLO）：I 检测 → 1-9 选 → J 合并 → O 自动接近 → U 4m 步进
#   其余键**全部原样透传**给远端（WASD/RF/QE/空格/T/G/M/L/X/Y/回车…）
# ══════════════════════════════════════════════════════════════════
def _yolo_offline_frames(video, start=0.45, step=1):
    """从视频里按步长取帧，模拟"飞机在看"的连续画面。"""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频 %s" % video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    frames = []
    i = int(n * start)
    while i < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        frames.append((i, {"clean": f, "_z": 0.0}))
        i += max(1, step)
    cap.release()
    print("离线素材：%s  %d 帧（%.1f fps）" % (Path(video).name, len(frames), fps))
    return frames, fps


def run_yolo_loop(a, live, moving, flight, keys, yf, offline_frames=None, offline_fps=10.0):
    merge = bool(a.yolo_merge)
    st = {"cands": None, "tracker": None, "sel": None, "idx": 0,
          "frame": None, "t_sel": 0.0}

    def grab():
        if live:
            return grab_frame(live, offline_frames or [], 0)
        k, f = offline_frames[st["idx"] % len(offline_frames)]
        return f["clean"], "帧%d" % k

    def push_advice(ms=None, text=None):
        cl, tr = st["cands"], st["tracker"]
        if cl is None:
            return
        cands = []
        for c in cl.cands:
            cands.append({"no": c.no, "box": c.box, "score": c.score,
                          "kind": "group" if c.members else "win", "n": len(c.members)})
        wpx = tr.window_width_px() if tr is not None else (
            cl.cands[0].window_width_px() if cl.cands else None)
        w, h = 1920, 1080
        if st["frame"] is not None:
            h, w = st["frame"].shape[:2]
        try:
            write_advice_yolo(cands, st["sel"], merge, wpx,
                              (1626.6183 * 1.5 / wpx) if wpx else None,
                              w, h, ms=ms or {"total": cl.ms}, text=text)
        except Exception as e:
            print("[advice] 写失败（忽略）: %s" % e, flush=True)

    def show_cands(cl, title="候选"):
        print("\n▌ %s（%s，%d 个，%.0f ms）" % (
            title, "合并" if merge else "单窗格", len(cl.cands), cl.ms or 0), flush=True)
        for c in cl.cands:
            w = c.window_width_px()
            print("▌   #%-2d score %.2f  单窗宽 %4.0f px  估距 %5.1f m  成员 %d"
                  % (c.no, c.score, w, 1626.6183 * 1.5 / max(1.0, w), len(c.members)), flush=True)
        print("▌   → 按数字键选一个；J 切换合并；其余键照常透传给飞机", flush=True)

    def do_detect(frame, quiet=False):
        r = yf.detect(frame, conf=a.yolo_conf, merge=merge, merge_gap=a.merge_gap)
        st["cands"] = CandidateList(r, merge=merge, topk=9)
        st["sel"], st["tracker"], st["t_sel"] = None, None, 0.0
        if not quiet:
            show_cands(st["cands"])
        push_advice(ms={"total": round(r["ms"], 1)},
                    text="%d 个候选（%s）" % (len(st["cands"].cands),
                                            "合并" if merge else "单窗格"))
        return r

    print("=" * 70)
    print("  飞行控制台（YOLO 版）   模式：%s   注入：%s"
          % ("连飞机" if live else "桌面演练", "**会真的动**" if moving else "只打印(dry-run)"))
    print("  I = 检测出候选    1-9 = 选候选    J = 合并开关    O = 自动接近")
    print("  U = 前进 4 m（原来的）    N/P = 离线换帧    Esc = 退出")
    print("  其余键全部原样转发：WASD / R F / Q E / 空格 / T / G / M / L / X / Y / 回车")
    print("=" * 70, flush=True)

    while True:
        k = keys.get()
        if k is None:
            time.sleep(0.01)
            continue
        if k == "\x1b":
            print("\n▌ 退出控制台（飞机保持当前状态）")
            break
        # ---- I：检测 ----
        if k == "i":
            try:
                img, tag = grab()
            except Exception as e:
                print("\n▌ 取图失败: %s: %s" % (type(e).__name__, e), flush=True)
                continue
            if img is None:
                print("\n▌ 取到空图", flush=True)
                continue
            st["frame"] = img
            t0 = time.time()
            r = do_detect(img)
            print("▌ 看图（%s）端到端 %.0f ms" % (tag, (time.time() - t0) * 1000), flush=True)
            continue
        # ---- 数字：选候选（仅候选有效期内）----
        if k.isdigit() and k != "0":
            cl = st["cands"]
            if cl is None or not cl.valid():
                if cl is not None:
                    print("\n▌ 候选已过期（>%.0f s），重按 I" % CandidateList.TTL, flush=True)
                else:
                    print("\n▌ 还没有候选 —— 先按 I", flush=True)
                continue       # 不转发（数字在远端是"选点"，这里明确拦截）
            no = int(k)
            c = cl.get(no)
            if c is None:
                print("\n▌ 没有 #%d（当前 %d 个候选）" % (no, len(cl.cands)), flush=True)
                continue
            st["sel"] = no
            st["tracker"] = TargetTracker(c.box, c.member_widths)
            st["t_sel"] = time.time()
            tr = st["tracker"]
            print("\n▌ 锁定 #%d  score %.2f  单窗宽 %.0f px  估距 %.1f m"
                  % (no, c.score, tr.window_width_px(), tr.dist_m()), flush=True)
            push_advice(text="锁定 #%d" % no)
            continue
        # ---- J：合并开关 ----
        if k == "j":
            merge = not merge
            print("\n▌ 合并 → %s" % ("开" if merge else "关"), flush=True)
            if st["frame"] is not None:
                do_detect(st["frame"])
            continue
        # ---- U：前进 4 米（沿用原逻辑；有锁定目标时用跟踪框给建议）----
        if k == "u":
            if live and not flight.manual_ok:
                print("\n▌ 现在不是手动段（阶段=%s），不执行" % flight.stage, flush=True)
                continue
            t_fwd = FWD_STEP_M / TELEOP_XY_SPEED
            print("\n▌ 计划：前进 %.1f m（注入 W %.2f s + 死区 %.1f s）"
                  % (FWD_STEP_M, t_fwd, DEADMAN), flush=True)
            tr = st["tracker"]
            if tr is not None:
                print("▌   当前单窗宽 %.0f px（估距 %.1f m，仅参考）"
                      % (tr.window_width_px(), tr.dist_m()), flush=True)
            if not moving:
                print("▌   → dry-run：没有真的发按键", flush=True)
                continue
            stt, kk = flight.burst("w", t_fwd, keypoll=keys.get)
            if stt == "key":
                print("▌   ★ 注入被 %r 打断（已停）" % kk, flush=True)
                if kk and kk != "?":
                    flight.send(kk)
            continue
        # ---- O：自动接近 ----
        if k == "o":
            tr = st["tracker"]
            if tr is None:
                print("\n▌ 先 I 再按数字锁定一个候选", flush=True)
                continue
            if live and not flight.manual_ok:
                print("\n▌ 现在不是手动段（阶段=%s），不执行" % flight.stage, flush=True)
                continue
            print("\n▌ 自动接近开始（单窗宽 ≥%d px 或跟丢/按键即停）" % STOP_WIN_PX, flush=True)
            reason = "达到上限"
            t_start = time.time()
            pushed = 0
            while True:
                kk = keys.get()
                if kk:
                    reason = "按键 %r 中断" % kk
                    if kk != "?" and live:
                        flight.send(kk)
                    break
                if time.time() - t_start > MAX_APPROACH_S:
                    reason = "超时(%.0f s)" % MAX_APPROACH_S
                    break
                try:
                    img, tag = grab()
                except Exception as e:
                    reason = "取图失败: %s" % e
                    break
                if img is None:
                    continue
                st["frame"] = img
                r = yf.detect(img, conf=a.yolo_conf, merge=merge, merge_gap=a.merge_gap)
                ok = tr.update(r["boxes"])
                wpx = tr.window_width_px()
                if not ok and tr.lost:
                    reason = "跟丢（连续 %d 帧）" % tr.missed
                    break
                if wpx >= STOP_WIN_PX:
                    reason = "到达交接距离（单窗宽 %.0f px）" % wpx
                    break
                push_advice(ms={"total": round(r["ms"], 1)}, text="接近中 %.0f px" % wpx)
                if pushed % 10 == 0:
                    print("▌   %s  单窗宽 %5.0f px  估距 %5.1f m"
                          % (tag, wpx, tr.dist_m()), flush=True)
                pushed += 1
                if moving:
                    flight.send("w")
                time.sleep(1.0 / HZ)
            # 松手（死区）让它停住
            if moving:
                time.sleep(DEADMAN)
            print("▌ 自动接近停止：%s；最后单窗宽 %.0f px，估距 %.1f m"
                  % (reason, tr.window_width_px(), tr.dist_m()), flush=True)
            continue
        # ---- 离线换帧 ----
        if k == "n" and not live:
            st["idx"] = (st["idx"] + 1) % len(offline_frames)
            st["frame"] = offline_frames[st["idx"]][1]["clean"]
            print("▌ 换到 %s" % offline_frames[st["idx"]][0], flush=True)
            continue
        if k == "p" and not live:
            st["idx"] = (st["idx"] - 1) % len(offline_frames)
            st["frame"] = offline_frames[st["idx"]][1]["clean"]
            print("▌ 换到 %s" % offline_frames[st["idx"]][0], flush=True)
            continue
        # ---- 其余：一律透传 ----
        if live and k and k != "?":
            flight.send(k)


'''

ARGS = r'''    ap.add_argument("--legacy", action="store_true",
                    help="回到旧的三路融合（SegFormer+GDINO）路径")
    ap.add_argument("--yolo-weights", default=None, help="YOLO 权重（默认 eval/wlab/weights/yolo26_dsE1280.pt）")
    ap.add_argument("--yolo-conf", type=float, default=0.20)
    ap.add_argument("--merge-gap", type=float, default=0.15)
    ap.add_argument("--offline-video", default=None, help="离线素材：mp4（仿真/录像）")
    ap.add_argument("--offline-step", type=int, default=1, help="离线取帧步长")
'''


def main():
    src = P.read_text(encoding="utf-8")
    if MARK in src:
        print("已经 patch 过，跳过")
        return
    # 1) imports
    assert IMPORT_OLD in src, "找不到 advice_overlay import 行"
    src = src.replace(IMPORT_OLD, IMPORT_NEW, 1)
    # 2) 常量
    src = src.replace("MAX_YAW_DEG = 25.0",
                      "MAX_YAW_DEG = 25.0\n\n"
                      "# ── YOLO_LOOP_V1 ── 新交互的阈值\n"
                      "STOP_WIN_PX = 122          # 单窗宽 ≥122 px ≈ 20 m → 交接\n"
                      "MAX_APPROACH_S = 25.0      # 自动接近最长 25 s\n", 1)
    # 3) 插入新循环
    anchor = "def main():"
    assert anchor in src
    src = src.replace(anchor, LOOP + anchor, 1)
    # 4) 参数
    src = src.replace('    ap.add_argument("--remote-cmd", default=None,',
                      ARGS + '    ap.add_argument("--remote-cmd", default=None,', 1)
    # 5) main 里分叉
    branch = '''    a = ap.parse_args()
    live = bool(a.live)                      # 连不连飞机
    moving = bool(a.allow_move) and live     # 会不会真的动

    if not a.legacy:
        off_frames, off_fps = None, 10.0
        if not live:
            if not a.offline_video:
                a.offline_video = r"D:\\Desktop\\MiniCPM-V-第一阶段评测汇报\\演示录像_红点跟踪到交接.mp4"
            off_frames, off_fps = _yolo_offline_frames(a.offline_video, step=a.offline_step)
        print("启动 YOLO 服务（首次约 5 s）…", flush=True)
        t0 = time.time()
        yf = YoloFinder(weights=a.yolo_weights)
        print("YOLO 就绪（%.1f s）\\n" % (time.time() - t0), flush=True)
        flight = Flight(live, remote_cmd=a.remote_cmd)
        flight.start()
        keys = Keys()
        try:
            run_yolo_loop(a, live, moving, flight, keys, yf, off_frames, off_fps)
        finally:
            try:
                yf.close()
            except Exception:
                pass
            flight.close()
        return
'''
    old = '''    a = ap.parse_args()
    live = bool(a.live)                      # 连不连飞机
    moving = bool(a.allow_move) and live     # 会不会真的动
'''
    assert old in src, "找不到 main 里的 live/moving 初始化"
    src = src.replace(old, branch, 1)
    P.write_text(src, encoding="utf-8")
    print("patch 完成：%s（%.1f KB）" % (P, P.stat().st_size / 1024))


if __name__ == "__main__":
    main()
