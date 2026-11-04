# -*- coding: utf-8 -*-
"""全局配置：路径、模型、阈值。

所有"魔法数字"都放这里，改参数不用翻代码。
阈值来自 2026-11-02 的实测（见 docs/02_实测日志）。
"""

from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parents[2]      # 项目根目录
SAMPLES_DIR = ROOT / "data" / "samples"
RESULTS_DIR = ROOT / "data" / "results"

# ---------- VLM ----------
VLM_HOST = "http://127.0.0.1:11434"
VLM_MODEL = "openbmb/minicpm-v4.7:1b"
VLM_TIMEOUT = 600          # 秒；冷启 6~7 s，留足余量
VLM_KEEP_ALIVE = "30m"     # 让模型常驻显存，避免每次重载

VLM_PROMPT = (
    "这是从画面里裁出来的局部。只看画面正中心的红色物体，它属于哪一种？\n"
    "A：贴在白纸或玻璃上的圆形标记\n"
    "B：其他红色物体（管道、砖、招牌、叶子、贴纸、灯）\n"
    "只回答 A 或 B。"
)

# ---------- CV 候选 ----------
CHROMA_MIN = 0.18          # 归一化色度阈值 (R-max(G,B))/(R+G+B)，抗曝光
AREA_MIN = 20              # 候选最小面积（像素）★ 不能设大：7 px 的圆只有 ~38 px²
AREA_MAX_RATIO = 0.03      # 候选最大面积（占全图比例）
CIRC_MIN = 0.55            # 圆度 4πA/P²，1.0 = 正圆（候选门槛，别太高）

# ---------- 候选排序 ----------
# 实测：
#   · 合成集 6 背景 × 6 直径，按 cdiff 排 ⇒ 7 px 也 6/6 全中
#   · 真实 8 张，按 cdiff 排 ⇒ 真点进前三 2/2
#   · 按白底打分排只有 2/6（合成）—— 白底先验不是通用判据
RANK_BY = "cdiff"          # cdiff | circularity | score
USE_WHITE_GATE = False     # True = 只有"浅色底"的候选才送 VLM
CDIFF_MIN = 0.25           # 局部色度对比下限（低于这个不算"孤立红点"）

# ---------- 白底环形带（只作为特征输出，不再当门槛）----------
# score = 环带平均亮度 V̄ - 1.5 × 环带平均饱和度 S̄
# 红点贴白纸：V 高 S 低 ⇒ score 大；红砖/叶子/管道 ⇒ score 小或负
RING_INNER = 1.5           # 环带内径 = 1.5 × 半径
RING_OUTER = 2.6           # 环带外径 = 2.6 × 半径
RING_SCORE_MIN = 100.0     # 判为"浅色底"的经验阈值（仅打标，用于上报）
RING_V_MIN = 150.0         # 环带亮度下限（仅打标，不影响筛除）

# ---------- 性能 ----------# 环形带统计只对圆度最高的前 N 个候选做（否则大图会算几十秒）
MAX_STATS = 80

# ---------- 裁剪 ----------
CROP_SCALE = 2.2           # 裁剪半宽 = 2.2 × 等效直径
CROP_MIN_HALF = 48         # 最小半宽（像素）
CROP_MAX_HALF = 240        # 最大半宽（像素）
CROP_OUT_PX = 384          # 送模型前统一放大到 384×384

# ---------- 相机内参（stereo_calib.yaml，1920×1080 下）----------
CALIB_W, CALIB_H = 1920, 1080
FX, FY = 1579.4559, 1583.6670
CX, CY = 963.9155, 523.9769

# ---------- 相机安装角（VB09 说明书 §1，10-20 手持标定）----------
# 下俯 5.23°、横滚 3.40°、偏航 −0.73°；换相机/改安装后必须重标
CAM_PITCH_DOWN_DEG = 5.23
CAM_ROLL_DEG = 3.40
CAM_YAW_DEG = -0.73

# ---------- 点击 → 飞行 ----------
CLICK_STEP_M = 3.0         # 一次点击默认前进多少米
CLICK_STANDOFF_M = 1.0     # 留出的安全距离（别冲到墙上）
WINDOW_REAL_W_M = 2.0
REQUIRE_ON_WINDOW = False  # True=只认贴在窗户上的红圆（真机时打开）
MARKER_REAL_M = 0.20
MIN_STEP_M = 0.4
MAX_RANGE_M = 80.0      # 用来估距的窗户宽度（实测一次后改）

# ---------- 输出 ----------
MAX_CANDIDATES = 3         # JSON 里最多保留几个
DISPLAY_CANDIDATES = 5     # 界面上最多画几个红点候选         # 最多送 3 个候选给 VLM
VLM_MAX_CHECK = 2          # 最多实际调用 2 次（省时间）
