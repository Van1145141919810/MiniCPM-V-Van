# glass_window —— 单格窗四角插件（2026-12-25 第一版）

给 UAV_vision `tools/window_seed --window-stage inspection.py --window-corners` 用的 `observe(left_bgr, meta)` 实现。

## 文件
| 文件 | 作用 |
|---|---|
| `inspection.py` | 插件入口：`start(context)` / `observe(left_bgr, meta)` / `cancel()` |
| `quad_extract.py` | 轮廓四边形：多档阈值+Canny → 4 点凸四边形 → IoU≥0.5 聚类取面积最大（外框）→ 排序校验 |
| `test_glass_window.py` | 自测：排序/校验/observe 契约（`venv_yolo\Scripts\python.exe glass_window\test_glass_window.py`）|
| `../eval/wlab/eval_glass_quads.py` | 90 对静态玻璃样本上的评测（覆盖率/角点误差/耗时/合并框）|
| `../eval/wlab/eval_glass_static.py` | 第一轮：YOLO 检测层评测（框 vs truth）|

## 做法
1. 轮廓：多档亮度阈值 (40…190) + 4 组 Canny → `RETR_LIST` 轮廓 → `approxPolyDP(0.014·周长)` 恰 4 点且为凸 → 在画面内（角点距边 ≥7 px）。
2. 分组：按四边形 IoU≥0.5 聚类 → 每组取**面积最大**（外框；内圈玻璃边界是它的子集）。
3. YOLO 门控：`yolo26_dsE1280.pt`，**imgsz=640**（960×540 降采样后近距大窗回到训练分布），conf≥0.01；四边形 bbox 与某框 IoU≥0.3 才留。
4. 排序：满足宿主 `_provided_corners` 的和式条件（左 x 和 < 右、上 y 和 < 下）的循环排列中，取左上 x+y 最小那条 → **左上、右上、右下、左下**。
5. 输出 `polygon`（float, 输入图像素）、`boundary="frame_outer"`、`track_id`（上一帧 bbox IoU≥0.3 关联，新号 W###）、`score`（匹配框的 conf）。最多 32 项；无窗 → `[]`；参数/输入不对 → 抛错。

配置环境变量：`GLASS_WEIGHT`（默认 `eval/wlab/weights/yolo26_dsE1280.pt`）、`GLASS_IMGSZ=640`、`GLASS_CONF=0.01`、`GLASS_BOX_IOU=0.3`。

## 第一轮结果（90 对静态玻璃样本，truth = 420 个合格 frame_outer 窗角）
- **覆盖率**：406/420 = **96.7%**（quad IoU≥0.5）（balcony 45/45、small 45/45、open 45/45、grid 103/105、corner 109/120、lobby 59/60）
- **角点误差**（4 角平均欧氏距离）：中位 **0.90 px**、mean 2.29、p90 6.38、**p95 7.18**、max 16.79
  → 首轮目标「中位 ≤1 px」达标；「P95 ≤2 px」**未达**
- 每帧输出 3–12 个四边形（中位 6）；**合并框（一个四边形盖 ≥2 个 truth）6 / 576 = 1.0%**
- **observe 耗时**（含 YOLO + 轮廓）：中位 **40.9 ms**、P95 **60.9 ms**、max 66.7 ms（预热两帧后；首帧冷启动 7.8 s）
  → 首轮「P95 ≤200 ms」达标（静态单帧；连续 ≥5 Hz 还要联调实测）
- 宿主校验：576/576 个输出通过 `make_reply` + `session._provided_corners`（WSL，UV_branch）

## 已知限制
- 未跑通 `run_session.py --window-stage inspection.py` 端到端（宿主 WSL venv 没装 ultralytics；插件在 Windows venv_yolo 下自测）
- 未测连续帧的 `track_id` 稳定 / 有效更新率 / 最长连续成功时长（静态 90 对是独立帧）
- P95 角点误差 7.18 px 未达 2 px 目标；corner 斜视 view 覆盖 90.8% 是最低
- 少量 merged 四边形（6/576）需后续用拆分/拒绝
