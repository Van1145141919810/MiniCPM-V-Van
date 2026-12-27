# -*- coding: utf-8 -*-
"""onnx_detect.py —— 单类 YOLO26 检测器的轻量 ONNX Runtime 实现（启动快）。

为什么有它：宿主 StageWorker 的插件冷启动限时 15 s。venv_yolo 里 import torch ≈ 6.7 s，
首次 predict（CUDA 初始化 + 预热）≈ 9.4 s，加起来 16–19 s，冷启动会随机 `startup_timeout`。
ONNX Runtime CPU 导入 + 建会话 + 首次推理合计约 1.5–2.5 s，检测结果与 torch 版一致
（见 test_onnx_parity.py）。torch/ultralytics 路径保留为后备：没有 onnxruntime 或 ONNX 文件时自动回退。

只实现检测（框 + 置信度），不做四角提取；四角仍由 quad_extract 完成。
预处理 / 后处理按 ultralytics 8.4.227 的 predict 路径复刻（rect=True 的 auto 最小矩形）：
  960×540 → 长边缩到 640 得 640×360，再按 stride=32 补到 640×384（上下各补 12 行 114）
  → BGR→RGB → /255 → NCHW float32 送入动态形状 ONNX（batch=1, H/W 为 32 的倍数）
  → 输出 (1, 5, N)：4 列 xywh（letterbox 像素）+ 1 列已 sigmoid 的类别分数
  → 置信度过滤 → xywh→xyxy → 逐类（这里只有 1 类）贪心 NMS（iou=0.5, max_det=300）
  → 去 letterbox（减 pad、除 gain）→ 裁到原图大小。
"""
from __future__ import annotations

import numpy as np

PAD_VALUE = 114
IOU_THRESHOLD = 0.5   # ultralytics predict/export 默认值
MAX_DET = 300


def _letterbox(img, imgsz, stride=32):
    """复刻 ultralytics.data.augment.LetterBox(auto=True, scaleup=True, center=True, stride=32)。

    ultralytics 8.4.227 的 predict 默认 rect=True：单张图同样走 auto 最小矩形，
    即把 960×540 变成 384×640（不是 640×640）。导出/推理必须与它一致，否则分数和框会有可见偏差。
    """
    import cv2
    shape = img.shape[:2]  # (h, w)
    r = min(imgsz / shape[0], imgsz / shape[1])
    new_unpad = max(round(shape[1] * r), 1), max(round(shape[0] * r), 1)  # (w, h)
    dw, dh = imgsz - new_unpad[0], imgsz - new_unpad[1]
    dw, dh = dw % stride, dh % stride
    dw /= 2
    dh /= 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(PAD_VALUE,) * 3)
    return out


def _nms(boxes, scores, iou_thr, max_det):
    """纯 numpy 贪心 NMS。boxes: (N,4) xyxy。返回按分数降序的保留下标。"""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


class OnnxWindowDetector:
    """检测接口与 ultralytics 的 YOLO 对象常用部分对齐：detect(img, conf) -> (boxes, confs)。"""

    def __init__(self, onnx_path, imgsz=640, threads=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, sess_options=so,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = int(imgsz)
        self.onnx_path = onnx_path

    @staticmethod
    def _preprocess(img, imgsz):
        padded = _letterbox(img, imgsz)
        blob = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob)

    def detect(self, img_bgr, conf=0.01, iou=IOU_THRESHOLD, max_det=MAX_DET):
        """BGR uint8 HxWx3 → (boxes_xyxy list[list[float]], confs list[float])，按分数降序。"""
        h, w = img_bgr.shape[:2]
        blob = self._preprocess(img_bgr, self.imgsz)
        out = self.session.run(None, {self.input_name: blob})[0]  # (1, 5, N) float32
        pred = np.asarray(out[0], dtype=np.float32)                  # (5, N)
        in_h, in_w = blob.shape[2], blob.shape[3]
        gain = min(in_h / h, in_w / w)
        pad_x, pad_y = (in_w - w * gain) / 2, (in_h - h * gain) / 2
        scores = pred[4]
        keep = scores >= conf
        if not np.any(keep):
            return [], []
        b = pred[:4, keep].T.copy()                                  # (N, 4) cx,cy,w,h
        s = scores[keep].astype(np.float32)
        xyxy = np.empty_like(b)
        xyxy[:, 0] = b[:, 0] - b[:, 2] / 2
        xyxy[:, 1] = b[:, 1] - b[:, 3] / 2
        xyxy[:, 2] = b[:, 0] + b[:, 2] / 2
        xyxy[:, 3] = b[:, 1] + b[:, 3] / 2
        idx = _nms(xyxy, s, iou, max_det)
        xyxy, s = xyxy[idx], s[idx]
        # 去 letterbox：先减 pad，再除 gain；等价于 ultralytics scale_boxes 的 (boxes - pad) / gain
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_x) / gain
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_y) / gain
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        return xyxy.astype(float).tolist(), s.astype(float).tolist()

    # 兼容 YOLO.predict(...)[0].boxes 的极简替身，让 start() 的预热代码只需换一个接口
    def warmup(self, img_bgr, conf=0.01):
        return self.detect(np.ascontiguousarray(img_bgr), conf=conf)
