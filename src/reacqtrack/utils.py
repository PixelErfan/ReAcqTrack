from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np

BBox = tuple[float, float, float, float]


def as_bbox(box: Iterable[float]) -> BBox:
    x, y, w, h = [float(v) for v in box]
    return (x, y, max(1.0, w), max(1.0, h))


def clip_bbox(box: Iterable[float], width: int, height: int) -> BBox:
    x, y, w, h = as_bbox(box)
    x1 = max(0.0, min(float(width - 1), x))
    y1 = max(0.0, min(float(height - 1), y))
    x2 = max(x1 + 1.0, min(float(width), x + w))
    y2 = max(y1 + 1.0, min(float(height), y + h))
    return (x1, y1, x2 - x1, y2 - y1)


def bbox_to_int(box: Iterable[float], width: int | None = None, height: int | None = None) -> tuple[int, int, int, int]:
    if width is not None and height is not None:
        box = clip_bbox(box, width, height)
    x, y, w, h = as_bbox(box)
    return int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h)))


def bbox_center(box: Iterable[float]) -> tuple[float, float]:
    x, y, w, h = as_bbox(box)
    return (x + w * 0.5, y + h * 0.5)


def bbox_from_center(cx: float, cy: float, w: float, h: float) -> BBox:
    return (cx - w * 0.5, cy - h * 0.5, max(1.0, w), max(1.0, h))


def bbox_area(box: Iterable[float]) -> float:
    _, _, w, h = as_bbox(box)
    return max(0.0, w) * max(0.0, h)


def intersection_area(a: Iterable[float], b: Iterable[float]) -> float:
    ax, ay, aw, ah = as_bbox(a)
    bx, by, bw, bh = as_bbox(b)
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(a: Iterable[float], b: Iterable[float]) -> float:
    inter = intersection_area(a, b)
    union = bbox_area(a) + bbox_area(b) - inter
    return 0.0 if union <= 0.0 else float(inter / union)


def expand_bbox(box: Iterable[float], factor: float, width: int, height: int) -> BBox:
    x, y, w, h = as_bbox(box)
    cx, cy = bbox_center(box)
    return clip_bbox(bbox_from_center(cx, cy, w * factor, h * factor), width, height)


def bbox_distance(a: Iterable[float], b: Iterable[float]) -> float:
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)
    return float(math.hypot(ax - bx, ay - by))


def extract_roi(frame: np.ndarray, box: Iterable[float]) -> np.ndarray:
    height, width = frame.shape[:2]
    x, y, w, h = bbox_to_int(box, width, height)
    return frame[y : y + h, x : x + w].copy()


def rotated_bbox(center: tuple[float, float], size: tuple[float, float], angle_deg: float) -> tuple[BBox, np.ndarray]:
    rect = (tuple(map(float, center)), tuple(map(float, size)), float(angle_deg))
    pts = cv2.boxPoints(rect)
    x, y, w, h = cv2.boundingRect(pts.astype(np.float32))
    return (float(x), float(y), float(w), float(h)), pts


def draw_box(
    frame: np.ndarray,
    box: Iterable[float],
    color: tuple[int, int, int],
    label: str | None = None,
    thickness: int = 2,
) -> None:
    x, y, w, h = bbox_to_int(box, frame.shape[1], frame.shape[0])
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    if label:
        cv2.putText(
            frame,
            label,
            (x, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )


def apply_motion_blur(frame: np.ndarray, kernel_size: int, angle_deg: float = 0.0) -> np.ndarray:
    if kernel_size <= 1:
        return frame
    kernel_size = int(kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((kernel_size / 2 - 0.5, kernel_size / 2 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (kernel_size, kernel_size))
    kernel /= max(1e-6, float(kernel.sum()))
    return cv2.filter2D(frame, -1, kernel)


def safe_json_float(value: float) -> float:
    if math.isfinite(value):
        return float(value)
    return 0.0
