from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import cv2
import numpy as np

from .utils import (
    BBox,
    as_bbox,
    bbox_center,
    bbox_distance,
    bbox_from_center,
    bbox_iou,
    bbox_to_int,
    clip_bbox,
    expand_bbox,
    extract_roi,
)


@dataclass
class TrackerConfig:
    accept_threshold: float = 0.45
    update_threshold: float = 0.58
    lost_expand: float = 4.8
    search_expand: float = 2.7
    max_template_side: int = 78
    template_scales: tuple[float, ...] = (0.62, 0.74, 0.86, 0.98, 1.12, 1.28, 1.48, 1.72, 2.0, 2.32)
    histogram_bins: tuple[int, int] = (30, 32)
    history: int = 65
    max_memories: int = 12
    memory_min_interval: int = 4
    memory_min_confidence: float = 0.68
    blacklist_ttl: int = 7
    debug: bool = False


@dataclass
class TrackResult:
    bbox: BBox
    confidence: float
    state: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


class TrackerState(str, Enum):
    TRACKING = "TRACKING"
    PARTIAL_OCCLUSION = "PARTIAL_OCCLUSION"
    FULL_OCCLUSION = "FULL_OCCLUSION"
    SHORT_TERM_LOST = "SHORT_TERM_LOST"
    GLOBAL_REID = "GLOBAL_REID"
    RECOVERED = "RECOVERED"


@dataclass
class AppearanceMemory:
    template: np.ndarray
    hist: np.ndarray
    descriptors: np.ndarray | None
    edge_signature: np.ndarray
    bbox: BBox
    scale: tuple[float, float]
    motion_direction: np.ndarray
    confidence: float
    frame_index: int


@dataclass
class BlacklistedRegion:
    bbox: BBox
    ttl: int
    reason: str


class ReAcqTracker:
    """Classical single-object tracker designed for hard occlusion and re-entry.

    The implementation intentionally avoids learned features. It fuses a constant-velocity
    Kalman filter, sparse optical flow, HSV histogram re-identification, CamShift-style
    backprojection candidates, and multi-scale template matching.
    """

    def __init__(self, config: TrackerConfig | None = None):
        self.config = config or TrackerConfig()
        self.initialized = False
        self.frame_size: tuple[int, int] | None = None
        self.bbox: BBox | None = None
        self.prev_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.hist: np.ndarray | None = None
        self.template: np.ndarray | None = None
        self.anchor_descriptors: np.ndarray | None = None
        self.kalman: cv2.KalmanFilter | None = None
        self.bg = cv2.createBackgroundSubtractorMOG2(history=self.config.history, varThreshold=36, detectShadows=False)
        self.orb = cv2.ORB_create(nfeatures=180, scaleFactor=1.2, nlevels=4, edgeThreshold=8, fastThreshold=7)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.lost_count = 0
        self.frame_index = 0
        self.aspect_ratio = 1.0
        self.state = TrackerState.TRACKING
        self.memory_bank: list[AppearanceMemory] = []
        self.blacklist: list[BlacklistedRegion] = []
        self.motion_direction = np.zeros(2, dtype=np.float32)
        self.last_reliable_bbox: BBox | None = None
        self.last_memory_frame = -10_000

    def initialize(self, frame: np.ndarray, bbox: BBox | list[float] | tuple[float, ...]) -> None:
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        self.bbox = clip_bbox(bbox, width, height)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.prev_gray = gray
        self.hist = self._compute_hist(frame, self.bbox)
        self.template = self._make_template(gray, self.bbox)
        self.anchor_descriptors = self._orb_descriptors(gray, self.bbox)
        self.points = self._detect_points(gray, self.bbox)
        self.kalman = self._create_kalman(self.bbox)
        self.aspect_ratio = max(0.2, self.bbox[2] / max(1.0, self.bbox[3]))
        self.state = TrackerState.TRACKING
        self.motion_direction = np.zeros(2, dtype=np.float32)
        self.last_reliable_bbox = self.bbox
        self.memory_bank = []
        self.blacklist = []
        self._store_memory(frame, gray, self.bbox, confidence=1.0, force=True)
        self.bg.apply(frame, learningRate=0.15)
        self.lost_count = 0
        self.frame_index = 0
        self.initialized = True

    def update(self, frame: np.ndarray) -> TrackResult:
        if not self.initialized or self.bbox is None or self.prev_gray is None or self.kalman is None:
            raise RuntimeError("Tracker must be initialized before calling update().")

        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self._expire_blacklist()
        state_before = self.state
        state_params = self._state_params()
        prediction = self._predict()
        search_factor = float(state_params["search_expand"]) + 0.18 * min(self.lost_count, 4)
        search = expand_bbox(prediction, search_factor, width, height)

        flow_bbox, flow_conf, next_points = self._flow_candidate(gray)
        candidates: list[dict[str, Any]] = [{"source": "kalman", "bbox": prediction, "raw": 0.22}]
        if flow_bbox is not None:
            candidates.append({"source": "flow", "bbox": flow_bbox, "raw": flow_conf})
        candidates.extend(self._histogram_candidates(hsv, search, prediction))
        candidates.extend(self._template_candidates(gray, search))
        candidates.extend(self._foreground_candidates(frame, search, prediction))
        candidates.extend(self._refined_candidates(frame, candidates))

        scored = [self._score_candidate(frame, gray, c, prediction, flow_bbox) for c in candidates]
        scored.sort(key=lambda item: item["score"], reverse=True)
        best = scored[0]

        accepted = best["score"] >= float(state_params["accept_threshold"]) and self._measurement_is_reliable(best, state_params)
        was_lost = self.lost_count > 0
        if accepted:
            corrected = self._correct(best["bbox"])
            output_bbox = self._blend_boxes(best["bbox"], corrected, alpha=0.82)
            output_bbox = clip_bbox(output_bbox, width, height)
            should_snap = self.lost_count >= 4 or (
                best["source"] != "flow"
                and float(best.get("occlusion", 0.0)) > 0.20
                and float(best.get("color", 0.0)) > 0.48
            )
            if should_snap:
                snapped_bbox = self._snap_to_color_extent(frame, output_bbox)
                if snapped_bbox is not None:
                    output_bbox = snapped_bbox
                    corrected = self._correct(output_bbox)
                    output_bbox = self._blend_boxes(output_bbox, corrected, alpha=0.90)
                    output_bbox = clip_bbox(output_bbox, width, height)
            self._update_motion_direction(self.bbox, output_bbox)
            self.bbox = output_bbox
            next_state = self._transition_after_accept(best, was_lost)
            if (
                bool(state_params["allow_update"])
                and next_state in {TrackerState.TRACKING, TrackerState.RECOVERED}
                and best["score"] >= float(state_params["update_threshold"])
                and self._appearance_is_reliable(best)
            ):
                self._update_appearance(frame, gray, output_bbox)
                self._store_memory(frame, gray, output_bbox, confidence=float(best["score"]))
                self.last_reliable_bbox = output_bbox
                self.lost_count = 0
                self.state = next_state
            else:
                self.lost_count = max(0, self.lost_count - 1)
                self.state = next_state
        else:
            self._blacklist_rejected_candidate(best)
            output_bbox = clip_bbox(prediction, width, height)
            self.bbox = output_bbox
            self.lost_count += 1
            self.state = self._transition_after_reject(best)

        if accepted and next_points is not None and len(next_points) >= 6:
            self.points = next_points.reshape(-1, 1, 2).astype(np.float32)
        elif accepted:
            self.points = self._detect_points(gray, self.bbox)
        else:
            self.points = None

        self.prev_gray = gray
        self.bg.apply(frame, learningRate=0.006 if accepted else 0.0)
        self.frame_index += 1

        diagnostics = {
            "state_before": state_before.value,
            "best_source": best["source"],
            "candidate_count": len(candidates),
            "lost_count": self.lost_count,
            "memory_count": len(self.memory_bank),
            "blacklist_count": len(self.blacklist),
            "top_scores": [
                {
                    "source": item["source"],
                    "score": round(float(item["score"]), 3),
                    "color": round(float(item["color"]), 3),
                    "template": round(float(item["template"]), 3),
                    "orb": round(float(item["orb"]), 3),
                    "edge": round(float(item["edge"]), 3),
                    "memory": round(float(item["memory"]), 3),
                    "motion": round(float(item["motion"]), 3),
                    "occlusion": round(float(item["occlusion"]), 3),
                    "blacklist": round(float(item["blacklist"]), 3),
                }
                for item in scored[:4]
            ],
        }
        return TrackResult(output_bbox, float(best["score"]), self.state.value, diagnostics)

    def _create_kalman(self, bbox: BBox) -> cv2.KalmanFilter:
        kalman = cv2.KalmanFilter(8, 4)
        kalman.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            np.float32,
        )
        kalman.measurementMatrix = np.zeros((4, 8), np.float32)
        kalman.measurementMatrix[0, 0] = 1
        kalman.measurementMatrix[1, 1] = 1
        kalman.measurementMatrix[2, 2] = 1
        kalman.measurementMatrix[3, 3] = 1
        kalman.processNoiseCov = np.diag([0.03, 0.03, 0.015, 0.015, 0.42, 0.42, 0.08, 0.08]).astype(np.float32)
        kalman.measurementNoiseCov = np.diag([0.45, 0.45, 0.35, 0.35]).astype(np.float32)
        kalman.errorCovPost = np.eye(8, dtype=np.float32)
        x, y, w, h = as_bbox(bbox)
        measurement = np.array([[x], [y], [w], [h], [0], [0], [0], [0]], np.float32)
        kalman.statePre = measurement.copy()
        kalman.statePost = measurement.copy()
        return kalman

    def _predict(self) -> BBox:
        assert self.kalman is not None and self.frame_size is not None
        width, height = self.frame_size
        pred = self.kalman.predict()
        x, y, w, h = [float(pred[i, 0]) for i in range(4)]
        w = float(np.clip(w, 8, width * 0.65))
        h = float(np.clip(h, 8, height * 0.65))
        return clip_bbox((x, y, w, h), width, height)

    def _correct(self, bbox: BBox) -> BBox:
        assert self.kalman is not None and self.frame_size is not None
        width, height = self.frame_size
        x, y, w, h = clip_bbox(bbox, width, height)
        corrected = self.kalman.correct(np.array([[x], [y], [w], [h]], np.float32))
        return clip_bbox(tuple(float(corrected[i, 0]) for i in range(4)), width, height)

    def _flow_candidate(self, gray: np.ndarray) -> tuple[BBox | None, float, np.ndarray | None]:
        if self.prev_gray is None or self.points is None or len(self.points) < 5 or self.bbox is None or self.frame_size is None:
            return None, 0.0, None
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01),
        )
        if next_pts is None or status is None:
            return None, 0.0, None
        good_old = self.points[status.flatten() == 1].reshape(-1, 2)
        good_new = next_pts[status.flatten() == 1].reshape(-1, 2)
        if len(good_new) < 5:
            return None, 0.0, None
        delta = np.median(good_new - good_old, axis=0)
        residuals = np.linalg.norm((good_new - good_old) - delta, axis=1)
        residual = float(np.median(residuals)) if len(residuals) else 8.0
        x, y, w, h = as_bbox(self.bbox)
        bbox = (x + float(delta[0]), y + float(delta[1]), w, h)
        track_ratio = len(good_new) / max(1.0, len(self.points))
        confidence = float(np.clip(0.35 + 0.50 * track_ratio - 0.025 * residual, 0.0, 0.86))
        width, height = self.frame_size
        return clip_bbox(bbox, width, height), confidence, good_new

    def _histogram_candidates(self, hsv: np.ndarray, search: BBox, prediction: BBox) -> list[dict[str, Any]]:
        if self.hist is None:
            return []
        height, width = hsv.shape[:2]
        x, y, w, h = bbox_to_int(search, width, height)
        search_hsv = hsv[y : y + h, x : x + w]
        backproj = cv2.calcBackProject([search_hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        backproj = cv2.GaussianBlur(backproj, (7, 7), 0)
        candidates: list[dict[str, Any]] = []

        px, py, pw, ph = bbox_to_int(prediction, width, height)
        local_window = (
            max(0, px - x),
            max(0, py - y),
            min(w - max(0, px - x), pw),
            min(h - max(0, py - y), ph),
        )
        if local_window[2] > 4 and local_window[3] > 4:
            try:
                _rotated, cam_window = cv2.CamShift(backproj, local_window, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 1))
                cx, cy, cw, ch = cam_window
                if cw > 5 and ch > 5:
                    candidates.append({"source": "hist-camshift", "bbox": clip_bbox((x + cx, y + cy, cw, ch), width, height), "raw": 0.55})
            except cv2.error:
                pass

        threshold_value = max(30, float(np.percentile(backproj, 88)))
        mask = (backproj >= threshold_value).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 28:
                continue
            cx, cy, cw, ch = cv2.boundingRect(contour)
            pad = 4
            box = clip_bbox((x + cx - pad, y + cy - pad, cw + 2 * pad, ch + 2 * pad), width, height)
            candidates.append({"source": "hist-component", "bbox": box, "raw": min(0.82, area / max(1.0, w * h))})
        return candidates

    def _template_candidates(self, gray: np.ndarray, search: BBox) -> list[dict[str, Any]]:
        if self.template is None or self.frame_size is None:
            return []
        height, width = gray.shape[:2]
        sx, sy, sw, sh = bbox_to_int(search, width, height)
        search_img = gray[sy : sy + sh, sx : sx + sw]
        if search_img.size == 0:
            return []
        candidates: list[dict[str, Any]] = []
        for scale in self.config.template_scales:
            tw = max(8, int(round(self.template.shape[1] * scale)))
            th = max(8, int(round(self.template.shape[0] * scale)))
            if tw >= sw or th >= sh:
                continue
            template = cv2.resize(self.template, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            result = cv2.matchTemplate(search_img, template, cv2.TM_CCOEFF_NORMED)
            for max_val, max_loc in self._top_template_peaks(result, limit=3):
                score = float((max_val + 1.0) * 0.5)
                if score < 0.45:
                    continue
                candidates.append(
                    {
                        "source": "template",
                        "bbox": clip_bbox((sx + max_loc[0], sy + max_loc[1], tw, th), width, height),
                        "raw": score,
                    }
                )
        candidates.sort(key=lambda item: float(item["raw"]), reverse=True)
        unique: list[dict[str, Any]] = []
        for candidate in candidates:
            if all(bbox_iou(candidate["bbox"], existing["bbox"]) < 0.55 for existing in unique):
                unique.append(candidate)
            if len(unique) >= 8:
                break
        return unique

    def _top_template_peaks(self, result: np.ndarray, limit: int) -> list[tuple[float, tuple[int, int]]]:
        if result.size == 0:
            return []
        work = result.copy()
        peaks: list[tuple[float, tuple[int, int]]] = []
        radius = max(4, int(round(min(result.shape[:2]) * 0.06)))
        for _ in range(limit):
            _, max_val, _, max_loc = cv2.minMaxLoc(work)
            if not np.isfinite(max_val):
                break
            peaks.append((float(max_val), max_loc))
            x, y = max_loc
            x1, y1 = max(0, x - radius), max(0, y - radius)
            x2, y2 = min(work.shape[1], x + radius + 1), min(work.shape[0], y + radius + 1)
            work[y1:y2, x1:x2] = -1.0
        return peaks

    def _foreground_candidates(self, frame: np.ndarray, search: BBox, prediction: BBox) -> list[dict[str, Any]]:
        if self.frame_index < 3 or self.frame_size is None:
            return []
        width, height = self.frame_size
        mask = self.bg.apply(frame, learningRate=0.0)
        x, y, w, h = bbox_to_int(search, width, height)
        roi = mask[y : y + h, x : x + w]
        if roi.size == 0:
            return []
        roi = cv2.medianBlur(roi, 5)
        _, roi = cv2.threshold(roi, 180, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pred_area = max(1.0, prediction[2] * prediction[3])
        candidates = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
            area = cv2.contourArea(contour)
            if area < 0.12 * pred_area or area > 3.2 * pred_area:
                continue
            cx, cy, cw, ch = cv2.boundingRect(contour)
            candidates.append({"source": "foreground", "bbox": clip_bbox((x + cx, y + cy, cw, ch), width, height), "raw": min(0.75, area / pred_area)})
        return candidates

    def _state_params(self) -> dict[str, float | bool]:
        params: dict[TrackerState, dict[str, float | bool]] = {
            TrackerState.TRACKING: {
                "search_expand": self.config.search_expand,
                "accept_threshold": 0.45,
                "update_threshold": 0.60,
                "motion_floor": 0.0,
                "scale_log_limit": 0.95,
                "allow_update": True,
            },
            TrackerState.PARTIAL_OCCLUSION: {
                "search_expand": 3.2,
                "accept_threshold": 0.52,
                "update_threshold": 0.76,
                "motion_floor": 0.90,
                "scale_log_limit": 0.52,
                "allow_update": False,
            },
            TrackerState.FULL_OCCLUSION: {
                "search_expand": 3.8,
                "accept_threshold": 0.62,
                "update_threshold": 0.84,
                "motion_floor": 0.82,
                "scale_log_limit": 0.65,
                "allow_update": False,
            },
            TrackerState.SHORT_TERM_LOST: {
                "search_expand": 4.3,
                "accept_threshold": 0.58,
                "update_threshold": 0.80,
                "motion_floor": 0.84,
                "scale_log_limit": 0.72,
                "allow_update": False,
            },
            TrackerState.GLOBAL_REID: {
                "search_expand": self.config.lost_expand,
                "accept_threshold": 0.66,
                "update_threshold": 0.82,
                "motion_floor": 0.0,
                "scale_log_limit": 1.15,
                "allow_update": False,
            },
            TrackerState.RECOVERED: {
                "search_expand": 3.1,
                "accept_threshold": 0.50,
                "update_threshold": 0.70,
                "motion_floor": 0.86,
                "scale_log_limit": 0.82,
                "allow_update": False,
            },
        }
        return params[self.state]

    def _transition_after_accept(self, best: dict[str, Any], was_lost: bool) -> TrackerState:
        occlusion = float(best.get("occlusion", 0.0))
        if was_lost and float(best.get("score", 0.0)) >= 0.58:
            return TrackerState.RECOVERED
        if occlusion >= 0.45:
            return TrackerState.FULL_OCCLUSION
        if occlusion >= 0.18 or float(best.get("color", 0.0)) < 0.36:
            return TrackerState.PARTIAL_OCCLUSION
        if self.state == TrackerState.RECOVERED:
            return TrackerState.TRACKING
        return TrackerState.TRACKING

    def _transition_after_reject(self, best: dict[str, Any]) -> TrackerState:
        occlusion = float(best.get("occlusion", 0.0))
        if occlusion >= 0.42 or self.state == TrackerState.FULL_OCCLUSION:
            return TrackerState.FULL_OCCLUSION if self.lost_count < 5 else TrackerState.GLOBAL_REID
        if self.lost_count <= 3:
            return TrackerState.SHORT_TERM_LOST
        return TrackerState.GLOBAL_REID

    def _expire_blacklist(self) -> None:
        kept = []
        for item in self.blacklist:
            item.ttl -= 1
            if item.ttl > 0:
                kept.append(item)
        self.blacklist = kept

    def _blacklist_overlap(self, bbox: BBox) -> float:
        if not self.blacklist:
            return 0.0
        return max((bbox_iou(bbox, item.bbox) for item in self.blacklist), default=0.0)

    def _blacklist_rejected_candidate(self, candidate: dict[str, Any]) -> None:
        if candidate.get("source") == "kalman":
            return
        motion = float(candidate.get("motion", 1.0))
        color = float(candidate.get("color", 1.0))
        orb = float(candidate.get("orb", 1.0))
        shape = float(candidate.get("shape", 1.0))
        scale = float(candidate.get("scale", 1.0))
        reasons = []
        if motion < 0.76:
            reasons.append("motion")
        if color < 0.28:
            reasons.append("color")
        if orb < 0.22:
            reasons.append("orb")
        if shape < 0.22 or scale < 0.24:
            reasons.append("shape")
        if not reasons:
            return
        bbox = candidate["bbox"]
        self.blacklist = [item for item in self.blacklist if bbox_iou(item.bbox, bbox) < 0.45]
        self.blacklist.append(BlacklistedRegion(bbox=bbox, ttl=self.config.blacklist_ttl, reason="+".join(reasons)))

    def _refined_candidates(self, frame: np.ndarray, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        refined = []
        for candidate in candidates:
            if candidate["source"] not in {"flow", "kalman", "template"}:
                continue
            bbox = self._refine_with_histogram(frame, candidate["bbox"])
            if bbox is None:
                continue
            if bbox_iou(bbox, candidate["bbox"]) > 0.92:
                continue
            refined.append(
                {
                    "source": f"{candidate['source']}-refined",
                    "bbox": bbox,
                    "raw": min(0.9, float(candidate.get("raw", 0.0)) + 0.08),
                }
            )
        return refined

    def _snap_to_color_extent(self, frame: np.ndarray, bbox: BBox) -> BBox | None:
        if self.hist is None or self.frame_size is None:
            return None
        width, height = self.frame_size
        search = expand_bbox(bbox, 2.15, width, height)
        x, y, w, h = bbox_to_int(search, width, height)
        if w < 10 or h < 10:
            return None

        hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        saturation_mask = ((hsv[..., 1] > 38) & (hsv[..., 2] > 55)).astype(np.uint8) * 255
        backproj = cv2.bitwise_and(backproj, saturation_mask)
        backproj = cv2.GaussianBlur(backproj, (5, 5), 0)
        threshold_value = max(1, float(np.percentile(backproj[backproj > 0], 68)) if np.any(backproj > 0) else 255)
        mask = (backproj >= threshold_value).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        original_center = bbox_center(bbox)
        original_area = max(1.0, bbox[2] * bbox[3])
        expected_ratio = self.aspect_ratio
        best: BBox | None = None
        best_score = -1.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < max(35.0, original_area * 0.10):
                continue
            cx, cy, cw, ch = cv2.boundingRect(contour)
            pad_x = max(3, int(round(cw * 0.08)))
            pad_y = max(3, int(round(ch * 0.16)))
            candidate = clip_bbox((x + cx - pad_x, y + cy - pad_y, cw + 2 * pad_x, ch + 2 * pad_y), width, height)
            ccx, ccy = bbox_center(candidate)
            distance = math.hypot(ccx - original_center[0], ccy - original_center[1])
            ratio = candidate[2] / max(1.0, candidate[3])
            ratio_score = math.exp(-abs(math.log(max(0.1, ratio) / max(0.1, expected_ratio))))
            area_score = min(1.0, area / original_area)
            score = area_score * 0.48 + ratio_score * 0.30 + math.exp(-distance / max(8.0, math.hypot(bbox[2], bbox[3]))) * 0.22
            if score > best_score:
                best_score = score
                best = candidate

        if best is None or best_score < 0.33:
            return None
        if self._hist_similarity(frame, best) < 0.38:
            return None
        if self._line_occlusion_fraction(frame, best) > 0.35:
            return None
        return self._blend_boxes(best, bbox, alpha=0.72)

    def _refine_with_histogram(self, frame: np.ndarray, bbox: BBox) -> BBox | None:
        if self.hist is None or self.frame_size is None:
            return None
        width, height = self.frame_size
        search = expand_bbox(bbox, 1.18, width, height)
        x, y, w, h = bbox_to_int(search, width, height)
        if w < 8 or h < 8:
            return None
        hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        backproj = cv2.GaussianBlur(backproj, (5, 5), 0)
        threshold_value = max(35, float(np.percentile(backproj, 86)))
        mask = (backproj >= threshold_value).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        original_center = bbox_center(bbox)
        original_area = max(1.0, bbox[2] * bbox[3])
        best_box = None
        best_score = -1.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < max(18.0, original_area * 0.035):
                continue
            cx, cy, cw, ch = cv2.boundingRect(contour)
            candidate = clip_bbox((x + cx - 4, y + cy - 4, cw + 8, ch + 8), width, height)
            ccx, ccy = bbox_center(candidate)
            distance = math.hypot(ccx - original_center[0], ccy - original_center[1])
            score = float(area) / (1.0 + 0.08 * distance)
            if score > best_score:
                best_score = score
                best_box = candidate
        return best_box

    def _score_candidate(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        candidate: dict[str, Any],
        prediction: BBox,
        flow_bbox: BBox | None,
    ) -> dict[str, Any]:
        bbox = candidate["bbox"]
        memory_scores = self._memory_bank_scores(frame, gray, bbox, prediction)
        color = memory_scores["color"]
        template = memory_scores["template"]
        orb = memory_scores["orb"]
        edge = memory_scores["edge"]
        scale_memory = memory_scores["scale"]
        direction = memory_scores["direction"]
        memory_score = memory_scores["memory"]
        occlusion = self._line_occlusion_fraction(frame, bbox)
        distance = bbox_distance(bbox, prediction)
        diag = max(12.0, math.hypot(prediction[2], prediction[3]) * (2.0 + 0.16 * min(self.lost_count, 6)))
        motion = math.exp(-((distance / diag) ** 2))
        shape = self._shape_similarity(bbox, prediction)
        candidate_area = max(1.0, bbox[2] * bbox[3])
        predicted_area = max(1.0, prediction[2] * prediction[3])
        prediction_area_ratio = float(candidate_area / predicted_area)
        aspect = self._aspect_similarity(bbox)
        flow_support = bbox_iou(bbox, flow_bbox) if flow_bbox is not None else 0.5
        raw = float(candidate.get("raw", 0.0))

        score = (
            0.22 * color
            + 0.24 * template
            + 0.08 * orb
            + 0.06 * edge
            + 0.11 * motion
            + 0.06 * direction
            + 0.05 * shape
            + 0.06 * aspect
            + 0.04 * scale_memory
            + 0.04 * flow_support
            + 0.04 * raw
        )
        if candidate["source"] == "kalman":
            score *= 0.82
        if candidate["source"] == "flow" and max(color, template) < 0.48:
            score *= 0.72
        if aspect < 0.28:
            score *= 0.68
        if occlusion > 0.18 and color < 0.50:
            score *= 0.76
        if occlusion > 0.34:
            score *= 0.62
        blacklist_overlap = self._blacklist_overlap(bbox)
        if blacklist_overlap > 0.18:
            score *= max(0.20, 1.0 - 0.90 * blacklist_overlap)
        if self.lost_count >= 2 and candidate["source"] in {"template", "hist-component", "hist-camshift"}:
            score += 0.04
        scored = dict(candidate)
        scored.update(
            {
                "score": float(np.clip(score, 0, 1)),
                "color": color,
                "template": template,
                "orb": orb,
                "edge": edge,
                "memory": memory_score,
                "motion": motion,
                "direction": direction,
                "shape": shape,
                "prediction_area_ratio": prediction_area_ratio,
                "aspect": aspect,
                "scale": scale_memory,
                "flow": flow_support,
                "occlusion": occlusion,
                "blacklist": blacklist_overlap,
            }
        )
        return scored

    def _line_occlusion_fraction(self, frame: np.ndarray, bbox: BBox) -> float:
        roi = extract_roi(frame, bbox)
        if roi.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        dark_desaturated = ((hsv[..., 2] < 92) & (hsv[..., 1] < 92)).astype(np.uint8) * 255
        min_side = max(7, min(roi.shape[:2]))
        k = max(7, min(21, int(round(min_side * 0.42))))
        if k % 2 == 0:
            k += 1
        vertical = cv2.morphologyEx(dark_desaturated, cv2.MORPH_OPEN, np.ones((k, 3), np.uint8))
        horizontal = cv2.morphologyEx(dark_desaturated, cv2.MORPH_OPEN, np.ones((3, k), np.uint8))
        rails = cv2.bitwise_or(vertical, horizontal)
        rails = cv2.dilate(rails, np.ones((3, 3), np.uint8), iterations=1)
        return float(np.count_nonzero(rails) / max(1, rails.size))

    def _store_memory(self, frame: np.ndarray, gray: np.ndarray, bbox: BBox, confidence: float, force: bool = False) -> None:
        if not force:
            if confidence < self.config.memory_min_confidence:
                return
            if self.frame_index - self.last_memory_frame < self.config.memory_min_interval:
                return
            if self._line_occlusion_fraction(frame, bbox) > 0.12:
                return
        memory = AppearanceMemory(
            template=self._make_template(gray, bbox),
            hist=self._compute_hist(frame, bbox),
            descriptors=self._orb_descriptors(gray, bbox),
            edge_signature=self._edge_signature(gray, bbox),
            bbox=as_bbox(bbox),
            scale=(float(bbox[2]), float(bbox[3])),
            motion_direction=self.motion_direction.copy(),
            confidence=float(np.clip(confidence, 0.05, 1.0)),
            frame_index=self.frame_index,
        )
        self.memory_bank.append(memory)
        self.memory_bank.sort(key=lambda item: (item.confidence, item.frame_index), reverse=True)
        del self.memory_bank[self.config.max_memories :]
        self.last_memory_frame = self.frame_index

    def _memory_bank_scores(self, frame: np.ndarray, gray: np.ndarray, bbox: BBox, prediction: BBox) -> dict[str, float]:
        if not self.memory_bank:
            return {
                "color": self._hist_similarity(frame, bbox),
                "template": self._template_similarity(gray, bbox),
                "orb": self._orb_similarity(gray, bbox),
                "edge": 0.5,
                "scale": self._shape_similarity(bbox, prediction),
                "direction": 0.5,
                "memory": 0.5,
            }

        candidate_hist = self._compute_hist(frame, bbox)
        candidate_template_cache: dict[tuple[int, int], np.ndarray] = {}
        candidate_descriptors = self._orb_descriptors(gray, bbox)
        candidate_edge = self._edge_signature(gray, bbox)
        candidate_direction = self._candidate_motion_direction(prediction, bbox)

        weighted = {key: 0.0 for key in ("color", "template", "orb", "edge", "scale", "direction", "memory")}
        weight_sum = 0.0
        best_memory_score = 0.0

        for memory in self.memory_bank:
            age = max(0, self.frame_index - memory.frame_index)
            reliability = float(memory.confidence * math.exp(-age / 220.0))
            if reliability <= 0:
                continue
            color = self._hist_similarity_to(candidate_hist, memory.hist)
            template = self._template_similarity_to(gray, bbox, memory.template, candidate_template_cache)
            orb = self._orb_similarity_to(candidate_descriptors, memory.descriptors)
            edge = self._edge_similarity(candidate_edge, memory.edge_signature)
            scale = self._scale_similarity_to(bbox, memory)
            direction = self._direction_similarity(candidate_direction, memory.motion_direction)
            memory_score = 0.28 * color + 0.30 * template + 0.13 * orb + 0.10 * edge + 0.10 * scale + 0.09 * direction
            best_memory_score = max(best_memory_score, memory_score)
            for key, value in (
                ("color", color),
                ("template", template),
                ("orb", orb),
                ("edge", edge),
                ("scale", scale),
                ("direction", direction),
                ("memory", memory_score),
            ):
                weighted[key] += reliability * value
            weight_sum += reliability

        if weight_sum <= 0:
            return {key: 0.0 for key in weighted}
        scores = {key: float(np.clip(value / weight_sum, 0.0, 1.0)) for key, value in weighted.items()}
        scores["memory"] = float(np.clip(0.65 * best_memory_score + 0.35 * scores["memory"], 0.0, 1.0))
        return scores

    def _edge_signature(self, gray: np.ndarray, bbox: BBox) -> np.ndarray:
        roi = extract_roi(gray, bbox)
        if roi.size == 0:
            return np.zeros(1024, dtype=np.float32)
        roi = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_AREA)
        roi = cv2.equalizeHist(roi)
        edges = cv2.Canny(roi, 55, 145).astype(np.float32) / 255.0
        signature = edges.reshape(-1)
        norm = float(np.linalg.norm(signature))
        return signature / norm if norm > 1e-6 else signature

    def _edge_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        if a.size == 0 or b.size == 0:
            return 0.35
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-6:
            return 0.35
        return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))

    def _hist_similarity_to(self, candidate_hist: np.ndarray, memory_hist: np.ndarray) -> float:
        try:
            distance = cv2.compareHist(memory_hist, candidate_hist, cv2.HISTCMP_BHATTACHARYYA)
            return float(np.clip(1.0 - distance, 0.0, 1.0))
        except cv2.error:
            return 0.0

    def _template_similarity_to(
        self,
        gray: np.ndarray,
        bbox: BBox,
        memory_template: np.ndarray,
        cache: dict[tuple[int, int], np.ndarray],
    ) -> float:
        shape = (memory_template.shape[1], memory_template.shape[0])
        if shape not in cache:
            roi = extract_roi(gray, bbox)
            if roi.size == 0:
                return 0.0
            roi = cv2.resize(roi, shape, interpolation=cv2.INTER_AREA)
            cache[shape] = cv2.equalizeHist(roi)
        result = cv2.matchTemplate(cache[shape], memory_template, cv2.TM_CCOEFF_NORMED)
        return float(np.clip((float(result[0, 0]) + 1.0) * 0.5, 0.0, 1.0))

    def _orb_similarity_to(self, candidate_descriptors: np.ndarray | None, memory_descriptors: np.ndarray | None) -> float:
        if memory_descriptors is None or len(memory_descriptors) == 0:
            return 0.45
        if candidate_descriptors is None or len(candidate_descriptors) == 0:
            return 0.25
        try:
            matches = self.matcher.match(memory_descriptors, candidate_descriptors)
        except cv2.error:
            return 0.25
        if not matches:
            return 0.25
        distances = np.array([m.distance for m in matches], dtype=np.float32)
        good = distances < 70
        count_score = min(1.0, float(good.sum()) / max(5.0, len(memory_descriptors) * 0.35))
        distance_score = float(np.clip(1.0 - np.median(distances) / 95.0, 0.0, 1.0))
        return float(np.clip(0.72 * count_score + 0.28 * distance_score, 0.0, 1.0))

    def _scale_similarity_to(self, bbox: BBox, memory: AppearanceMemory) -> float:
        _, _, w, h = as_bbox(bbox)
        mw, mh = memory.scale
        size_term = abs(math.log(max(1.0, w * h) / max(1.0, mw * mh)))
        ratio_term = abs(math.log(max(0.1, w / max(1.0, h)) / max(0.1, mw / max(1.0, mh))))
        return float(math.exp(-(0.55 * size_term + 0.75 * ratio_term)))

    def _candidate_motion_direction(self, prediction: BBox, bbox: BBox) -> np.ndarray:
        pc = np.array(bbox_center(prediction), dtype=np.float32)
        cc = np.array(bbox_center(bbox), dtype=np.float32)
        delta = cc - pc
        norm = float(np.linalg.norm(delta))
        return delta / norm if norm > 1e-6 else self.motion_direction.copy()

    def _direction_similarity(self, candidate_direction: np.ndarray, memory_direction: np.ndarray) -> float:
        cn = float(np.linalg.norm(candidate_direction))
        mn = float(np.linalg.norm(memory_direction))
        if cn <= 1e-6 or mn <= 1e-6:
            return 0.55
        cosine = float(np.dot(candidate_direction, memory_direction) / (cn * mn))
        return float(np.clip((cosine + 1.0) * 0.5, 0.0, 1.0))

    def _update_motion_direction(self, previous_bbox: BBox | None, current_bbox: BBox) -> None:
        if previous_bbox is None:
            return
        prev = np.array(bbox_center(previous_bbox), dtype=np.float32)
        curr = np.array(bbox_center(current_bbox), dtype=np.float32)
        delta = curr - prev
        norm = float(np.linalg.norm(delta))
        if norm <= 1e-6:
            return
        direction = delta / norm
        if float(np.linalg.norm(self.motion_direction)) <= 1e-6:
            self.motion_direction = direction.astype(np.float32)
        else:
            blended = 0.82 * self.motion_direction + 0.18 * direction
            blended_norm = float(np.linalg.norm(blended))
            self.motion_direction = (blended / blended_norm).astype(np.float32) if blended_norm > 1e-6 else direction.astype(np.float32)

    def _compute_hist(self, frame: np.ndarray, bbox: BBox) -> np.ndarray:
        roi = extract_roi(frame, bbox)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 35, 30), (179, 255, 255))
        hist = cv2.calcHist([hsv], [0, 1], mask, self.config.histogram_bins, [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def _hist_similarity(self, frame: np.ndarray, bbox: BBox) -> float:
        if self.hist is None:
            return 0.0
        try:
            hist = self._compute_hist(frame, bbox)
            distance = cv2.compareHist(self.hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            return float(np.clip(1.0 - distance, 0.0, 1.0))
        except cv2.error:
            return 0.0

    def _make_template(self, gray: np.ndarray, bbox: BBox) -> np.ndarray:
        roi = extract_roi(gray, bbox)
        if roi.size == 0:
            return np.zeros((16, 16), np.uint8)
        max_side = max(roi.shape[:2])
        if max_side > self.config.max_template_side:
            scale = self.config.max_template_side / max_side
            roi = cv2.resize(roi, (max(8, int(roi.shape[1] * scale)), max(8, int(roi.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        roi = cv2.equalizeHist(roi)
        return cv2.GaussianBlur(roi, (3, 3), 0)

    def _template_similarity(self, gray: np.ndarray, bbox: BBox) -> float:
        if self.template is None:
            return 0.0
        roi = extract_roi(gray, bbox)
        if roi.size == 0:
            return 0.0
        roi = cv2.resize(roi, (self.template.shape[1], self.template.shape[0]), interpolation=cv2.INTER_AREA)
        roi = cv2.equalizeHist(roi)
        result = cv2.matchTemplate(roi, self.template, cv2.TM_CCOEFF_NORMED)
        score = float(result[0, 0])
        return float(np.clip((score + 1.0) * 0.5, 0.0, 1.0))

    def _orb_descriptors(self, gray: np.ndarray, bbox: BBox) -> np.ndarray | None:
        roi = extract_roi(gray, bbox)
        if roi.size == 0:
            return None
        scale = max(1.0, 96.0 / max(roi.shape[:2]))
        if scale > 1.0:
            roi = cv2.resize(roi, (int(roi.shape[1] * scale), int(roi.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        roi = cv2.equalizeHist(roi)
        _, descriptors = self.orb.detectAndCompute(roi, None)
        return descriptors

    def _orb_similarity(self, gray: np.ndarray, bbox: BBox) -> float:
        if self.anchor_descriptors is None or len(self.anchor_descriptors) == 0:
            return 0.45
        descriptors = self._orb_descriptors(gray, bbox)
        if descriptors is None or len(descriptors) == 0:
            return 0.25
        try:
            matches = self.matcher.match(self.anchor_descriptors, descriptors)
        except cv2.error:
            return 0.25
        if not matches:
            return 0.25
        distances = np.array([m.distance for m in matches], dtype=np.float32)
        good = distances < 70
        count_score = min(1.0, float(good.sum()) / max(5.0, len(self.anchor_descriptors) * 0.35))
        distance_score = float(np.clip(1.0 - np.median(distances) / 95.0, 0.0, 1.0))
        return float(np.clip(0.72 * count_score + 0.28 * distance_score, 0.0, 1.0))

    def _shape_similarity(self, bbox: BBox, prediction: BBox) -> float:
        _, _, w, h = as_bbox(bbox)
        _, _, pw, ph = as_bbox(prediction)
        dw = abs(math.log(max(1.0, w) / max(1.0, pw)))
        dh = abs(math.log(max(1.0, h) / max(1.0, ph)))
        return float(math.exp(-(dw + dh)))

    def _aspect_similarity(self, bbox: BBox) -> float:
        _, _, w, h = as_bbox(bbox)
        ratio = max(0.1, w / max(1.0, h))
        return float(math.exp(-1.55 * abs(math.log(ratio / max(0.1, self.aspect_ratio)))))

    def _appearance_is_reliable(self, scored_candidate: dict[str, Any]) -> bool:
        if scored_candidate.get("source") == "kalman":
            return False
        if scored_candidate.get("source") == "flow":
            return False
        color = float(scored_candidate.get("color", 0.0))
        template = float(scored_candidate.get("template", 0.0))
        aspect = float(scored_candidate.get("aspect", 1.0))
        return color >= 0.42 and template >= 0.48 and aspect >= 0.30

    def _measurement_is_reliable(self, scored_candidate: dict[str, Any], state_params: dict[str, float | bool]) -> bool:
        if scored_candidate.get("source") == "kalman":
            return False
        color = float(scored_candidate.get("color", 0.0))
        template = float(scored_candidate.get("template", 0.0))
        orb = float(scored_candidate.get("orb", 0.0))
        aspect = float(scored_candidate.get("aspect", 1.0))
        occlusion = float(scored_candidate.get("occlusion", 0.0))
        motion = float(scored_candidate.get("motion", 0.0))
        shape = float(scored_candidate.get("shape", 0.0))
        scale = float(scored_candidate.get("scale", 0.0))
        memory = float(scored_candidate.get("memory", 0.0))
        blacklist = float(scored_candidate.get("blacklist", 0.0))
        prediction_area_ratio = float(scored_candidate.get("prediction_area_ratio", 1.0))
        if aspect < 0.24:
            return False
        if blacklist > 0.35:
            return False
        if motion < float(state_params["motion_floor"]):
            return False
        if scale < math.exp(-float(state_params["scale_log_limit"])):
            return False
        if self.state in {TrackerState.GLOBAL_REID, TrackerState.RECOVERED} and scale < 0.42:
            return False
        if self.state in {TrackerState.GLOBAL_REID, TrackerState.RECOVERED} and prediction_area_ratio < 0.55:
            return False
        if shape < 0.20 and color < 0.42:
            return False
        if self.lost_count == 0 and color < 0.36 and motion < 0.99:
            return False
        if 0 < self.lost_count <= 2 and motion < 0.92:
            return False
        if 2 < self.lost_count <= 4 and motion < 0.84:
            return False
        if occlusion > 0.18 and color < 0.50:
            return False
        if occlusion > 0.34:
            return False
        if memory >= 0.62 and color >= 0.34 and template >= 0.44:
            return True
        if color >= 0.42 and template >= 0.44:
            return True
        if color >= 0.30 and template >= 0.46:
            return True
        return template >= 0.74 and orb >= 0.42

    def _detect_points(self, gray: np.ndarray, bbox: BBox) -> np.ndarray | None:
        height, width = gray.shape[:2]
        x, y, w, h = bbox_to_int(bbox, width, height)
        mask = np.zeros_like(gray)
        mask[y : y + h, x : x + w] = 255
        points = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.012, minDistance=4, mask=mask, blockSize=5)
        return points

    def _update_appearance(self, frame: np.ndarray, gray: np.ndarray, bbox: BBox) -> None:
        new_hist = self._compute_hist(frame, bbox)
        if self.hist is None:
            self.hist = new_hist
        else:
            self.hist = cv2.normalize(0.88 * self.hist + 0.12 * new_hist, None, 0, 1, cv2.NORM_MINMAX)
        new_template = self._make_template(gray, bbox)
        if self.template is None or new_template.shape != self.template.shape:
            self.template = new_template
        else:
            self.template = cv2.addWeighted(self.template, 0.90, new_template, 0.10, 0)

    def _blend_boxes(self, a: BBox, b: BBox, alpha: float) -> BBox:
        ax, ay, aw, ah = as_bbox(a)
        bx, by, bw, bh = as_bbox(b)
        return (
            alpha * ax + (1 - alpha) * bx,
            alpha * ay + (1 - alpha) * by,
            alpha * aw + (1 - alpha) * bw,
            alpha * ah + (1 - alpha) * bh,
        )
