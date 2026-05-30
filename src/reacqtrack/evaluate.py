from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np

from .dataset import load_dataset
from .tracker import ReAcqTracker, TrackerConfig
from .utils import bbox_center, bbox_iou, draw_box, safe_json_float


def evaluate_dataset(
    annotations_path: str | Path,
    output_dir: str | Path = "outputs/reacq_eval",
    render: bool = False,
    config: TrackerConfig | None = None,
) -> dict[str, Any]:
    annotations_path = Path(annotations_path)
    dataset_root = annotations_path.parent
    dataset = load_dataset(annotations_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tracks").mkdir(parents=True, exist_ok=True)
    if render:
        (output_dir / "videos").mkdir(parents=True, exist_ok=True)

    sequence_metrics = []
    for sequence in dataset["sequences"]:
        metrics = evaluate_sequence(dataset_root, sequence, output_dir, render=render, config=config)
        sequence_metrics.append(metrics)

    summary = {
        "dataset": str(annotations_path),
        "sequence_count": len(sequence_metrics),
        "overall": {
            "mean_iou": safe_json_float(mean(m["mean_iou"] for m in sequence_metrics)),
            "success_rate_iou_0_50": safe_json_float(mean(m["success_rate_iou_0_50"] for m in sequence_metrics)),
            "visible_success_rate_iou_0_50": safe_json_float(mean(m["visible_success_rate_iou_0_50"] for m in sequence_metrics)),
            "mean_center_error_px": safe_json_float(mean(m["mean_center_error_px"] for m in sequence_metrics)),
            "mean_reacquisition_delay_frames": safe_json_float(mean(m["reacquisition_delay_frames"] for m in sequence_metrics)),
        },
        "sequences": sequence_metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_sequence(
    dataset_root: Path,
    sequence: dict[str, Any],
    output_dir: Path,
    render: bool = False,
    config: TrackerConfig | None = None,
) -> dict[str, Any]:
    video_path = dataset_root / sequence["video"]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read first frame: {video_path}")

    tracker = ReAcqTracker(config or TrackerConfig())
    tracker.initialize(frame, sequence["init_bbox"])

    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    writer = None
    if render:
        output_video = output_dir / "videos" / f"{sequence['name']}_tracked.mp4"
        writer = cv2.VideoWriter(
            str(output_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (frame.shape[1], frame.shape[0]),
        )
        if not writer.isOpened():
            writer = cv2.VideoWriter(str(output_video.with_suffix(".avi")), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (frame.shape[1], frame.shape[0]))

    rows = []
    first_gt = sequence["annotations"][0]["bbox"]
    rows.append(_row(sequence["name"], 0, first_gt, first_gt, 1.0, "init", "init", 1.0, 0.0))
    if writer is not None:
        draw = frame.copy()
        draw_box(draw, first_gt, (0, 220, 0), "gt")
        draw_box(draw, first_gt, (0, 80, 255), "pred init")
        writer.write(draw)

    frame_id = 1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id >= len(sequence["annotations"]):
            break
        result = tracker.update(frame)
        gt = sequence["annotations"][frame_id]["bbox"]
        visible = float(sequence["annotations"][frame_id]["visible"])
        iou = bbox_iou(result.bbox, gt)
        center_error = _center_error(result.bbox, gt)
        rows.append(
            _row(
                sequence["name"],
                frame_id,
                gt,
                result.bbox,
                result.confidence,
                result.state,
                result.diagnostics.get("best_source", ""),
                visible,
                center_error,
                iou,
            )
        )
        if writer is not None:
            draw = frame.copy()
            draw_box(draw, gt, (30, 220, 30), "gt")
            draw_box(draw, result.bbox, (0, 80, 255), f"{result.state} {result.confidence:.2f}")
            cv2.putText(
                draw,
                f"IoU {iou:.2f} visible {visible:.2f} source {result.diagnostics.get('best_source', '')}",
                (8, draw.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(draw)
        frame_id += 1

    cap.release()
    if writer is not None:
        writer.release()

    track_path = output_dir / "tracks" / f"{sequence['name']}.csv"
    with track_path.open("w", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    ious = [float(row["iou"]) for row in rows]
    visible_rows = [row for row in rows if float(row["visible"]) >= 0.5]
    reacq_delay = _reacquisition_delay(rows)
    return {
        "name": sequence["name"],
        "frames": len(rows),
        "mean_iou": safe_json_float(mean(ious)),
        "success_rate_iou_0_50": safe_json_float(sum(v >= 0.5 for v in ious) / max(1, len(ious))),
        "visible_success_rate_iou_0_50": safe_json_float(sum(float(r["iou"]) >= 0.5 for r in visible_rows) / max(1, len(visible_rows))),
        "mean_center_error_px": safe_json_float(mean(float(row["center_error_px"]) for row in rows)),
        "reacquisition_delay_frames": reacq_delay,
        "track_csv": str(track_path),
        "challenge_tags": sequence.get("challenge_tags", []),
    }


def _row(
    sequence: str,
    frame: int,
    gt: list[float],
    pred: tuple[float, float, float, float] | list[float],
    confidence: float,
    state: str,
    source: str,
    visible: float,
    center_error: float,
    iou: float = 1.0,
) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "frame": frame,
        "gt_x": round(float(gt[0]), 3),
        "gt_y": round(float(gt[1]), 3),
        "gt_w": round(float(gt[2]), 3),
        "gt_h": round(float(gt[3]), 3),
        "pred_x": round(float(pred[0]), 3),
        "pred_y": round(float(pred[1]), 3),
        "pred_w": round(float(pred[2]), 3),
        "pred_h": round(float(pred[3]), 3),
        "visible": round(float(visible), 3),
        "confidence": round(float(confidence), 4),
        "state": state,
        "source": source,
        "iou": round(float(iou), 4),
        "center_error_px": round(float(center_error), 4),
    }


def _center_error(a: list[float] | tuple[float, float, float, float], b: list[float]) -> float:
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)
    return float(np.hypot(ax - bx, ay - by))


def _reacquisition_delay(rows: list[dict[str, Any]]) -> int:
    delays = []
    in_occlusion = False
    visible_start = None
    for row in rows:
        visible = float(row["visible"])
        iou = float(row["iou"])
        if visible < 0.2:
            in_occlusion = True
            visible_start = None
            continue
        if in_occlusion and visible >= 0.5:
            if visible_start is None:
                visible_start = int(row["frame"])
            if iou >= 0.5:
                delays.append(int(row["frame"]) - visible_start)
                in_occlusion = False
                visible_start = None
    return int(mean(delays)) if delays else 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate ReAcqTracker on a generated dataset.")
    parser.add_argument("--dataset", default="data/challenge/annotations.json", help="Path to annotations.json.")
    parser.add_argument("--output", default="outputs/reacq_eval", help="Output directory for metrics and tracks.")
    parser.add_argument("--render", action="store_true", help="Write annotated tracking videos.")
    args = parser.parse_args(argv)
    summary = evaluate_dataset(args.dataset, args.output, render=args.render)
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
