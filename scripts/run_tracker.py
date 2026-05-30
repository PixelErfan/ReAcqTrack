from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reacqtrack.tracker import ReAcqTracker
from reacqtrack.utils import draw_box


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ReAcqTracker on one video with a manual initial bbox.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--bbox", required=True, help="Initial bbox as x,y,w,h.")
    parser.add_argument("--output", default="outputs/manual_track.mp4", help="Output annotated video.")
    args = parser.parse_args()

    bbox = tuple(float(v) for v in args.bbox.split(","))
    if len(bbox) != 4:
        raise ValueError("--bbox must contain four comma-separated values: x,y,w,h")

    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read video: {args.video}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (frame.shape[1], frame.shape[0]))

    tracker = ReAcqTracker()
    tracker.initialize(frame, bbox)
    draw = frame.copy()
    draw_box(draw, bbox, (0, 80, 255), "init")
    writer.write(draw)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = tracker.update(frame)
        draw = frame.copy()
        draw_box(draw, result.bbox, (0, 80, 255), f"{result.state} {result.confidence:.2f}")
        writer.write(draw)

    cap.release()
    writer.release()
    print(f"Wrote {output.resolve()}")


if __name__ == "__main__":
    main()
