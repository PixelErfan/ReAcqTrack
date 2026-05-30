from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import BBox, apply_motion_blur, bbox_area, clip_bbox, intersection_area, rotated_bbox


DEFAULT_SEQUENCES = ("occlusion_reentry", "fast_scale_blur", "camouflage_distractors")


def _make_background(width: int, height: int, margin: int, rng: np.random.Generator, style: str) -> np.ndarray:
    canvas_w = width + margin * 2
    canvas_h = height + margin * 2
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w]
    base = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)

    if style == "green":
        base[..., 0] = 82 + 12 * np.sin(xx / 26.0)
        base[..., 1] = 100 + 16 * np.sin((xx + yy) / 35.0)
        base[..., 2] = 74 + 10 * np.cos(yy / 28.0)
    elif style == "warm":
        base[..., 0] = 76 + 10 * np.sin(yy / 23.0)
        base[..., 1] = 86 + 12 * np.cos(xx / 31.0)
        base[..., 2] = 96 + 16 * np.sin((xx - yy) / 41.0)
    else:
        base[..., 0] = 88 + 14 * np.sin(xx / 30.0)
        base[..., 1] = 94 + 13 * np.cos(yy / 27.0)
        base[..., 2] = 90 + 12 * np.sin((xx + yy) / 46.0)

    noise = rng.normal(0, 7, size=base.shape)
    base += noise
    base = np.clip(base, 0, 255).astype(np.uint8)

    for x in range(0, canvas_w, 32):
        cv2.line(base, (x, 0), (x, canvas_h), (55, 60, 62), 1, cv2.LINE_AA)
    for y in range(0, canvas_h, 32):
        cv2.line(base, (0, y), (canvas_w, y), (55, 60, 62), 1, cv2.LINE_AA)

    for _ in range(18):
        x = int(rng.integers(0, canvas_w - 35))
        y = int(rng.integers(0, canvas_h - 28))
        w = int(rng.integers(16, 58))
        h = int(rng.integers(10, 42))
        color = tuple(int(v) for v in rng.integers(50, 165, size=3))
        overlay = base.copy()
        cv2.rectangle(overlay, (x, y), (min(canvas_w, x + w), min(canvas_h, y + h)), color, -1)
        cv2.addWeighted(overlay, float(rng.uniform(0.18, 0.38)), base, 1.0 - float(rng.uniform(0.18, 0.38)), 0, base)

    for _ in range(12):
        center = (int(rng.integers(10, canvas_w - 10)), int(rng.integers(10, canvas_h - 10)))
        radius = int(rng.integers(5, 19))
        color = tuple(int(v) for v in rng.integers(65, 145, size=3))
        cv2.circle(base, center, radius, color, 1, cv2.LINE_AA)

    return base


def _camera_shake(i: int, sequence_index: int) -> tuple[int, int]:
    sx = 4.5 * math.sin(i * 0.31 + sequence_index * 1.2) + 2.0 * math.sin(i * 0.91)
    sy = 3.5 * math.cos(i * 0.27 + sequence_index * 0.8) + 1.5 * math.sin(i * 0.55)
    return int(round(sx)), int(round(sy))


def _render_tag(
    frame: np.ndarray,
    center: tuple[float, float],
    size: tuple[float, float],
    angle: float,
    color: tuple[int, int, int],
    code: str,
    alpha: float = 1.0,
) -> BBox:
    w, h = max(10, int(round(size[0]))), max(8, int(round(size[1])))
    pad = int(max(w, h) * 0.75) + 8
    patch_w, patch_h = w + pad * 2, h + pad * 2
    patch = np.zeros((patch_h, patch_w, 4), dtype=np.uint8)
    x0, y0 = pad, pad

    cv2.rectangle(patch, (x0, y0), (x0 + w, y0 + h), (*color, int(255 * alpha)), -1)
    cv2.rectangle(patch, (x0, y0), (x0 + w, y0 + h), (25, 28, 34, int(255 * alpha)), 2)
    stripe_color = (min(255, color[0] + 70), max(0, color[1] - 35), 230, int(210 * alpha))
    cv2.line(patch, (x0 + 5, y0 + h - 5), (x0 + w - 5, y0 + 5), stripe_color, 3, cv2.LINE_AA)
    cv2.circle(patch, (x0 + int(w * 0.20), y0 + int(h * 0.30)), max(2, int(h * 0.11)), (245, 245, 230, int(245 * alpha)), -1, cv2.LINE_AA)
    cv2.circle(patch, (x0 + int(w * 0.77), y0 + int(h * 0.68)), max(2, int(h * 0.10)), (30, 40, 45, int(230 * alpha)), -1, cv2.LINE_AA)
    cv2.putText(
        patch,
        code,
        (x0 + max(3, int(w * 0.30)), y0 + int(h * 0.63)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.33, h / 72.0),
        (18, 24, 28, int(255 * alpha)),
        1,
        cv2.LINE_AA,
    )

    matrix = cv2.getRotationMatrix2D((patch_w / 2, patch_h / 2), angle, 1.0)
    rotated = cv2.warpAffine(patch, matrix, (patch_w, patch_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    x = int(round(center[0] - patch_w / 2))
    y = int(round(center[1] - patch_h / 2))
    _alpha_blit(frame, rotated, x, y)
    bbox, _ = rotated_bbox(center, (w, h), angle)
    return bbox


def _alpha_blit(dst: np.ndarray, src_bgra: np.ndarray, x: int, y: int) -> None:
    h, w = src_bgra.shape[:2]
    dst_h, dst_w = dst.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(dst_w, x + w), min(dst_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - x, y1 - y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    src = src_bgra[sy1:sy2, sx1:sx2, :3].astype(np.float32)
    alpha = src_bgra[sy1:sy2, sx1:sx2, 3:4].astype(np.float32) / 255.0
    dst_crop = dst[y1:y2, x1:x2].astype(np.float32)
    dst[y1:y2, x1:x2] = np.clip(src * alpha + dst_crop * (1.0 - alpha), 0, 255).astype(np.uint8)


def _draw_occluder(frame: np.ndarray, box: BBox, label: str) -> None:
    x, y, w, h = [int(round(v)) for v in box]
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (31, 35, 39), -1)
    cv2.rectangle(overlay, (x + 3, y + 3), (x + w - 3, y + h - 3), (65, 69, 73), 1, cv2.LINE_AA)
    if w > h:
        for k in range(x, x + w, 18):
            cv2.line(overlay, (k, y), (k + 12, y + h), (92, 94, 96), 1, cv2.LINE_AA)
    else:
        for k in range(y, y + h, 18):
            cv2.line(overlay, (x, k), (x + w, k + 9), (92, 94, 96), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)
    if label:
        cv2.putText(frame, label, (x + 6, min(frame.shape[0] - 8, y + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 155, 160), 1, cv2.LINE_AA)


def _sequence_state(name: str, i: int, n: int, width: int, height: int) -> dict[str, Any]:
    p = i / max(1, n - 1)
    state: dict[str, Any] = {
        "center": (60.0, 120.0),
        "size": (46.0, 30.0),
        "angle": 0.0,
        "color": (42, 190, 225),
        "code": "A7",
        "distractors": [],
        "occluders": [],
        "illumination": 1.0,
        "blur": 1,
        "blur_angle": 0.0,
        "glare": False,
        "tags": [],
    }

    if name == "occlusion_reentry":
        x = 42 + 238 * p
        y = 132 + 29 * math.sin(2.4 * math.pi * p)
        state.update(
            center=(x, y),
            size=(46 + 5 * math.sin(math.pi * p), 30 + 2 * math.cos(math.pi * p)),
            angle=-18 + 38 * p + 6 * math.sin(i * 0.2),
            tags=["full_occlusion", "similar_distractor", "illumination_change", "camera_shake"],
        )
        if 18 <= i <= n - 8:
            state["distractors"].append(
                {
                    "center": (258 - 145 * p, 63 + 34 * math.sin(3.2 * p)),
                    "size": (48, 31),
                    "angle": 14 - 20 * p,
                    "color": (48, 178, 220),
                    "code": "A1",
                }
            )
        if 35 <= i <= 55:
            ox = 124 + 1.2 * (i - 35)
            state["occluders"].append((ox, 0, 58, height))
        if 47 <= i <= 68:
            state["illumination"] = 0.72

    elif name == "fast_scale_blur":
        x = 50 + 226 * p
        y = 55 + 126 * p + 18 * math.sin(5.4 * math.pi * p)
        scale = 0.72 + 0.72 * p
        state.update(
            center=(x, y),
            size=(44 * scale, 29 * scale),
            angle=24 * math.sin(4.2 * math.pi * p),
            color=(35, 176, 232),
            code="B4",
            blur=7 if 22 <= i <= 42 or 61 <= i <= 72 else 1,
            blur_angle=22,
            tags=["fast_motion", "scale_change", "motion_blur", "partial_occlusion"],
        )
        state["distractors"].extend(
            [
                {"center": (90 + 90 * p, 192 - 42 * math.sin(2 * math.pi * p)), "size": (38, 25), "angle": -16, "color": (40, 163, 214), "code": "B1"},
            ]
        )
        if 50 <= i <= 62:
            state["occluders"].append((40, 116, 245, 28))

    elif name == "camouflage_distractors":
        x = 170 + 95 * math.sin(1.65 * math.pi * p + 0.2)
        y = 120 + 54 * math.sin(2.4 * math.pi * p)
        state.update(
            center=(x, y),
            size=(45, 29),
            angle=32 * math.sin(2.1 * math.pi * p),
            color=(70, 152, 136),
            code="C3",
            illumination=0.88 + 0.24 * math.sin(2.0 * math.pi * p),
            glare=38 <= i <= 51,
            tags=["camouflage", "many_distractors", "specular_glare", "stop_and_go"],
        )
        for k in range(4):
            dp = (p + k * 0.18) % 1.0
            state["distractors"].append(
                {
                    "center": (35 + 250 * dp, 48 + 132 * ((k * 0.31 + 0.55 * math.sin(2 * math.pi * dp)) % 1.0)),
                    "size": (43, 28),
                    "angle": -28 + 18 * k,
                    "color": (68 + 6 * k, 148 - 5 * k, 132 + 3 * k),
                    "code": f"C{k}",
                }
            )
        if 60 <= i <= 72:
            state["occluders"].append((206, 72, 38, 118))
        if 18 <= i <= 28:
            state["occluders"].append((16, 82, 150, 18))
    else:
        raise ValueError(f"Unknown sequence: {name}")

    return state


def _visible_fraction(box: BBox, occluders: list[BBox], width: int, height: int) -> float:
    full_area = bbox_area(box)
    if full_area <= 0:
        return 0.0
    visible = intersection_area(box, (0, 0, width, height))
    for occ in occluders:
        visible -= intersection_area(box, occ)
    return float(np.clip(visible / full_area, 0.0, 1.0))


def _open_writer(path: Path, fps: int, frame_size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_name in ("mp4v", "avc1", "MJPG"):
        candidate = path if fourcc_name != "MJPG" else path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*fourcc_name), float(fps), frame_size)
        if writer.isOpened():
            return writer, candidate
    raise RuntimeError("Could not open an OpenCV VideoWriter. Try installing FFmpeg-enabled OpenCV.")


def generate_dataset(
    output_dir: str | Path,
    frames_per_sequence: int = 90,
    frame_size: tuple[int, int] = (320, 240),
    fps: int = 10,
    seed: int = 19,
    sequences: tuple[str, ...] = DEFAULT_SEQUENCES,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    videos_dir = output_dir / "videos"
    annotations_dir = output_dir / "annotations"
    output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    width, height = frame_size
    margin = 28
    dataset: dict[str, Any] = {
        "schema": "reacqtrack.synthetic.v1",
        "seed": seed,
        "frame_size": [width, height],
        "fps": fps,
        "description": "Small synthetic object-tracking benchmark with classical-tracker failure modes.",
        "sequences": [],
    }

    rng = np.random.default_rng(seed)
    style_map = {
        "occlusion_reentry": "cool",
        "fast_scale_blur": "warm",
        "camouflage_distractors": "green",
    }

    for seq_index, name in enumerate(sequences):
        background = _make_background(width, height, margin, rng, style_map.get(name, "cool"))
        video_path = videos_dir / f"{name}.mp4"
        writer, actual_video_path = _open_writer(video_path, fps, (width, height))
        rows: list[dict[str, Any]] = []

        for i in range(frames_per_sequence):
            sx, sy = _camera_shake(i, seq_index)
            crop_x = margin + sx
            crop_y = margin + sy
            frame = background[crop_y : crop_y + height, crop_x : crop_x + width].copy()
            state = _sequence_state(name, i, frames_per_sequence, width, height)
            target_world = (margin + state["center"][0], margin + state["center"][1])
            target_center = (target_world[0] - crop_x, target_world[1] - crop_y)

            for distractor in state["distractors"]:
                d_world = (margin + distractor["center"][0], margin + distractor["center"][1])
                d_center = (d_world[0] - crop_x, d_world[1] - crop_y)
                _render_tag(
                    frame,
                    d_center,
                    distractor["size"],
                    distractor["angle"],
                    distractor["color"],
                    distractor["code"],
                    alpha=0.92,
                )

            target_bbox = _render_tag(
                frame,
                target_center,
                state["size"],
                state["angle"],
                state["color"],
                state["code"],
                alpha=1.0,
            )
            target_bbox = clip_bbox(target_bbox, width, height)

            if state["glare"]:
                overlay = frame.copy()
                cv2.ellipse(overlay, (182, 96), (108, 29), -18, 0, 360, (225, 230, 215), -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.31, frame, 0.69, 0, frame)

            occluders = [clip_bbox(occ, width, height) for occ in state["occluders"]]
            for occ in occluders:
                _draw_occluder(frame, occ, "rack")

            frame = np.clip(frame.astype(np.float32) * float(state["illumination"]), 0, 255).astype(np.uint8)
            if state["blur"] > 1:
                frame = apply_motion_blur(frame, int(state["blur"]), float(state["blur_angle"]))
            sensor_noise = rng.normal(0, 2.1, size=frame.shape)
            frame = np.clip(frame.astype(np.float32) + sensor_noise, 0, 255).astype(np.uint8)
            writer.write(frame)

            rows.append(
                {
                    "frame": i,
                    "bbox": [round(float(v), 2) for v in target_bbox],
                    "visible": round(_visible_fraction(target_bbox, occluders, width, height), 3),
                    "tags": state["tags"],
                }
            )

        writer.release()
        csv_path = annotations_dir / f"{name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = ["frame", "x", "y", "w", "h", "visible", "tags"]
            writer_csv = csv.DictWriter(handle, fieldnames=fieldnames)
            writer_csv.writeheader()
            for row in rows:
                x, y, w, h = row["bbox"]
                writer_csv.writerow(
                    {
                        "frame": row["frame"],
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "visible": row["visible"],
                        "tags": ";".join(row["tags"]),
                    }
                )

        dataset["sequences"].append(
            {
                "name": name,
                "video": str(actual_video_path.relative_to(output_dir)),
                "annotation_csv": str(csv_path.relative_to(output_dir)),
                "frames": frames_per_sequence,
                "init_bbox": rows[0]["bbox"],
                "challenge_tags": sorted(set(tag for row in rows for tag in row["tags"])),
                "annotations": rows,
            }
        )

    annotations_path = output_dir / "annotations.json"
    annotations_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    _write_contact_sheet(output_dir, dataset)
    return dataset


def _write_contact_sheet(output_dir: Path, dataset: dict[str, Any]) -> None:
    thumbs: list[np.ndarray] = []
    for seq in dataset["sequences"]:
        video = output_dir / seq["video"]
        cap = cv2.VideoCapture(str(video))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_ids = [0, max(0, frame_count // 2), max(0, frame_count - 1)]
        for frame_id in sample_ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = cap.read()
            if ok:
                frame = cv2.resize(frame, (160, 120))
                cv2.putText(frame, f"{seq['name']}:{frame_id}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                thumbs.append(frame)
        cap.release()
    if not thumbs:
        return
    while len(thumbs) % 3:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i : i + 3]) for i in range(0, len(thumbs), 3)]
    sheet = np.vstack(rows)
    cv2.imwrite(str(output_dir / "preview_contact_sheet.jpg"), sheet)


def load_dataset(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the ReAcqTrack synthetic challenge dataset.")
    parser.add_argument("--output", default="data/challenge", help="Output directory for videos and annotations.")
    parser.add_argument("--frames", type=int, default=90, help="Frames per sequence.")
    parser.add_argument("--width", type=int, default=320, help="Frame width.")
    parser.add_argument("--height", type=int, default=240, help="Frame height.")
    parser.add_argument("--fps", type=int, default=10, help="Video FPS.")
    parser.add_argument("--seed", type=int, default=19, help="Random seed.")
    args = parser.parse_args(argv)
    dataset = generate_dataset(args.output, args.frames, (args.width, args.height), args.fps, args.seed)
    print(f"Generated {len(dataset['sequences'])} sequences at {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
