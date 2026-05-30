from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2

from reacqtrack.dataset import generate_dataset
from reacqtrack.tracker import ReAcqTracker
from reacqtrack.utils import bbox_iou


class TrackerSmokeTest(unittest.TestCase):
    def test_tracker_runs_and_stays_near_target_on_short_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = generate_dataset(tmp, frames_per_sequence=60, frame_size=(320, 240), fps=8, seed=11, sequences=("fast_scale_blur",))
            sequence = dataset["sequences"][0]
            cap = cv2.VideoCapture(str(Path(tmp) / sequence["video"]))
            ok, frame = cap.read()
            self.assertTrue(ok)
            tracker = ReAcqTracker()
            tracker.initialize(frame, sequence["init_bbox"])
            ious = [1.0]
            frame_id = 1
            while frame_id < len(sequence["annotations"]):
                ok, frame = cap.read()
                self.assertTrue(ok)
                result = tracker.update(frame)
                ious.append(bbox_iou(result.bbox, sequence["annotations"][frame_id]["bbox"]))
                frame_id += 1
            cap.release()
            self.assertGreater(sum(ious) / len(ious), 0.50)
            self.assertGreater(max(ious[-8:]), 0.35)


if __name__ == "__main__":
    unittest.main()
