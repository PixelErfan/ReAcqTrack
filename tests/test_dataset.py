from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2

from reacqtrack.dataset import generate_dataset


class DatasetGenerationTest(unittest.TestCase):
    def test_generates_openable_video_and_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = generate_dataset(tmp, frames_per_sequence=16, frame_size=(160, 120), fps=8, seed=3, sequences=("occlusion_reentry",))
            self.assertEqual(len(dataset["sequences"]), 1)
            sequence = dataset["sequences"][0]
            self.assertEqual(len(sequence["annotations"]), 16)
            self.assertEqual(len(sequence["init_bbox"]), 4)
            video_path = Path(tmp) / sequence["video"]
            self.assertTrue(video_path.exists())
            cap = cv2.VideoCapture(str(video_path))
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[:2], (120, 160))


if __name__ == "__main__":
    unittest.main()
