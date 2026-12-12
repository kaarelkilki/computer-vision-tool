import csv
import io
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).with_name("measure_detection_quality.py")


class FakeCapture:
    def __init__(self, limit=50):
        self.limit = limit
        self.read_count = 0
        self.grab_count = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.read_count >= self.limit:
            return False, None
        self.read_count += 1
        return True, np.full((120, 160, 3), self.read_count, dtype=np.uint8)

    def grab(self):
        self.grab_count += 1
        return True

    def release(self):
        self.released = True


class FakeModel:
    names = {}

    def __init__(self, path):
        pass

    def __call__(self, frame, **kwargs):
        return [type("Result", (), {"boxes": []})()]


class DetectionQualityTests(unittest.TestCase):
    def run_review(self, source, capture, keys, csv_path):
        displayed_frames = []
        args = [str(SCRIPT), "--video", source, "--condition", "uniform",
                "--csv", str(csv_path)]
        with patch("sys.argv", args), \
                patch("ultralytics.YOLO", FakeModel), \
                patch("cv2.VideoCapture", return_value=capture) as open_capture, \
                patch("cv2.imshow", side_effect=lambda name, frame: displayed_frames.append(frame[80, 80, 0])), \
                patch("cv2.waitKey", side_effect=keys), \
                patch("cv2.destroyAllWindows"), redirect_stdout(io.StringIO()):
            runpy.run_path(str(SCRIPT), run_name="__main__")
        return open_capture.call_args.args[0], displayed_frames

    def test_frozen_frame_multiple_labels_and_fifty_submissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality.csv"
            capture = FakeCapture()
            keys = ([ord('f'), ord('n'), ord('h'), ord('F'), 13]
                    + [ord('f'), ord('n'), 13] + [13] * 48)
            source, displayed = self.run_review("0", capture, keys, path)
            self.assertEqual(source, 0)
            self.assertEqual(displayed[:5], [1] * 5)
            self.assertEqual(displayed[5], 2)
            self.assertGreaterEqual(capture.grab_count, 4)
            self.assertEqual(capture.read_count, 50)
            self.assertTrue(capture.released)
            with path.open(newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["false_positives"], "1")
            self.assertEqual(row["false_negatives"], "2")
            self.assertEqual(row["hits"], "1")
            self.assertEqual(row["total_errors"], "3")
            self.assertEqual(row["false_positive_frames"], "2")
            self.assertEqual(row["false_negative_frames"], "1;2")
            self.assertEqual(row["hit_frames"], "1")

    def test_file_frames_are_not_drained_while_reviewing(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = FakeCapture()
            self.run_review("test.mp4", capture, [ord('f'), 13] + [13] * 49,
                            Path(directory) / "quality.csv")
            self.assertEqual(capture.grab_count, 0)
            self.assertEqual(capture.read_count, 50)

    def test_cancel_or_short_video_does_not_save_partial_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality.csv"
            path.write_text("existing data\n")
            for capture, keys, exit_code in [
                (FakeCapture(), [13, ord('q')], 0),
                (FakeCapture(limit=1), [13], "Error:"),
            ]:
                with self.subTest(exit_code=exit_code):
                    with self.assertRaises(SystemExit) as raised:
                        self.run_review("test.mp4", capture, keys, path)
                    if exit_code == 0:
                        self.assertEqual(raised.exception.code, 0)
                    else:
                        self.assertIn(exit_code, str(raised.exception))
                    self.assertTrue(capture.released)
                    self.assertEqual(path.read_text(), "existing data\n")

    def test_camera_failure_during_review_does_not_save(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality.csv"
            capture = FakeCapture()
            with patch.object(capture, "grab", return_value=False):
                with self.assertRaisesRegex(SystemExit, "Camera stopped delivering frames"):
                    self.run_review("/dev/video0", capture, [ord('f')], path)
            self.assertTrue(capture.released)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
