import csv
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from measurement import FIELDS, Killzone, ManualMeasurement, append_measurement, calibration_matrix, transform_point


class MeasurementTests(unittest.TestCase):
    def test_perspective_calibration_and_distance(self):
        matrix = calibration_matrix([(10, 10), (110, 10), (90, 60), (30, 60)], 200, 100)
        corners = [(10, 10), (110, 10), (90, 60), (30, 60)]
        expected = [(0, 0), (200, 0), (200, 100), (0, 100)]
        for point, destination in zip(corners, expected):
            np.testing.assert_allclose(transform_point(matrix, point), destination, atol=1e-5)
        distance = np.linalg.norm(transform_point(matrix, corners[0]) - transform_point(matrix, corners[2]))
        self.assertAlmostEqual(distance, np.hypot(200, 100), places=5)

    def test_killzone_line_and_angle_mapping(self):
        zone = Killzone([(85, 100, 200), (105, 300, 202), (125, 500, 198)])
        self.assertTrue(zone.contains((300, 205), 10))
        self.assertFalse(zone.contains((300, 230), 10))
        self.assertFalse(zone.contains((700, 200), 10))
        self.assertAlmostEqual(zone.angle_for((400, 200)), 115, delta=1.5)
        with self.assertRaises(ValueError):
            Killzone([(85, 100, 200)])

    def test_invalid_calibrations(self):
        for points, width, height in [
            ([(0, 0), (1, 0), (2, 0), (3, 0)], 100, 100),
            ([(0, 0), (10, 10), (10, 0), (0, 10)], 100, 100),
            ([(0, 0), (10, 0), (10, 10), (0, 10)], 0, 100),
        ]:
            with self.subTest(points=points, width=width):
                with self.assertRaises(ValueError):
                    calibration_matrix(points, width, height)

    def test_csv_append_and_incompatible_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurements.csv"
            row = {field: field for field in FIELDS}
            append_measurement(path, row)
            append_measurement(path, row)
            with path.open(newline="", encoding="utf-8") as file:
                self.assertEqual(list(csv.DictReader(file)), [row, row])
            path.write_text("wrong,header\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                append_measurement(path, row)
            self.assertEqual(path.read_text(encoding="utf-8"), "wrong,header\n")

    def test_manual_measurement_records_frozen_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurements.csv"
            measurement = ManualMeasurement(200, 100, path, 0)
            frame = np.zeros((120, 220, 3), dtype=np.uint8)
            timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
            with patch("measurement.select_points", side_effect=[
                [(10, 10), (210, 10), (210, 110), (10, 110)],
                [(30, 30), (60, 70)],
            ]):
                measurement.calibrate(frame)
                measurement.measure(frame, 42, timestamp)
            with path.open(newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["frame_number"], "42")
            self.assertEqual(row["timestamp_utc"], timestamp.isoformat())
            self.assertAlmostEqual(float(row["distance_mm"]), 50.0)

            with patch("measurement.select_points", return_value=None):
                measurement.measure(frame, 43, timestamp)
            measurement.measure(frame[:100], 44, timestamp)
            with path.open(newline="", encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)

            with patch("measurement.select_points", return_value=None):
                measurement.calibrate(frame)
            self.assertIsNone(measurement.matrix)


if __name__ == "__main__":
    unittest.main()
