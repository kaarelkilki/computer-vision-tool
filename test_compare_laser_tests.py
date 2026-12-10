import csv
import tempfile
import unittest
from pathlib import Path

from compare_laser_tests import REQUIRED, calibration_summaries, load_measurements, summary


class CompareLaserTests(unittest.TestCase):
    def test_summary_and_calibration_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurements.csv"
            base = {
                "timestamp_utc": "2026-01-01", "calibration_points_px": "points",
                "calibration_width_mm": "10", "calibration_height_mm": "10",
                "target_x_mm": "1", "target_y_mm": "1", "laser_x_mm": "1",
                "laser_y_mm": "1", "error_x_mm": "0", "error_y_mm": "0",
                "distance_mm": "0", "servo_angle": "100",
            }
            other = {**base, "laser_x_mm": "11", "error_x_mm": "10", "distance_mm": "10"}
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=sorted(REQUIRED))
                writer.writeheader()
                writer.writerows([base, other])
            rows = load_measurements(path)
            result = summary("test", rows)
            self.assertEqual(result["keskmine_mm"], "5.000")
            self.assertEqual(result["p95_mm"], "9.500")
            self.assertEqual(result["kuni_2mm_arv"], 1)
            self.assertEqual(result["kuni_2mm_protsent"], "50.000")
            self.assertEqual(result["valjaspool_kalibreerimisala"], 1)
            self.assertEqual(calibration_summaries("test", rows)[0]["mootmisi"], 2)
            boundary = {**rows[0], "distance_mm": 2.0}
            self.assertEqual(summary("test", [boundary])["kuni_2mm_arv"], 1)
            self.assertEqual(summary("test", [boundary])["standardhalve_mm"], "")
            second_group = {**rows[0], "calibration_points_px": "other"}
            self.assertEqual(len(calibration_summaries("test", rows + [second_group])), 2)

    def test_invalid_input_is_not_silently_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            path.write_text("distance_mm\n2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_measurements(path)
            row = {field: "1" for field in REQUIRED}
            row["distance_mm"] = "nan"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=sorted(REQUIRED))
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "finite"):
                load_measurements(path)
            row["distance_mm"] = "2"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=sorted(REQUIRED))
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "disagree"):
                load_measurements(path)


if __name__ == "__main__":
    unittest.main()
