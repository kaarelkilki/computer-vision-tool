import csv
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch


SCRIPT = Path(__file__).with_name("measure_servo_movement.py")


class ServoMovementTests(unittest.TestCase):
    def run_script(self, arguments, controller):
        output = io.StringIO()
        with patch.object(sys, "argv", [str(SCRIPT), "--laser-port", "test", *arguments]), \
                patch("measurement.LaserController", return_value=controller), \
                patch("time.sleep"), patch("sys.stdout", output):
            runpy.run_path(str(SCRIPT), run_name="__main__")
        return output.getvalue()

    def test_single_angle_records_only_requested_movement(self):
        controller = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            output = self.run_script(
                ["--angle", "115", "--iterations", "2", "--csv", str(path)], controller
            )
            with path.open(newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([(row["start_angle"], row["end_angle"], row["distance_degrees"])
                          for row in rows], [("100", "115", "15")] * 2)
        self.assertEqual(controller.aim.call_args_list,
                         [call(100, False), call(115, False)] * 2)
        self.assertIn("15° movement:", output)

    def test_default_still_tests_all_angle_pairs(self):
        controller = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            self.run_script(["--iterations", "1", "--csv", str(path)], controller)
            with path.open(newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["end_angle"] for row in rows], ["105", "110", "120", "125"])

    def test_invalid_angle_does_not_connect(self):
        for angle in ("84", "100", "126"):
            with self.subTest(angle=angle):
                with patch.object(sys, "argv", [str(SCRIPT), "--laser-port", "test",
                                                "--angle", angle]), \
                        patch("measurement.LaserController") as controller, \
                        patch("sys.stderr", new_callable=io.StringIO), \
                        self.assertRaises(SystemExit):
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                controller.assert_not_called()


if __name__ == "__main__":
    unittest.main()
