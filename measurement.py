"""Manual, image-based distance measurements; no hardware control."""

import csv
import json
import math
import os
import time
from datetime import timezone

import cv2
import numpy as np


FIELDS = [
    "timestamp_utc", "source", "frame_number", "frame_width", "frame_height",
    "calibration_width_mm", "calibration_height_mm", "calibration_points_px",
    "target_x_px", "target_y_px", "marker_x_px", "marker_y_px",
    "target_x_mm", "target_y_mm", "marker_x_mm", "marker_y_mm", "distance_mm",
]


def calibration_matrix(points, width_mm, height_mm):
    """Map the four ordered image points to a measured planar rectangle."""
    if not math.isfinite(width_mm) or not math.isfinite(height_mm) or width_mm <= 0 or height_mm <= 0:
        raise ValueError("Calibration dimensions must be finite and positive.")
    source = np.asarray(points, dtype=np.float32)
    if source.shape != (4, 2) or not np.isfinite(source).all():
        raise ValueError("Calibration requires four finite image points.")
    if not cv2.isContourConvex(source.reshape(-1, 1, 2)) or abs(cv2.contourArea(source)) < 1:
        raise ValueError("Calibration points must form a non-degenerate convex rectangle in order.")
    destination = np.array(
        [[0, 0], [width_mm, 0], [width_mm, height_mm], [0, height_mm]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Calibration points do not produce a valid transform.")
    return matrix


def transform_point(matrix, point):
    projected = matrix @ np.array([point[0], point[1], 1.0])
    if not np.isfinite(projected).all() or abs(projected[2]) < 1e-12:
        raise ValueError("Point cannot be mapped to the calibrated plane.")
    result = projected[:2] / projected[2]
    if not np.isfinite(result).all():
        raise ValueError("Point cannot be mapped to the calibrated plane.")
    return result


LASER_FIELDS = [
    "timestamp_utc", "source", "frame_number", "frame_width", "frame_height",
    "calibration_width_mm", "calibration_height_mm", "calibration_points_px",
    "servo_angle", "target_x_px", "target_y_px", "laser_x_px", "laser_y_px",
    "target_x_mm", "target_y_mm", "laser_x_mm", "laser_y_mm",
    "error_x_mm", "error_y_mm", "distance_mm",
    "bbox_w_px", "bbox_h_px", "bbox_area_px", "plant_height_mm",
]

FIXED_LASER_FIELDS = [f for f in LASER_FIELDS if f != "plant_height_mm"]


class LaserController:
    """Talks to servoAndLaser.ino over serial: '<angle>,<0|1>' commands."""

    def __init__(self, port, baudrate=115200, min_angle=85, max_angle=125,
                 settle_base_s=0.3, settle_per_degree_s=0.01):
        import serial  # imported lazily so measurements work without pyserial
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.angle = None
        self.settle_base_s = settle_base_s
        self.settle_per_degree_s = settle_per_degree_s
        self.serial = serial.Serial(port, baudrate, timeout=2.0)
        time.sleep(2.0)  # the Arduino resets when the port is opened
        self.serial.reset_input_buffer()

    def _send(self, angle, laser_on):
        angle = int(round(min(max(angle, self.min_angle), self.max_angle)))
        self.serial.reset_input_buffer()
        self.serial.write(f"{angle},{int(laser_on)}\n".encode())
        for _ in range(5):
            reply = self.serial.readline().decode(errors="replace").strip()
            if reply.startswith("OK:"):
                self.angle = angle
                return angle
            if reply == "ESTOP_ACTIVE":
                raise RuntimeError("Emergency stop is active; laser stays off.")
        raise RuntimeError("No acknowledgement from the servo/laser controller.")

    def aim(self, angle, laser_on=True):
        """Move with the laser off, wait for the servo to settle, then fire if requested."""
        angle = int(round(min(max(angle, self.min_angle), self.max_angle)))
        # A hobby servo has no position feedback; the wait scales with the travel distance.
        travel = abs(angle - self.angle) if self.angle is not None else self.max_angle - self.min_angle
        if travel:
            self._send(angle, False)
            time.sleep(self.settle_base_s + self.settle_per_degree_s * travel)
        if laser_on:
            self._send(angle, True)
        return angle

    def laser_off(self):
        if self.angle is not None:
            self._send(self.angle, False)

    def close(self):
        try:
            self.laser_off()
        finally:
            self.serial.close()


class Killzone:
    """Line in the image swept by the laser of a single servo."""

    def __init__(self, samples):
        """samples: (servo_angle, x_px, y_px) for each observed laser spot."""
        if len(samples) < 2:
            raise ValueError("Killzone needs at least two laser points.")
        angles = np.array([sample[0] for sample in samples], dtype=np.float64)
        points = np.array([sample[1:] for sample in samples], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        self.origin = np.array([x0, y0], dtype=np.float64)
        self.direction = np.array([vx, vy], dtype=np.float64)
        positions = (points - self.origin) @ self.direction
        self.t_min = float(positions.min())
        self.t_max = float(positions.max())
        if self.t_max - self.t_min < 5:
            raise ValueError("Laser points are too close together.")
        # Linear on purpose: laser_tests.csv showed higher degrees overfit the noisy clicked spots.
        self.coefficients = np.polyfit(positions, angles, 1)
        residuals = angles - np.polyval(self.coefficients, positions)
        self.fit_rms_deg = float(np.sqrt(np.mean(residuals ** 2)))
        self.line_rms_px = float(np.sqrt(np.mean(
            [self.offset_px(point) ** 2 for point in points])))
        self.samples = [tuple(sample) for sample in samples]

    def _position(self, point):
        return float((np.asarray(point, dtype=np.float64) - self.origin) @ self.direction)

    def offset_px(self, point):
        delta = np.asarray(point, dtype=np.float64) - self.origin
        return abs(float(delta[0] * self.direction[1] - delta[1] * self.direction[0]))

    def contains(self, point, tolerance_px):
        t = self._position(point)
        return (self.offset_px(point) <= tolerance_px
                and self.t_min - tolerance_px <= t <= self.t_max + tolerance_px)

    def angle_for(self, point):
        return float(np.polyval(self.coefficients, self._position(point)))

    def draw(self, frame, tolerance_px=0):
        start = (self.origin + self.direction * self.t_min).astype(int)
        end = (self.origin + self.direction * self.t_max).astype(int)
        cv2.line(frame, tuple(start), tuple(end), (255, 0, 255), 2)
        if tolerance_px > 0:
            normal = np.array([-self.direction[1], self.direction[0]]) * tolerance_px
            for sign in (-1, 1):
                cv2.line(frame, tuple((start + sign * normal).astype(int)),
                         tuple((end + sign * normal).astype(int)), (255, 0, 255), 1)
        cv2.putText(frame, "KILLZONE", (int(start[0]) + 5, int(start[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)


def append_measurement(path, row, fields=FIELDS):
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists:
        with open(path, newline="", encoding="utf-8") as file:
            if next(csv.reader(file), None) != fields:
                raise ValueError(f"CSV header in {path!r} does not match the measurement format.")
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def select_points(frame, instructions, marks=()):
    window = "Measurement"
    points = []
    cv2.namedWindow(window)

    def on_click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(instructions):
            points.append((x, y))

    cv2.setMouseCallback(window, on_click)
    try:
        while len(points) < len(instructions):
            display = frame.copy()
            for mark in marks:
                cv2.drawMarker(display, (int(mark[0]), int(mark[1])), (255, 255, 0),
                               cv2.MARKER_CROSS, 20, 1)
            for index, point in enumerate(points):
                cv2.circle(display, point, 5, (0, 255, 0), 2)
                cv2.putText(display, str(index + 1), point, cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
            cv2.putText(display, instructions[len(points)], (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(display, "ESC: cancel", (10, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow(window, display)
            if cv2.waitKey(20) & 0xFF == 27:
                return None
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
        return points
    finally:
        cv2.destroyWindow(window)


class ManualMeasurement:
    def __init__(self, width_mm, height_mm, csv_path, source, laser_csv_path="laser_tests.csv",
                 fixed_laser_csv_path="laser_fixed_tests.csv"):
        self.fixed_laser_csv_path = fixed_laser_csv_path
        self.laser_csv_path = laser_csv_path
        self.width_mm = width_mm
        self.height_mm = height_mm
        self.csv_path = csv_path
        self.source = str(source)
        self.matrix = None
        self.points = None
        self.frame_size = None

    def calibrate(self, frame):
        self.matrix = None
        self.points = None
        self.frame_size = None
        points = select_points(frame, [
            "Click top-left calibration point",
            "Click top-right calibration point",
            "Click bottom-right calibration point",
            "Click bottom-left calibration point",
        ])
        if points is None:
            print("Calibration cancelled.")
            return
        try:
            matrix = calibration_matrix(points, self.width_mm, self.height_mm)
        except ValueError as error:
            print(f"Calibration failed: {error}")
            return
        self.matrix = matrix
        self.points = points
        self.frame_size = frame.shape[:2]
        print("Calibration saved for this session.")

    def measure(self, frame, frame_number, captured_at):
        if self.matrix is None:
            print("Calibrate first: press c.")
            return
        if frame.shape[:2] != self.frame_size:
            print("Frame size changed; recalibrate before measuring.")
            return
        points = select_points(frame, [
            "Click the weed centre",
            "Click the observed marker centre",
        ])
        if points is None:
            print("Measurement cancelled.")
            return
        try:
            target = transform_point(self.matrix, points[0])
            marker = transform_point(self.matrix, points[1])
        except ValueError as error:
            print(f"Measurement failed: {error}")
            return
        distance = float(np.linalg.norm(target - marker))
        height, width = frame.shape[:2]
        row = dict(zip(FIELDS, [
            captured_at.astimezone(timezone.utc).isoformat(), self.source, frame_number, width, height,
            self.width_mm, self.height_mm, json.dumps(self.points),
            *points[0], *points[1], *target, *marker, distance,
        ]))
        append_measurement(self.csv_path, row)
        print(f"Distance: {distance:.2f} mm; saved to {self.csv_path}")

    def record_laser(self, frame, frame_number, captured_at, target_px, servo_angle,
                     bbox_size=None, plant_height_mm=None, fixed=False):
        """Click the laser spot on a frozen frame; log its offset from the weed centre.

        fixed=True is the fixed-laser baseline: no plant height, separate CSV."""
        if self.matrix is None:
            print("Calibrate first: press c.")
            return False
        if frame.shape[:2] != self.frame_size:
            print("Frame size changed; recalibrate before measuring.")
            return False
        points = select_points(frame, ["Click the laser spot centre (cyan cross = weed centre)"],
                               marks=[target_px])
        if points is None:
            print("Laser measurement cancelled.")
            return False
        try:
            target = transform_point(self.matrix, target_px)
            laser = transform_point(self.matrix, points[0])
        except ValueError as error:
            print(f"Measurement failed: {error}")
            return False
        error_mm = laser - target
        height, width = frame.shape[:2]
        fields = FIXED_LASER_FIELDS if fixed else LASER_FIELDS
        values = [
            captured_at.astimezone(timezone.utc).isoformat(), self.source, frame_number, width, height,
            self.width_mm, self.height_mm, json.dumps(self.points), servo_angle,
            *target_px, *points[0], *target, *laser, *error_mm,
            float(np.linalg.norm(error_mm)),
            *(bbox_size or ("", "")), bbox_size[0] * bbox_size[1] if bbox_size else "",
        ]
        if not fixed:
            values.append("" if plant_height_mm is None else plant_height_mm)
        path = self.fixed_laser_csv_path if fixed else self.laser_csv_path
        append_measurement(path, dict(zip(fields, values)), fields)
        print(f"Laser error: {np.linalg.norm(error_mm):.2f} mm; saved to {path}")
        return True
