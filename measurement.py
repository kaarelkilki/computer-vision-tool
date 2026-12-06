"""Manual, image-based distance measurements; no hardware control."""

import csv
import json
import math
import os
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


def append_measurement(path, row):
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists:
        with open(path, newline="", encoding="utf-8") as file:
            if next(csv.reader(file), None) != FIELDS:
                raise ValueError(f"CSV header in {path!r} does not match the measurement format.")
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def select_points(frame, instructions):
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
    def __init__(self, width_mm, height_mm, csv_path, source):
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
