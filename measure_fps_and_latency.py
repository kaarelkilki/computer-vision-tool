"""
Measure FPS and system latency breakdown for the detection pipeline.

This script runs the detection pipeline for a fixed number of frames
and logs timing for each stage:
- Frame capture + preprocessing
- YOLO inference (plant detection)
- YOLO inference (safety detection)
- Weed detection (greenery mask + contours)
- Total cycle time

Outputs a CSV file with per-frame timings and summary statistics.
"""

import argparse
import csv
import time
from datetime import datetime, timezone
import cv2
import numpy as np
from ultralytics import YOLO


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_float(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def parse_resolution(value):
    try:
        width, height = value.lower().split("x", maxsplit=1)
        resolution = (positive_int(width), positive_int(height))
    except (AttributeError, ValueError, argparse.ArgumentTypeError) as exc:
        raise argparse.ArgumentTypeError(
            "resolution must be specified as WIDTHxHEIGHT (for example 1920x1200)"
        ) from exc
    return resolution


def parse_resolutions(value):
    try:
        resolutions = [parse_resolution(item.strip()) for item in value.split(",")]
    except (AttributeError, argparse.ArgumentTypeError) as exc:
        raise argparse.ArgumentTypeError(
            "resolutions must be comma-separated WIDTHxHEIGHT values "
            "(for example 640x480,1280x720,1920x1200)"
        ) from exc
    if not resolutions or len(set(resolutions)) != len(resolutions):
        raise argparse.ArgumentTypeError("resolutions must be non-empty and unique")
    return resolutions


parser = argparse.ArgumentParser(
    description="Measure FPS and latency breakdown of the detection pipeline."
)
parser.add_argument("--source", default="0", help="Camera index, device path, or video file (default: 0)")
parser.add_argument("--frames", type=positive_int, default=100, help="Number of frames to process (default: 100)")
parser.add_argument("--csv", default="fps_and_latency.csv", help="CSV file to store results")
resolution_group = parser.add_mutually_exclusive_group()
resolution_group.add_argument(
    "--resolution",
    type=parse_resolution,
    help="Requested camera resolution as WIDTHxHEIGHT (default: 640x480); "
         "video files are measured at their native resolution",
)
resolution_group.add_argument(
    "--resolutions",
    type=parse_resolutions,
    help="Measure a camera at comma-separated resolutions, e.g. "
         "640x480,1280x720,1920x1200",
)
parser.add_argument("--use-tensorrt", action="store_true", help="Use TensorRT models (.engine) instead of .pt")
args = parser.parse_args()

# Load models
if args.use_tensorrt:
    model = YOLO('potato_plant_v1.engine')
    safety_detector = YOLO('yolov8n.engine')
else:
    model = YOLO('potato_plant_v1.pt')
    safety_detector = YOLO('yolov8n.pt')

PROTECTED_ENTITIES = {
    'person', 'dog', 'cat', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'teddy bear'
}

# Open video source
source = args.source
source = int(source) if source.isdecimal() else source
is_camera = isinstance(source, int) or (isinstance(source, str) and source.startswith("/dev/"))
if is_camera:
    requested_resolutions = args.resolutions or [args.resolution or (640, 480)]
else:
    if args.resolution is not None or args.resolutions is not None:
        parser.error("--resolution/--resolutions apply to camera sources; video files use their native resolution")
    requested_resolutions = [None]

MIN_PLANT_BRIGHTNESS = 100
MIN_EXCESS_GREEN = 20
kernel = np.ones((3, 3), np.uint8)

print(f"Starting latency measurement ({args.frames} frames)...")
print(f"Output: {args.csv}")
if args.use_tensorrt:
    print("Using TensorRT models (.engine)")
else:
    print("Using PyTorch models (.pt)")

# CSV columns
csv_fields = [
    "frame_number",
    "timestamp_utc",
    "requested_resolution",
    "frame_width",
    "frame_height",
    "time_capture_ms",
    "time_safety_yolo_ms",
    "time_plant_yolo_ms",
    "time_weed_detection_ms",
    "time_total_ms",
    "fps"
]

timings = []

try:
    for requested_resolution in requested_resolutions:
        if is_camera:
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_resolution[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_resolution[1])
            cap.set(cv2.CAP_PROP_FPS, 30)
        else:
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            cap.release()
            raise SystemExit(f"Error: Could not open video source {source!r}.")

        resolution_label = (
            f"{requested_resolution[0]}x{requested_resolution[1]}"
            if requested_resolution else "native"
        )
        print(f"\nMeasuring requested resolution: {resolution_label}")
        try:
            for frame_number in range(1, args.frames + 1):
                t_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    print(f"Could not read frame {frame_number}; end of video.")
                    break

                frame_height, frame_width = frame.shape[:2]
                if frame_number == 1:
                    print(f"Input resolution: {frame_width}x{frame_height}")

                # Convert to color if monochrome
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

                is_color = frame.ndim != 2
                if is_color:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = frame

                t_capture = time.perf_counter()

                # Safety detection (humans, animals)
                safety_results = safety_detector(frame, conf=0.5, verbose=False)[0]
                danger_detected = any(
                    safety_detector.names[int(box.cls[0])].lower() in PROTECTED_ENTITIES
                    for box in safety_results.boxes
                )

                t_safety_yolo = time.perf_counter()

                # Plant detection
                yolo_results = model(frame, conf=0.25, verbose=False)[0]
                potato_boxes = [
                    tuple(map(int, box.xyxy[0]))
                    for box in yolo_results.boxes
                    if model.names[int(box.cls[0])].lower() == 'potato_plant'
                ]

                t_plant_yolo = time.perf_counter()

                # Weed detection (greenery mask + contours)
                if is_color:
                    b, g, r = cv2.split(frame.astype(np.int16))
                    exg = 2 * g - r - b
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    hue_ok = cv2.inRange(hsv, (25, 40, 40), (95, 255, 255))
                    mask_cleaned = ((exg > MIN_EXCESS_GREEN) & (hue_ok > 0)).astype(np.uint8) * 255
                else:
                    _, mask_cleaned = cv2.threshold(gray, MIN_PLANT_BRIGHTNESS, 255, cv2.THRESH_BINARY)

                mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                weed_count = sum(1 for cnt in contours if cv2.contourArea(cnt) > 50)

                t_weed_detection = time.perf_counter()

                t_total = t_weed_detection - t_start
                fps = 1.0 / t_total if t_total > 0 else 0

                time_capture_ms = (t_capture - t_start) * 1000
                time_safety_yolo_ms = (t_safety_yolo - t_capture) * 1000
                time_plant_yolo_ms = (t_plant_yolo - t_safety_yolo) * 1000
                time_weed_detection_ms = (t_weed_detection - t_plant_yolo) * 1000
                time_total_ms = t_total * 1000

                timings.append({
                    "frame_number": frame_number,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "requested_resolution": resolution_label,
                    "frame_width": frame_width,
                    "frame_height": frame_height,
                    "time_capture_ms": f"{time_capture_ms:.2f}",
                    "time_safety_yolo_ms": f"{time_safety_yolo_ms:.2f}",
                    "time_plant_yolo_ms": f"{time_plant_yolo_ms:.2f}",
                    "time_weed_detection_ms": f"{time_weed_detection_ms:.2f}",
                    "time_total_ms": f"{time_total_ms:.2f}",
                    "fps": f"{fps:.2f}"
                })

                if frame_number % 10 == 0 or frame_number == 1:
                    print(f"Frame {frame_number:3d}: {fps:6.2f} FPS, total {time_total_ms:7.2f} ms")
        finally:
            cap.release()

finally:
    cv2.destroyAllWindows()

# Write results to CSV
with open(args.csv, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=csv_fields)
    writer.writeheader()
    writer.writerows(timings)

# Calculate and print summary statistics
if timings:
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    for resolution_label in dict.fromkeys(t["requested_resolution"] for t in timings):
        resolution_timings = [t for t in timings if t["requested_resolution"] == resolution_label]
        fps_values = [float(t["fps"]) for t in resolution_timings]
        total_ms_values = [float(t["time_total_ms"]) for t in resolution_timings]
        capture_ms_values = [float(t["time_capture_ms"]) for t in resolution_timings]
        safety_yolo_ms_values = [float(t["time_safety_yolo_ms"]) for t in resolution_timings]
        plant_yolo_ms_values = [float(t["time_plant_yolo_ms"]) for t in resolution_timings]
        weed_ms_values = [float(t["time_weed_detection_ms"]) for t in resolution_timings]
        actual_resolution = (
            f"{resolution_timings[0]['frame_width']}x{resolution_timings[0]['frame_height']}"
        )

        print(f"\nRequested resolution: {resolution_label} (actual: {actual_resolution})")
        print("FPS (requirement: ≥ 25 FPS)")
        print(f"  Average:  {np.mean(fps_values):.2f} FPS")
        print(f"  Min:      {np.min(fps_values):.2f} FPS")
        print(f"  Max:      {np.max(fps_values):.2f} FPS")
        print(f"  Std Dev:  {np.std(fps_values):.2f} FPS")

        print("Total Latency (requirement: ≤ 100 ms)")
        print(f"  Average:  {np.mean(total_ms_values):.2f} ms")
        print(f"  Min:      {np.min(total_ms_values):.2f} ms")
        print(f"  Max:      {np.max(total_ms_values):.2f} ms")

        print("Latency Breakdown (average):")
        print(f"  Frame capture + preprocess: {np.mean(capture_ms_values):.2f} ms")
        print(f"  Safety YOLO inference:      {np.mean(safety_yolo_ms_values):.2f} ms")
        print(f"  Plant YOLO inference:       {np.mean(plant_yolo_ms_values):.2f} ms")
        print(f"  Weed detection (mask+contours): {np.mean(weed_ms_values):.2f} ms")

    print(f"\nResults saved to: {args.csv}")
    print("=" * 60)
