"""
This script is designed to detect potato plants and weeds in a given video
using the YOLO model and OpenCV. The detected potato plants are highlighted
with blue boxes, while the detected weeds are highlighted with red boxes and
marked with a laser dot.

Visual warnings: suppresses target markers when listed people or animals are
detected. This script does not control a laser or provide a safety interlock.
"""

import argparse
import time
from datetime import datetime, timezone
import cv2
import numpy as np
from ultralytics import YOLO
from measurement import ManualMeasurement


def positive_float(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number

# 1. Load models
model = YOLO('potato_plant_v1.engine')  # Custom model for potato detection
# Pre-trained model for human and animal detection
safety_detector = YOLO('yolov8n.engine')

# Define protected animal classes (YOLO class names)
PROTECTED_ENTITIES = {
    'person', 'dog', 'cat', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'teddy bear'
}

# 2. Open a camera index, device path, or video file.
parser = argparse.ArgumentParser(description="Detect plants in a video stream.")
parser.add_argument("--source", default="0", help="Camera index, device path, or video file (default: 0)")
parser.add_argument("--measure", action="store_true", help="Enable manual distance measurements")
parser.add_argument("--calibration-width-mm", type=positive_float, help="Distance between calibration points horizontally")
parser.add_argument("--calibration-height-mm", type=positive_float, help="Distance between calibration points vertically")
parser.add_argument("--measurement-csv", default="measurements.csv", help="CSV file for measurements")
args = parser.parse_args()
if args.measure and (args.calibration_width_mm is None or args.calibration_height_mm is None):
    parser.error("--measure requires --calibration-width-mm and --calibration-height-mm")
source = args.source
source = int(source) if source.isdecimal() else source
measurement = (ManualMeasurement(args.calibration_width_mm, args.calibration_height_mm,
                                 args.measurement_csv, source) if args.measure else None)
if isinstance(source, int) or (isinstance(source, str) and source.startswith("/dev/")):
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
else:
    cap = cv2.VideoCapture(source)

# Check if video opened successfully
if not cap.isOpened():
    raise SystemExit(f"Error: Could not open video source {source!r}.")

# Pixels brighter than this value are treated as vegetation candidates.
# Tune this value to the camera and lighting (0-255).
MIN_PLANT_BRIGHTNESS = 100
kernel = np.ones((3, 3), np.uint8)

print("Processing started. Press 'q' to close the window...")
if measurement:
    print("Press 'c' to calibrate or 'm' to measure on the current frame.")

frame_number = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read the frame.")
        break
    frame_number += 1
    captured_at = datetime.now(timezone.utc)

    if frame.ndim == 2:
        gray = frame
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    measurement_frame = frame.copy() if measurement else None
    start_time = time.time()

    # --- SAFETY DETECTION (HUMANS AND ANIMALS) ---
    safety_results = safety_detector(frame, conf=0.5, verbose=False)[0]
    danger_detected = False
    detected_entities = []

    for box in safety_results.boxes:
        class_id = int(box.cls[0])
        label = safety_detector.names[class_id]

        if label.lower() in PROTECTED_ENTITIES:
            danger_detected = True
            detected_entities.append(label)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Draw yellow box around detected entity
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.putText(frame, f"{label.upper()} DETECTED", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # YOLO detection on the frame
    yolo_results = model(frame, conf=0.25, verbose=False)[0]

    potato_boxes = []
    for box in yolo_results.boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]

        if label.lower() == 'potato_plant':
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            potato_boxes.append((x1, y1, x2, y2))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, "POTATO", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # In a monochrome stream, use brightness instead of HSV color.
    _, mask_cleaned = cv2.threshold(
        gray, MIN_PLANT_BRIGHTNESS, 255, cv2.THRESH_BINARY)
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(
        mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rectangles = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 50:
            x, y, w, h = cv2.boundingRect(cnt)
            rectangles.append([x, y, w, h])
            rectangles.append([x, y, w, h])

    rectangles, weights = cv2.groupRectangles(
        rectangles, groupThreshold=1, eps=0.3)

    # Control and targeting logic
    for rect in rectangles:
        x, y, w, h = rect
        roi_mask = mask_cleaned[y:y+h, x:x+w]
        green_pixels = np.argwhere(roi_mask == 255)

        if len(green_pixels) > 0:
            c_y_local = int(np.mean(green_pixels[:, 0]))
            c_x_local = int(np.mean(green_pixels[:, 1]))
            cX_global = x + c_x_local
            cY_global = y + c_y_local

            inside_potato = False
            for (x1, y1, x2, y2) in potato_boxes:
                if x1 <= cX_global <= x2 and y1 <= cY_global <= y2:
                    inside_potato = True
                    break

            if not inside_potato and not danger_detected:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 1)
                cv2.circle(frame, (cX_global, cY_global), 3, (0, 0, 255), -1)

    # Display large warning if human or animal detected
    if danger_detected:
        h, w = frame.shape[:2]
        # Semi-transparent red overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 150), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Large warning text
        warning_text = "!!! PROTECTED ENTITY DETECTED !!!"
        cv2.putText(frame, warning_text, (50, 60),
                    cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 255), 4)

        # Display detected entities
        entities_text = ", ".join(set(detected_entities)).upper()
        detection_msg = f"PROTECTED ENTITY: {entities_text}"
        cv2.putText(frame, detection_msg, (50, 110),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 3)

    # Calculating FPS and displaying it on the frame
    fps = 1 / (time.time() - start_time)
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display the current video frame
    cv2.imshow('Real-time Weed Control', frame)

    # Press 'q' key to manually close the video
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if measurement and key == ord('c'):
        measurement.calibrate(measurement_frame)
    elif measurement and key == ord('m'):
        measurement.measure(measurement_frame, frame_number, captured_at)

cap.release()
cv2.destroyAllWindows()
