"""
Measure detection quality under different lighting conditions.

This script evaluates:
- False positives (soil/stone/shadow detected as weed)
- False negatives (weed missed)
- Potato hits (how many times a potato plant was targeted)

For use with test videos recorded under three lighting conditions:
1. Uniform light (daylight/diffuse lamp)
2. Harsh light / shadows (side lamp)
3. Dim / additional light (dark + IR/LED)

Usage:
  python measure_detection_quality.py --video test_uniform.mp4 --condition uniform --csv quality_results.csv
  python measure_detection_quality.py --video test_harsh.mp4 --condition harsh --csv quality_results.csv
  python measure_detection_quality.py --video test_dim.mp4 --condition dim --csv quality_results.csv

Then manually count errors frame-by-frame using the interactive view.
"""

import argparse
import csv
import os
from datetime import datetime, timezone
import cv2
import numpy as np
from ultralytics import YOLO


parser = argparse.ArgumentParser(
    description="Measure detection quality under different lighting conditions."
)
parser.add_argument("--video", required=True, help="Video file, camera index, or camera device")
parser.add_argument("--condition", required=True, choices=["uniform", "harsh", "dim"],
                    help="Lighting condition")
parser.add_argument("--csv", default="detection_quality.csv", help="CSV file to store results")
args = parser.parse_args()

# Load models
model = YOLO('potato_plant_v1.engine')
safety_detector = YOLO('yolov8n.engine')

PROTECTED_ENTITIES = {
    'person', 'dog', 'cat', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'teddy bear'
}

source = int(args.video) if args.video.isdecimal() else args.video
live_camera = isinstance(source, int) or os.path.realpath(args.video).startswith("/dev/video")
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    raise SystemExit(f"Error: Could not open video {args.video!r}.")

MIN_PLANT_BRIGHTNESS = 100
MIN_EXCESS_GREEN = 20
kernel = np.ones((3, 3), np.uint8)

print(f"Analyzing video: {args.video}")
print(f"Lighting condition: {args.condition}")
print("\nViewing detected weeds and potatoes...")
print("Instructions:")
print("  - 'F' key: Frame with FALSE POSITIVE (soil/stone/shadow as weed)")
print("  - 'N' key: Frame with FALSE NEGATIVE (missed weed)")
print("  - 'H' key: Frame with weed (HIT - correctly detected as target)")
print("  - Select any combination of F, N and H in the image window.")
print("  - Enter: submit the frame (also accepts no labels)")
print("  - 'q': cancel without saving")
print("\nReview 50 frames; only completed reviews are saved.")

frame_number = 0
capture_error = None
cancelled = False
error_frames = {
    "false_positive": [],
    "false_negative": [],
    "hit": []
}

while frame_number < 50:
    ret, frame = cap.read()
    if not ret:
        capture_error = "Could not read the next frame before completing the review."
        break

    current_frame = frame_number + 1

    # Convert to color if monochrome
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    is_color = frame.ndim != 2
    if is_color:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    # Safety detection
    safety_results = safety_detector(frame, conf=0.5, verbose=False)[0]
    danger_detected = any(
        safety_detector.names[int(box.cls[0])].lower() in PROTECTED_ENTITIES
        for box in safety_results.boxes
    )

    # Plant detection
    yolo_results = model(frame, conf=0.25, verbose=False)[0]
    potato_boxes = [
        tuple(map(int, box.xyxy[0]))
        for box in yolo_results.boxes
        if model.names[int(box.cls[0])].lower() == 'potato_plant'
    ]

    # Weed detection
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

    rectangles = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 50:
            x, y, w, h = cv2.boundingRect(cnt)
            rectangles.append([x, y, w, h])
            rectangles.append([x, y, w, h])

    rectangles, _ = cv2.groupRectangles(rectangles, groupThreshold=1, eps=0.3)

    weed_centres = []
    for rect in rectangles:
        x, y, w, h = rect
        roi_mask = mask_cleaned[y:y+h, x:x+w]
        green_pixels = np.argwhere(roi_mask == 255)

        if len(green_pixels) > 0:
            c_y_local = int(np.mean(green_pixels[:, 0]))
            c_x_local = int(np.mean(green_pixels[:, 1]))
            cX_global = x + c_x_local
            cY_global = y + c_y_local

            inside_potato = any(
                x1 <= cX_global <= x2 and y1 <= cY_global <= y2
                for x1, y1, x2, y2 in potato_boxes
            )

            if not inside_potato and not danger_detected:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.circle(frame, (cX_global, cY_global), 5, (0, 0, 255), -1)
                weed_centres.append((cX_global, cY_global))

    # Draw potato boxes
    for x1, y1, x2, y2 in potato_boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, "POTATO", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Display frame info
    cv2.putText(frame, f"Frame {current_frame}/50",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Weeds: {len(weed_centres)}, Potatoes: {len(potato_boxes)}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    selected = set()
    while True:
        display = frame.copy()
        cv2.putText(display, "F/N/H: toggle  Enter: next  Q: cancel",
                    (10, display.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1)
        cv2.putText(display, f"Selected: {' '.join(sorted(selected)) or 'none'}",
                    (10, display.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1)
        cv2.imshow("Detection Quality Analysis", display)
        key = cv2.waitKey(10) & 0xFF
        if key in (ord('q'), ord('Q')):
            cancelled = True
            break
        if key in (10, 13):
            for label, result in (('f', "false_positive"), ('n', "false_negative"), ('h', "hit")):
                if label in selected:
                    error_frames[result].append(current_frame)
            frame_number += 1
            print(f"Frame {frame_number}/50 recorded: {' '.join(sorted(selected)) or 'none'}")
            break
        if key != 255:
            label = chr(key).lower()
            if label in ('f', 'n', 'h'):
                if label in selected:
                    selected.remove(label)
                else:
                    selected.add(label)
            elif key != ord(' '):
                print("Use F, N, H, Enter, or Q in the image window.")
        if live_camera and not cap.grab():
            capture_error = "Camera stopped delivering frames during the review."
            break
    if cancelled or capture_error:
        break

cap.release()
cv2.destroyAllWindows()

if capture_error:
    raise SystemExit(f"Error: {capture_error} Review not saved.")
if cancelled:
    print(f"Review cancelled after {frame_number}/50 frames; nothing saved.")
    raise SystemExit(0)

# Count errors
total_false_positives = len(error_frames["false_positive"])
total_false_negatives = len(error_frames["false_negative"])
total_hits = len(error_frames["hit"])
total_errors = total_false_positives + total_false_negatives

# Write results
with open(args.csv, 'a', newline='') as f:
    writer = csv.writer(f)
    
    # Write header if file is empty
    if f.tell() == 0:
        writer.writerow([
            "timestamp_utc",
            "video_file",
            "condition",
            "false_positives",
            "false_negatives",
            "hits",
            "total_errors",
            "false_positive_frames",
            "false_negative_frames",
            "hit_frames"
        ])
    
    writer.writerow([
        datetime.now(timezone.utc).isoformat(),
        args.video,
        args.condition,
        total_false_positives,
        total_false_negatives,
        total_hits,
        total_errors,
        ";".join(map(str, error_frames["false_positive"])) or "none",
        ";".join(map(str, error_frames["false_negative"])) or "none",
        ";".join(map(str, error_frames["hit"])) or "none"
    ])

print("\n" + "=" * 60)
print("DETECTION QUALITY RESULTS")
print("=" * 60)
print(f"Video: {args.video}")
print(f"Condition: {args.condition}")
print(f"Frames reviewed: {frame_number}")
print(f"\nFalse Positives: {total_false_positives} frames")
print(f"  Frames: {error_frames['false_positive']}")
print(f"\nFalse Negatives: {total_false_negatives} frames")
print(f"  Frames: {error_frames['false_negative']}")
print(f"\nHits: {total_hits} frames")
print(f"\nTotal Error Labels: {total_errors}")
print(f"\nResults appended to: {args.csv}")
print("=" * 60)
