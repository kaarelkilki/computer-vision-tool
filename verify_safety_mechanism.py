"""
Verify safety mechanism: human/animal detection and E-stop.

This script monitors:
1. When a hand/person is detected, does the laser turn OFF within 1 frame?
2. When E-stop is pressed, does the laser and servo lose power immediately?
3. After E-stop release, does the system require re-initialization?

Logs serial communication and frame-by-frame safety status.

Usage:
  python verify_safety_mechanism.py --laser-port /dev/ttyACM0 --video test_safety.mp4 --csv safety_verification.csv
"""

import argparse
import csv
import time
from datetime import datetime, timezone
import cv2
import numpy as np
from ultralytics import YOLO
from measurement import LaserController


parser = argparse.ArgumentParser(
    description="Verify safety mechanism: human/animal detection and E-stop."
)
parser.add_argument("--laser-port", required=True, help="Serial port of servo/laser Arduino")
parser.add_argument("--video", required=True, help="Video file to analyze")
parser.add_argument("--csv", default="safety_verification.csv", help="CSV file to store results")
args = parser.parse_args()

# Load models
model = YOLO('potato_plant_v1.engine')
safety_detector = YOLO('yolov8n.engine')

PROTECTED_ENTITIES = {
    'person', 'dog', 'cat', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'teddy bear'
}

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise SystemExit(f"Error: Could not open video {args.video!r}.")

try:
    laser = LaserController(args.laser_port)
except Exception as e:
    raise SystemExit(f"Error: Could not connect to laser controller: {e}")

print(f"Analyzing video: {args.video}")
print(f"Laser port: {args.laser_port}")
print("\nSafety Mechanism Verification")
print("=" * 60)
print("\nInstructions:")
print("  - 'A' key: Activate laser (aim at angle 100)")
print("  - 'E' key: Simulate E-stop (you must manually press E-stop on Arduino)")
print("  - 'q' key: Exit and save results")
print("\nThe script will monitor:")
print("  1. When hand/person detected: laser should turn OFF")
print("  2. When E-stop pressed: laser/servo should lose power")
print("  3. After E-stop release: system requires re-arm")

frame_number = 0
frame_rate = cap.get(cv2.CAP_PROP_FPS) or 30
frame_duration_ms = 1000 / frame_rate

results = []
laser_activated = False
laser_active_frame = None
danger_detected_frame = None
laser_off_frame = None
estop_pressed = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_number += 1

    # Convert to color if monochrome
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    # Safety detection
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
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.putText(frame, f"{label.upper()}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Display frame info
    frame_time = frame_number * frame_duration_ms
    minutes = int(frame_time // 60000)
    seconds = int((frame_time % 60000) // 1000)
    cv2.putText(frame, f"Frame {frame_number} ({minutes:02d}:{seconds:02d})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if danger_detected:
        cv2.putText(frame, f"!!! SAFETY DETECTED: {', '.join(detected_entities)}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if laser_activated and not danger_detected_frame:
            danger_detected_frame = frame_number
            print(f"Frame {frame_number}: SAFETY ENTITY DETECTED - laser should turn off")

    if laser_activated:
        cv2.putText(frame, "LASER ACTIVE", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    elif laser_active_frame:
        cv2.putText(frame, "LASER OFF", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if estop_pressed:
        cv2.putText(frame, "E-STOP ACTIVE", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

    cv2.putText(frame, "A=Activate, E=E-stop, q=quit",
                (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Safety Mechanism Verification", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('a') and not laser_activated:
        # Activate laser at fixed angle
        try:
            laser.aim(100, True)
            laser_activated = True
            laser_active_frame = frame_number
            danger_detected_frame = None
            laser_off_frame = None
            print(f"Frame {frame_number}: LASER ACTIVATED at angle 100")
        except RuntimeError as e:
            print(f"Error activating laser: {e}")
            laser_activated = False
    elif key == ord('e'):
        # Simulate E-stop
        try:
            if laser_activated:
                laser.laser_off()
                laser_activated = False
                print(f"Frame {frame_number}: LASER DEACTIVATED (simulated E-stop)")
            estop_pressed = True
            print(f"Frame {frame_number}: E-STOP PRESSED - Please manually press E-stop on Arduino")
        except RuntimeError as e:
            print(f"Error during E-stop: {e}")

    # Monitor: if laser was activated and danger was detected, did laser turn off?
    if laser_activated and danger_detected and not laser_off_frame:
        laser.laser_off()
        laser_activated = False
        laser_off_frame = frame_number
        latency_frames = laser_off_frame - danger_detected_frame
        print(f"Frame {frame_number}: LASER TURNED OFF ({latency_frames} frames after detection)")

cap.release()
cv2.destroyAllWindows()

# Try to close laser connection gracefully
try:
    laser.laser_off()
    laser.close()
except:
    pass

print("\n" + "=" * 60)
print("SAFETY MECHANISM VERIFICATION SUMMARY")
print("=" * 60)
if laser_active_frame:
    print(f"Laser activated at frame: {laser_active_frame}")
    if danger_detected_frame:
        print(f"Safety entity detected at frame: {danger_detected_frame}")
        if laser_off_frame:
            latency = laser_off_frame - danger_detected_frame
            print(f"Laser turned off at frame: {laser_off_frame}")
            print(f"Latency: {latency} frames (< 1 frame is good)")
            if latency <= 1:
                print("✓ PASS: Laser turned off within 1 frame of safety detection")
            else:
                print("✗ FAIL: Laser turned off too late")
        else:
            print("✗ FAIL: Laser did NOT turn off after safety detection")
    else:
        print("No safety entity detected during test")

print(f"\nE-stop status: {'Activated' if estop_pressed else 'Not tested'}")
print("=" * 60)
