"""
This script is designed to detect potato plants and weeds in a given video
using the YOLO model and OpenCV. The detected potato plants are highlighted
with blue boxes, while the detected weeds are highlighted with red boxes and
marked with a laser dot.

Visual warnings: suppresses target markers when listed people or animals are
detected. This script does not control a laser or provide a safety interlock.
"""

import argparse
import csv
import math
import time
from datetime import datetime, timezone
import cv2
import numpy as np
from ultralytics import YOLO
from measurement import Killzone, LaserController, ManualMeasurement, select_points


def positive_float(value):
    """Validate that the input is a finite positive float."""
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


# 1. Load models
model = YOLO('potato_plant_v1.engine')  # Custom model for potato  detection
# Pre-trained model for human and animal detection
safety_detector = YOLO('yolov8n.engine')

# Define protected animal classes (YOLO class names)
PROTECTED_ENTITIES = {
    'person', 'dog', 'cat', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'teddy bear'
}

# 2. Open a camera index, device path, or video file.
parser = argparse.ArgumentParser(
    description="Detect plants in a video stream.")
parser.add_argument("--source", default="0",
                    help="Camera index, device path, or video file (default: 0)")
parser.add_argument("--measure", action="store_true",
                    help="Enable manual distance measurements")
parser.add_argument("--calibration-width-mm", type=positive_float,
                    help="Distance between calibration points horizontally")
parser.add_argument("--calibration-height-mm", type=positive_float,
                    help="Distance between calibration points vertically")
parser.add_argument("--measurement-csv",
                    default="measurements.csv", help="CSV file for measurements")
parser.add_argument(
    "--timing-csv", help="CSV file for per-frame timing data (for FPS/latency analysis)")
parser.add_argument(
    "--laser-port", help="Serial port of the servo/laser Arduino (e.g. /dev/ttyACM0); enables laser accuracy tests")
parser.add_argument("--laser-csv", default="laser_tests.csv",
                    help="CSV file for laser accuracy tests")
parser.add_argument("--fixed-angle", type=int,
                    help="Fixed-laser baseline: keep the servo at this angle (no killzone, no plant height) and log to --fixed-laser-csv")
parser.add_argument("--fixed-laser-csv", default="laser_fixed_tests.csv",
                    help="CSV file for fixed-laser tests")
parser.add_argument("--sweep-angles", default="85,90,95,100,105,110,115,120,125",
                    help="Comma-separated servo angles used to find the killzone")
parser.add_argument("--killzone-tolerance-px", type=positive_float,
                    default=15, help="Max distance of a weed from the killzone line")
parser.add_argument("--settle-seconds", type=positive_float, default=0.7,
                    help="Wait after the laser turns on before the frame is frozen (camera latency)")
parser.add_argument("--servo-settle-base", type=positive_float, default=0.3,
                    help="Fixed wait (s) after each servo move before the laser fires")
parser.add_argument("--servo-settle-per-degree", type=positive_float,
                    default=0.01, help="Extra wait (s) per degree of servo travel")
args = parser.parse_args()
if args.laser_port and not args.measure:
    parser.error("--laser-port requires --measure")
if args.fixed_angle is not None and not args.laser_port:
    parser.error("--fixed-angle requires --laser-port")
sweep_angles = [int(a) for a in args.sweep_angles.split(",")]
if args.measure and (args.calibration_width_mm is None or args.calibration_height_mm is None):
    parser.error(
        "--measure requires --calibration-width-mm and --calibration-height-mm")
source = args.source
source = int(source) if source.isdecimal() else source
measurement = (ManualMeasurement(args.calibration_width_mm, args.calibration_height_mm,
                                 args.measurement_csv, source, args.laser_csv,
                                 args.fixed_laser_csv) if args.measure else None)

# Open timing CSV file if requested
timing_csv_file = None
timing_csv_writer = None
if args.timing_csv:
    timing_csv_file = open(args.timing_csv, 'w', newline='')
    timing_csv_writer = csv.DictWriter(timing_csv_file, fieldnames=[
        'frame_number', 'timestamp_utc', 'time_capture_ms', 'time_safety_yolo_ms',
        'time_plant_yolo_ms', 'time_weed_detection_ms', 'time_total_ms', 'fps'
    ])
    timing_csv_writer.writeheader()
    print(f"Timing data will be logged to: {args.timing_csv}")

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

laser = LaserController(args.laser_port, settle_base_s=args.servo_settle_base,
                        settle_per_degree_s=args.servo_settle_per_degree) if args.laser_port else None
killzone = None
fixed_spot = None
armed = False


def grab_fresh_frame(seconds):
    """Keep reading so the camera buffer holds up-to-date frames, return the last."""
    deadline = time.time() + seconds
    frame = None
    while time.time() < deadline or frame is None:
        ret, frame = cap.read()
        if not ret:
            return None
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def protected_entities_in(frame):
    """Return the protected labels (people, animals) the safety model sees in the frame."""
    results = safety_detector(frame, conf=0.5, verbose=False)[0]
    found = {safety_detector.names[int(box.cls[0])] for box in results.boxes}
    return sorted(label for label in found if label.lower() in PROTECTED_ENTITIES)


def area_is_clear():
    """Check a fresh frame before the laser is switched on during calibration."""
    frame = grab_fresh_frame(0.2)
    if frame is None:
        return False
    found = protected_entities_in(frame)
    if found:
        print(f"Calibration blocked: {', '.join(found)} detected. Clear the area and try again.")
    return not found


def find_killzone():
    """Fire the laser at several servo angles and click each spot to fit the killzone line."""
    samples = []
    if not area_is_clear():
        return None
    try:
        for angle in sweep_angles:
            if not area_is_clear():
                print("Killzone setup cancelled.")
                return None
            angle = laser.aim(angle, True)
            frozen = grab_fresh_frame(args.settle_seconds)
            if frozen is None:
                break
            laser.laser_off()
            found = protected_entities_in(frozen)
            if found:
                print(f"Killzone setup cancelled: {', '.join(found)} detected while the laser was on.")
                return None
            points = select_points(
                frozen, [f"Click the laser spot at servo angle {angle}"])
            if points is None:
                print("Killzone setup cancelled.")
                return None
            samples.append((angle, *points[0]))
    finally:
        laser.laser_off()
    try:
        zone = Killzone(samples)
    except ValueError as error:
        print(f"Killzone failed: {error}")
        return None
    print(f"Killzone saved for this session ({len(samples)} points, "
          f"line RMS {zone.line_rms_px:.1f} px, angle fit RMS {zone.fit_rms_deg:.2f} deg).")
    return zone


def ask_plant_height_mm():
    """Ask for the weed height after the shot; empty answer skips it."""
    while True:
        answer = input(
            "Plant height above ground in mm (Enter to skip): ").strip().replace(",", ".")
        if not answer:
            return None
        try:
            height = float(answer)
        except ValueError:
            height = -1
        if height >= 0:
            return height
        print("Enter a non-negative number.")


def find_fixed_spot():
    """Fire the laser at the fixed angle once and click where the spot lands."""
    if not area_is_clear():
        return None
    try:
        laser.aim(args.fixed_angle, True)
        frozen = grab_fresh_frame(args.settle_seconds)
    finally:
        laser.laser_off()
    if frozen is None:
        return None
    found = protected_entities_in(frozen)
    if found:
        print(f"Fixed spot setup cancelled: {', '.join(found)} detected while the laser was on.")
        return None
    points = select_points(
        frozen, ["Click the laser spot (fixed killzone point)"])
    if points is None:
        print("Fixed spot setup cancelled.")
        return None
    print(f"Fixed laser spot saved for this session: {points[0]}.")
    return points[0]


def run_fixed_laser_test(target, frame_number, bbox_size):
    """Fire at the fixed servo angle and log the spot's distance from the weed centre."""
    angle = laser.aim(args.fixed_angle, True)
    try:
        frozen = grab_fresh_frame(args.settle_seconds)
    finally:
        laser.laser_off()
    if frozen is None:
        return
    measurement.record_laser(frozen, frame_number, datetime.now(timezone.utc), target, angle,
                             bbox_size, fixed=True)


def run_laser_test(target, frame_number, bbox_size):
    """Aim at the weed, freeze the frame and let the user click the laser spot."""
    angle = laser.aim(killzone.angle_for(target), True)
    try:
        frozen = grab_fresh_frame(args.settle_seconds)
    finally:
        laser.laser_off()
    if frozen is None:
        return
    measurement.record_laser(frozen, frame_number, datetime.now(timezone.utc), target, angle,
                             bbox_size, ask_plant_height_mm())


# Monochrome only: pixels brighter than this value are vegetation candidates.
# Tune this value to the camera and lighting (0-255).
MIN_PLANT_BRIGHTNESS = 100
# Minimum excess-green value (2G - R - B) for a pixel to count as vegetation in
# color streams. Raise to be stricter, lower to catch pale leaves.
MIN_EXCESS_GREEN = 20
kernel = np.ones((3, 3), np.uint8)

print("Processing started. Press 'q' to close the window...")
if measurement:
    print("Press 'c' to calibrate or 'm' to measure on the current frame.")
if laser and args.fixed_angle is not None:
    print(f"Fixed-laser mode (servo {args.fixed_angle}): press 'k' to mark the laser spot, then move "
          "the camera over a weed and press 't' (the weed closest to the spot is fired at; "
          "disarms itself after every measurement).")
elif laser:
    print("Press 'k' to find the killzone, then 't' to arm/disarm the laser test "
          "(disarms itself after every measurement).")

frame_number = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read the frame.")
        break
    frame_number += 1
    captured_at = datetime.now(timezone.utc)

    t_start_cycle = time.perf_counter()

    is_color = frame.ndim != 2
    if frame.ndim == 2:
        gray = frame
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    measurement_frame = frame.copy() if measurement else None
    start_time = time.time()

    t_capture = time.perf_counter()

    # --- SAFETY DETECTION (HUMANS AND ANIMALS) ---
    safety_results = safety_detector(frame, conf=0.5, verbose=False)[0]
    t_safety_yolo = time.perf_counter()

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
    t_plant_yolo = time.perf_counter()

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

    if is_color:
        # Vegetation: green dominates red and blue (excess green) and the hue is green.
        b, g, r = cv2.split(frame.astype(np.int16))
        exg = 2 * g - r - b
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hue_ok = cv2.inRange(hsv, (25, 40, 40), (95, 255, 255))
        mask_cleaned = ((exg > MIN_EXCESS_GREEN) & (
            hue_ok > 0)).astype(np.uint8) * 255
    else:
        # In a monochrome stream, use brightness instead of color.
        _, mask_cleaned = cv2.threshold(
            gray, MIN_PLANT_BRIGHTNESS, 255, cv2.THRESH_BINARY)
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(
        mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    weed_centres = []
    weed_sizes = {}
    rectangles = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 50:
            x, y, w, h = cv2.boundingRect(cnt)
            rectangles.append([x, y, w, h])
            rectangles.append([x, y, w, h])

    rectangles, weights = cv2.groupRectangles(
        rectangles, groupThreshold=1, eps=0.3)

    t_weed_detection = time.perf_counter()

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
                weed_centres.append((cX_global, cY_global))
                weed_sizes[(cX_global, cY_global)] = (int(w), int(h))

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

    if fixed_spot:
        cv2.drawMarker(frame, fixed_spot, (255, 0, 255),
                       cv2.MARKER_CROSS, 30, 2)
        cv2.putText(frame, "LASER SPOT", (fixed_spot[0] + 8, fixed_spot[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    if killzone:
        killzone.draw(frame, args.killzone_tolerance_px)
    if armed:
        cv2.putText(frame, "LASER TEST ARMED", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Calculate and log timing if requested
    t_end_cycle = time.perf_counter()
    t_cycle_total = t_end_cycle - t_start_cycle
    fps = 1.0 / t_cycle_total if t_cycle_total > 0 else 0

    if timing_csv_writer:
        time_capture_ms = (t_capture - t_start_cycle) * 1000
        time_safety_yolo_ms = (t_safety_yolo - t_capture) * 1000
        time_plant_yolo_ms = (t_plant_yolo - t_safety_yolo) * 1000
        time_weed_detection_ms = (t_weed_detection - t_plant_yolo) * 1000
        time_total_ms = t_cycle_total * 1000

        timing_csv_writer.writerow({
            'frame_number': frame_number,
            'timestamp_utc': captured_at.isoformat(),
            'time_capture_ms': f"{time_capture_ms:.2f}",
            'time_safety_yolo_ms': f"{time_safety_yolo_ms:.2f}",
            'time_plant_yolo_ms': f"{time_plant_yolo_ms:.2f}",
            'time_weed_detection_ms': f"{time_weed_detection_ms:.2f}",
            'time_total_ms': f"{time_total_ms:.2f}",
            'fps': f"{fps:.2f}"
        })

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
    elif laser and args.fixed_angle is not None and key == ord('k'):
        armed = False
        try:
            fixed_spot = find_fixed_spot() or fixed_spot
        except RuntimeError as error:
            print(f"Fixed spot setup aborted: {error}")
    elif laser and key == ord('k'):
        armed = False
        try:
            killzone = find_killzone()
        except RuntimeError as error:
            killzone = None
            print(f"Killzone setup aborted: {error}")
    elif laser and key == ord('t'):
        armed = not armed and (
            fixed_spot is not None if args.fixed_angle is not None else killzone is not None)
        print("Laser test armed." if armed else "Laser test disarmed (find the killzone first with k).")

    if armed and args.fixed_angle is not None and not danger_detected and weed_centres:
        armed = False
        target = min(weed_centres, key=lambda c: math.dist(c, fixed_spot))
        if measurement.matrix is None:
            print("Calibrate first: press c.")
        else:
            try:
                run_fixed_laser_test(target, frame_number, weed_sizes[target])
            except RuntimeError as error:
                print(f"Laser test aborted: {error}")
    elif armed and args.fixed_angle is None and not danger_detected:
        in_zone = [c for c in weed_centres if killzone.contains(
            c, args.killzone_tolerance_px)]
        if in_zone:
            armed = False
            target = min(in_zone, key=killzone.offset_px)
            if measurement.matrix is None:
                print("Calibrate first: press c.")
            else:
                try:
                    run_laser_test(target, frame_number, weed_sizes[target])
                except RuntimeError as error:
                    print(f"Laser test aborted: {error}")

if laser:
    laser.close()
if timing_csv_file:
    timing_csv_file.close()
    if args.timing_csv:
        print(f"\nTiming data saved to: {args.timing_csv}")
cap.release()
cv2.destroyAllWindows()
