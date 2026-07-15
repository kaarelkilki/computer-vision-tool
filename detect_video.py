"""
This script is designed to detect potato plants and weeds in a given video
using the YOLO model and OpenCV. The detected potato plants are highlighted
with blue boxes, while the detected weeds are highlighted with red boxes and
marked with a laser dot.
"""

import time
import cv2
import numpy as np
from ultralytics import YOLO

# 1. Load models
model = YOLO('best.pt')  # Custom model for potato/weed detection
human_detector = YOLO('yolov8n.pt')  # Pre-trained model for human detection

# 2. Open video file (replace with your video path, or use 0 for webcam)
# VIDEO_PATH = 'testing_files/mudeli-treenimine.mp4'
VIDEO_PATH = 'testing_files/human-video.mp4'  # For testing human detection
cap = cv2.VideoCapture(VIDEO_PATH)

# Check if video opened successfully
if not cap.isOpened():
    print("Error: Could not open video file.")
    exit()

lower_green = np.array([25, 30, 30])
upper_green = np.array([90, 255, 255])
kernel = np.ones((3, 3), np.uint8)

print("Processing started. Press 'q' to close the window...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read the frame.")
        break

    start_time = time.time()

    # --- HUMAN DETECTION FOR SAFETY ---
    human_results = human_detector(frame, conf=0.5, verbose=False)[0]
    human_detected = False

    for box in human_results.boxes:
        class_id = int(box.cls[0])
        label = human_detector.names[class_id]

        if label.lower() == 'person':
            human_detected = True
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Draw yellow box around detected human
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.putText(frame, "HUMAN DETECTED", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # --- YOUR OPTIMIZED LOGIC ---
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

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

    # OpenCV mask
    mask = cv2.inRange(hsv, lower_green, upper_green)
    mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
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

            if not inside_potato and not human_detected:
                # Only activate laser targeting if NO human detected
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 1)
                cv2.circle(frame, (cX_global, cY_global), 3, (0, 0, 255), -1)

    # Display large warning if human detected
    if human_detected:
        h, w = frame.shape[:2]
        # Semi-transparent red overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 150), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Large warning text
        warning_text = "!!! LASER SYSTEM DEACTIVATED !!!"
        cv2.putText(frame, warning_text, (50, 60),
                    cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 255), 4)
        cv2.putText(frame, "HUMAN IN DETECTION ZONE", (50, 110),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 3)

    # Calculating FPS and displaying it on the frame
    fps = 1 / (time.time() - start_time)
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display the current video frame
    cv2.imshow('Real-time Weed Control', frame)

    # Press 'q' key to manually close the video
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
