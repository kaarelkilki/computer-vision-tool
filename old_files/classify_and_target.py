"""
This script is designed to detect potato plants and weeds in a given image 
using the YOLO model and OpenCV. The detected potato plants are highlighted 
with blue boxes, while the detected weeds are highlighted with red boxes and 
marked with a laser dot.
"""

import time
import cv2
import numpy as np
from ultralytics import YOLO

start_time = time.time()

# 1. Load YOLO model and image
model = YOLO('best.pt')
image = cv2.imread('testing_files/my_image_from_field.jpg')
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 2. Feed the ENTIRE image to YOLO
# conf=0.25 (you can adjust the sensitivity so that it doesn't mistake grass for potatoes)
yolo_results = model(image, conf=0.25, verbose=False)[0]

# Collect all the coordinates of the potato boxes found by YOLO
potato_boxes = []
for box in yolo_results.boxes:
    class_id = int(box.cls[0])
    label = model.names[class_id]

    if label.lower() == 'potato_plant':
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        potato_boxes.append((x1, y1, x2, y2))
        # Draw a blue box around the potato plant
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(image, "POTATO", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

# 3. OpenCV mask for green areas (everything green becomes white, everything else black)
lower_green = np.array([25, 30, 30])
upper_green = np.array([90, 255, 255])
mask = cv2.inRange(hsv, lower_green, upper_green)
kernel = np.ones((3, 3), np.uint8)
mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

# Find contours (all green patches in the field)
contours, _ = cv2.findContours(
    mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

rectangles = []
for cnt in contours:
    if cv2.contourArea(cnt) > 50:
        x, y, w, h = cv2.boundingRect(cnt)
        rectangles.append([x, y, w, h])

# 4. Check if the detected green patches are inside any of the YOLO-detected potato boxes
for rect in rectangles:
    x, y, w, h = rect

    # Calculate the center of the box
    roi_mask = mask_cleaned[y:y+h, x:x+w]
    green_pixels = np.argwhere(roi_mask == 255)

    if len(green_pixels) > 0:
        c_y_local = int(np.mean(green_pixels[:, 0]))
        c_x_local = int(np.mean(green_pixels[:, 1]))
        cX_global = x + c_x_local
        cY_global = y + c_y_local

        # Check if this point is inside ANY YOLO-detected potato box
        inside_potato = False
        for (x1, y1, x2, y2) in potato_boxes:
            if x1 <= cX_global <= x2 and y1 <= cY_global <= y2:
                inside_potato = True
                break

        # If the point is NOT inside a potato box, it's considered a weed -> LASER TARGET!
        if not inside_potato:
            cv2.rectangle(image, (x, y), (x+w, y+h),
                          (0, 0, 255), 1)  # Red weed box
            cv2.circle(image, (cX_global, cY_global), 3,
                       (0, 0, 255), -1)  # Laser dot

print(f"Code execution time: {time.time() - start_time:.4f} seconds")

# Display the result
cv2.imshow('Plant detection and laser targeting', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
