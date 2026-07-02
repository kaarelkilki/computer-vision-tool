"""
This module detects green areas in an image using OpenCV.
It converts the image to HSV color space, creates a mask for green colors,
applies noise reduction, finds contours of green areas, and draws rectangles
around them.
"""

import cv2
import numpy as np

# 1. Load image
image = cv2.imread('testing_files/my_image_from_field.jpg')
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 2. Green color range in HSV (you can tune these values)
lower_green = np.array([25, 30, 30])
upper_green = np.array([90, 255, 255])

# 3. Create mask (everything green becomes white, everything else black)
mask = cv2.inRange(hsv, lower_green, upper_green)

# Noise reduction (removes small spots from the soil)
kernel = np.ones((3, 3), np.uint8)
mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

# 4. Find contours of green plants
contours, _ = cv2.findContours(
    mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

rectangles = []
confidences = []

# 5. Collect all boxes
for cnt in contours:
    if cv2.contourArea(cnt) > 50:
        x, y, w, h = cv2.boundingRect(cnt)
        rectangles.append([x, y, w, h])
        rectangles.append([x, y, w, h])

# 6. Group overlapping boxes
# groupThreshold=1 means that boxes overlapping with at least 1 other box will be merged
# eps=0.2 determines how close boxes need to be to merge (increase this for more aggressive merging)
rectangles, weights = cv2.groupRectangles(
    rectangles, groupThreshold=1, eps=0.3)

# 7. Draw the boxes
for rect in rectangles:
    x, y, w, h = rect
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

# 8. Show result
cv2.imshow('Detected Greenery (NMS cleaned)', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
