# Computer Vision Tool for Laser-Based Weed Elimination

## 📋 Project Overview

This repository contains the computer vision system for an autonomous weed-killing robot using laser technology, developed as part of a higher applied studies thesis. The system uses YOLOv8 deep learning models combined with OpenCV image processing to distinguish between potato plants and weeds in real-time, enabling precise targeting for laser-based weed elimination.

## 🎯 Thesis Objective

The main goal of this thesis is to develop an intelligent agricultural module capable of:

- Identifying and classifying potato plants vs. weeds in field conditions
- Precisely targeting weeds with laser systems for chemical-free weed control
- Operating autonomously in real agricultural environments and systems
- Contributing to sustainable farming practices through selective weed elimination
- Shutting down laser targeting in case of human or animal in sight

## 🔧 Technical Approach

The system employs a two-stage detection pipeline:

1. **YOLO-based Classification**: A custom-trained YOLOv8 model (`best.pt`) identifies potato plants with high accuracy
2. **Brightness Filtering**: OpenCV finds bright areas in grayscale images as vegetation candidates
3. **Differential Detection**: The system marks candidates outside potato bounding boxes as possible weeds
4. **Target Marking**: Detected weeds are marked with virtual laser dots, indicating precise targeting coordinates for the laser elimination system

### Key Features

- Real-time video processing capability
- Adjustable confidence thresholds for varying field conditions
- Morphological operations for noise reduction
- Bounding box grouping to prevent duplicate detections
- Visual feedback with color-coded detection boxes:
  - **Blue boxes**: Potato plants (protected)
  - **Red boxes with laser dots**: Weeds (targets)
- **Visual warning**: Suppresses target markers when listed humans or animals are detected
  - Monitors for: humans, dogs, cats, horses, sheep, cows, elephants, bears, zebras, giraffes
  - Warning displayed on screen when a listed entity is detected
  - This is not a safety interlock and cannot guarantee detection

The script draws markers only; it does not control or deactivate a laser. Do not
rely on these detections to protect people or animals.

## 📁 Repository Structure

```
computer-vision-tool/
├── best.pt                    # Trained YOLOv8 model for potato plant detection
├── yolov8n.pt                 # Pre-trained YOLOv8 model for human/animal detection
├── detect_video.py            # Main video processing pipeline with visual warnings
├── convert.py                 # TensorRT conversion script for Jetson deployment
├── testing_files/             # Sample images and videos for testing
├── old_files/                 # Previous versions and deprecated scripts
│   ├── classify_and_target.py
│   └── detect_greenery.py
└── README.md                  # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for real-time processing)

### Setup

#### Jetson Orin Nano (JetPack 7)

The following creates a project-local environment with CUDA-enabled PyTorch and
OpenCV 4 (OpenCV 5 does not provide the `groupRectangles` API used here):

```bash
sudo apt install python3.12-venv
python3 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install 'opencv-python>=4.6,<5' ultralytics
.venv/bin/python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

On the tested Jetson, PyTorch 2.14.1+cu130 warns that its published CUDA
build does not support Orin's compute capability, although both models ran
on CUDA for a single frame. Do not treat this as verified GPU compatibility
or sustained operation.

#### General setup

1. Clone the repository:

```bash
git clone https://github.com/kaarelkilki/computer-vision-tool.git
cd computer-vision-tool
```

2. Create an environment and install required dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'opencv-python>=4.6,<5' ultralytics
```

3. Ensure both model files are in the root directory:
   - `best.pt` - Custom trained model for potato plant detection
   - `yolov8n.pt` - Pre-trained model for human/animal detection

## 💻 Usage

### Video Processing (Main Script)

Process video footage with visual warnings:

```bash
.venv/bin/python detect_video.py
```

The default source is camera index `0`. To select another camera or a video:

```bash
.venv/bin/python detect_video.py --source 1
.venv/bin/python detect_video.py --source /path/to/video.mp4
```

On Linux, `ls -l /dev/v4l/by-id/` lists stable camera device paths, which can
also be passed to `--source`. A desktop display is needed for the OpenCV window.

**Features:**

- Processes video frame-by-frame with dual YOLO models
- Visual warning when a listed human or animal is detected
- Press 'q' to exit the video window

### Manual distance logging

This optional prototype measures the distance between two manually selected
points. It does not detect a laser spot, control the Arduino, or activate a
laser. Test with the laser disconnected and a safe visible marker.

1. Make a rectangle of four visible points on a flat calibration sheet. Measure
   the horizontal and vertical distances **between the point centres** in
   millimetres. Place the sheet at the height of the points to be measured.
2. Start the program with those measurements, for example:

   ```bash
   .venv/bin/python detect_video.py --measure --calibration-width-mm 232 --calibration-height-mm 117
   ```

   Replace the example dimensions with your own. Use `--source` as usual and
   optionally `--measurement-csv /path/to/measurements.csv` to choose the log.
3. With the calibration sheet visible, press `c` in the video window. On the
   frozen, unannotated image, click the four points in this order: top-left,
   top-right, bottom-right, bottom-left. Press Escape to cancel. Starting a new
   calibration clears the previous one, even if cancelled or invalid.
4. Remove the sheet without changing the camera's height or orientation. Press
   `m` to freeze a frame, then click the weed centre and the observed marker
   centre. Each completed measurement is appended to the CSV and its distance
   is printed. Press Escape to cancel; `q` exits the video.

The CSV records the image coordinates, calibrated plane coordinates,
calibration points and dimensions, frame number, source, UTC capture time and
distance. It does not save images. The centre and marker are selected manually;
the log does not independently verify a hit or the detection. Frame timestamps
are capture times, not necessarily event times.

The calculation assumes that the selected points lie on the same flat plane as
the calibration points and that the camera pose and lens settings do not change.
Recalibrate after changes to height, tilt, focus or zoom. Lens distortion,
uneven soil, clicking error and extrapolation beyond the calibration rectangle
can introduce significant error; validate against independent known distances
before using the results in a thesis. Calibration is kept only until the program
exits.

### TensorRT Conversion for Jetson Deployment

Convert models to TensorRT format for optimized performance on NVIDIA Jetson devices:

```bash
python convert.py
```

**Note:** TensorRT conversion requires CUDA. On Windows systems without CUDA, the script will provide instructions for running on Jetson hardware.

### Legacy Scripts

Previous versions of the classification system are available in the `old_files/` directory:

- `classify_and_target.py` - Image-based classification
- `detect_greenery.py` - OpenCV green area detection
- Default video path: `testing_files/mudeli-treenimine.mp4`

### Green Area Detection (Testing)

Test the OpenCV-based green detection independently:

```bash
python detect_greenery.py
```

## ⚙️ Configuration

### Adjustable Parameters

**YOLO Confidence Threshold** (`classify_and_target.py`, `detect_video.py`):

```python
yolo_results = model(image, conf=0.25, verbose=False)[0]
```

- Increase for fewer false positives
- Decrease for higher sensitivity

**Minimum Brightness** (`detect_video.py`):

```python
MIN_PLANT_BRIGHTNESS = 100
```

- Adjust based on camera and lighting conditions; bright areas are not
  necessarily vegetation.

**Minimum Contour Area** (`detect_greenery.py`):

```python
if cv2.contourArea(cnt) > 50:
```

- Filters out small noise detections

## 🔬 Model Training

The `best.pt` model was trained on a custom dataset of potato field images with annotations for:

- Potato plants (class: `potato_plant`)
- Various weed species common in potato cultivation

Training details:

- Framework: YOLOv8
- Dataset: Custom annotated field images
- Training platform: [Specify your training platform]

## 🛠️ Hardware Integration

This vision system is designed to interface with:

- Laser targeting system for weed elimination
- Mobile robot platform with camera mount
- NVIDIA Jetson or similar edge computing device for field deployment

**Deployment Notes**:

- Convert `.pt` model to `.engine` format for optimized inference on Jetson devices
- Ensure camera resolution and field of view match training data characteristics

## 📊 Performance

- **Detection Speed**: [Add FPS metrics]
- **Accuracy**: [Add precision/recall metrics]
- **Field Testing**: [Add field test results]

## 🚧 Future Work

- [ ] Multi-class weed classification
- [ ] Integration with robot movement planning
- [ ] Depth estimation for 3D targeting
- [ ] Night vision / IR imaging support
- [ ] Real-time laser activation control
- [ ] Field trial data collection and analysis
- [ ] Energy efficiency optimization for extended field operation

## 📝 Thesis Information

- **Student**: [Your Name]
- **Institution**: [Your Institution]
- **Program**: Higher Applied Studies
- **Supervisor**: [Supervisor Name]
- **Year**: 2026

## 📄 License

[Specify your license - e.g., MIT, GPL-3.0, or Academic Use Only]

## 🙏 Acknowledgments

- YOLOv8 by Ultralytics
- OpenCV community
- [Your institution/lab]
- [Any funding sources or collaborators]

## 📧 Contact

For questions or collaboration opportunities:

- GitHub: [@kaarelkilki](https://github.com/kaarelkilki)
- Email: [Your email]

---

**⚠️ Safety Notice**: This system is designed for agricultural automation. Proper safety protocols must be followed when integrating with laser systems. Laser operation should comply with local safety regulations and include appropriate safeguards.

## 🎯 Laser accuracy tests

Requires `pip install pyserial` and `servoAndLaser.ino` on the Arduino:

```bash
.venv/bin/python detect_video.py --measure --calibration-width-mm 232 --calibration-height-mm 117 \
    --laser-port /dev/ttyUSB0
```

1. `c` – calibrate the camera plane (four clicks).
2. `k` – find the killzone: the servo fires the laser at each `--sweep-angles` angle; click each laser spot. The fitted killzone line is drawn on the video.
3. `t` – arm the test. When a detected weed reaches the killzone (within `--killzone-tolerance-px`), the servo aims at it, the laser fires, the frame freezes and you click the laser spot. The error to the weed centre is appended to `--laser-csv` (`laser_tests.csv`) and the test disarms; press `t` again for the next weed.

No target is fired while a protected entity is detected. This is a test aid, not a safety interlock.

### Fixed-laser baseline

Simulates a camera and laser mounted together on a linear carriage, both looking straight down (no parallax). Add `--fixed-angle N` (the servo angle that points straight down):

```bash
.venv/bin/python detect_video.py --measure --calibration-width-mm 232 --calibration-height-mm 117 \
    --laser-port /dev/ttyUSB0 --fixed-angle 105
```

- The servo stays at `N`; there is no killzone line and no plant height prompt.
- `c` calibrates. `k` fires the laser once at `N`; click the spot to mark the fixed killzone point (shown as a magenta cross).
- Move the camera so a weed is in view and press `t`. The weed closest to the marked spot is targeted, the laser fires, the frame freezes and you click the laser spot.
- The distance between the laser spot and the weed centre found by the algorithm is appended to `--fixed-laser-csv` (default `laser_fixed_tests.csv`, same columns as `laser_tests.csv` without `plant_height_mm`), and the test disarms.

### Comparing laser measurements

Run `python compare_laser_tests.py` from the repository. This standard-library
script reads `laser_fixed_tests.csv` and `laser_tests.csv` and writes
`laser_comparison/laser_comparison.csv` and
`laser_comparison/calibration_groups.csv`. Existing tables are overwritten.
Use `--fixed`, `--servo` and `--output-dir` to select other paths.
The semicolon-delimited UTF-8 CSV files can be opened in spreadsheet software.

The first table reports the radial distance in millimetres, sample standard
deviation, 95th percentile (linear interpolation at position `(n-1)*0.95`),
and the count and percentage at most 2 mm. Signed x/y errors are
laser position minus detected target position. The second table groups rows
with identical calibration points and dimensions; this does not prove that
they were collected in one uninterrupted session. Rows are counted as outside
the calibrated rectangle if either projected point falls outside its dimensions.
Invalid or inconsistent required values stop the analysis rather than being
silently omitted.

These are descriptive comparisons, not paired trials or proof of a causal
difference. The target is selected by the detection algorithm, while the
laser spot is clicked manually; the distance is not an independently measured
biological target error. The planar calibration assumes the points lie at the
calibration height; extrapolation, plant height, motion and clicking can add
error. The files do not establish latency, detection performance, camera
height, or reliable compliance with a 2 mm requirement.

---

## 🧪 Testing and Validation (Chapter 4.3)

This section describes how to measure system performance, detection quality, and safety mechanisms for the thesis evaluation.

### Quick Start

See [TESTING_GUIDE.md](TESTING_GUIDE.md) for detailed instructions. For automatic test execution:

```bash
.venv/bin/python run_all_tests.py \
    --video-uniform test_uniform.mp4 \
    --video-harsh test_harsh.mp4 \
    --video-dim test_dim.mp4 \
    --video-safety test_hand.mp4 \
    --laser-port /dev/ttyACM0
```

### 1. FPS and System Latency (Chapter 4.3.2)

Measure average, minimum, and maximum FPS (requirement: ≥ 25 FPS) and latency breakdown:

```bash
.venv/bin/python measure_fps_and_latency.py --source 0 --frames 100 --csv fps_results.csv
```

**Output:**
- Per-frame timing CSV with:
  - Frame capture + preprocessing time
  - Safety YOLO inference time
  - Plant YOLO inference time
  - Weed detection time
  - Total cycle time and FPS
- Console summary with mean/min/max statistics

**Requirement verification:**
- Average FPS ≥ 25 FPS? 
- Average total latency ≤ 100 ms?

**TensorRT optimization:** Use `--use-tensorrt` flag to test GPU-accelerated inference on Jetson:

```bash
.venv/bin/python measure_fps_and_latency.py --source 0 --frames 100 \
    --csv fps_tensorrt.csv --use-tensorrt
```

Measure several camera resolutions in one run with `--resolutions`:

```bash
.venv/bin/python measure_fps_and_latency.py --source 0 \
    --resolutions 640x480,1280x720,1920x1200 \
    --frames 100 --csv fps_tensorrt_resolutions.csv --use-tensorrt
```

The script processes 100 frames at each resolution and writes all results to one
CSV, with a separate summary for each resolution. A camera may not support every
requested resolution; check the actual input resolution reported in the console
and recorded per frame in the CSV. For video files, use a recording made at the
desired resolution: files are measured at their native resolution. FPS includes
frame reading/decoding as well as pipeline processing.

Generate the resolution comparison figure from the CSV:

```bash
.venv/bin/python generate_resolution_comparison.py
```

The figure is saved as `plots/fps_resolution_comparison.png`. It excludes the
first frame at each resolution to avoid startup/warm-up time skewing the
comparison.

### 2. Detection Quality Under Different Lighting (Table 4.1, Chapter 4.3.1)

Test weed detection accuracy under three lighting conditions and log errors:

```bash
# Uniform lighting
.venv/bin/python measure_detection_quality.py --video /dev/video0 \
    --condition uniform --csv quality_results.csv

# Harsh lighting / shadows
.venv/bin/python measure_detection_quality.py --video /dev/video0 \
    --condition harsh --csv quality_results.csv

# Dim lighting with optional IR/LED
.venv/bin/python measure_detection_quality.py --video /dev/video0 \
    --condition dim --csv quality_results.csv
```

**Interactive Analysis:**
- Each frame stays frozen until reviewed. With the image window focused, select
  any combination of **F** (false positive), **N** (false negative), and
  **H** (correct hit). Press a selected key again to deselect it.
- Press **Enter** to record the selected labels and show the next frame. Press
  Enter without labels for a frame with none of these outcomes.
- The review ends and appends its results after **50 frames**. Press **Q** to
  cancel without saving; a run interrupted before 50 frames is not saved.
- The recorded frame numbers are review sequence numbers, not camera or video
  timestamps. For a live camera, capture continues while the image is frozen
  so the next review uses a recent frame. For a video file, frames are reviewed
  in sequence. Existing CSV rows from older runs may represent fewer than 50 frames.
- These are counts of frames with each label, not counts of individual objects.
  `total_errors` adds the F and N counts, so a frame labeled with both is
  counted twice in that total.

**Servo Movement Time Measurement:**

```bash
.venv/bin/python measure_servo_movement.py --laser-port /dev/ttyUSB0 \
    --csv servo_movement_times.csv
```

Measures servo response time for different angle changes. Use slow-motion video (240 FPS) or AR0234 camera (30 FPS) to verify physical timing.

To test one end angle at a time, for example 100° → 110°, use:

```bash
.venv/bin/python measure_servo_movement.py --laser-port /dev/ttyUSB0 \
    --angle 110 --iterations 1 --csv servo_110.csv
```

`--angle` is an absolute end angle from 85° to 125° (except 100°, the start angle).
The default is 10 iterations. Each run overwrites its CSV, so use a different file for each run.
Servo power may remain on after the script exits; stop and disconnect power if the DC-DC converter overheats.

**Generate Table 4.1:**

```bash
.venv/bin/python generate_table_4_1.py --quality-csv quality_results.csv \
    --fps-csv fps_results.csv --output-csv table_4_1.csv --output-md table_4_1.md
```

**Output Table Format:**

| Valgustingimus | Keskmine FPS | Vale-positiivsed | Vale-negatiivsed | Kartuli tabamused |
|---|---|---|---|---|
| Ühtlane valgus | XX.X | X | X | X |
| Teravad varjud | XX.X | X | X | X |
| Hämar/lisavalgus | XX.X | X | X | X |

### 3. Safety Mechanism Verification (Chapter 4.3.4)

Verify that safety interlocks work correctly:

```bash
.venv/bin/python verify_safety_mechanism.py --laser-port /dev/ttyUSB0 \
    --video /dev/video0 --csv safety_verification.csv
```

**Tests Performed:**

1. **Hand/Person Detection Safety:**
   - Activate laser with **A** key
   - Move hand into camera view
   - Verify laser turns OFF within 1 frame

2. **E-Stop Verification:**
   - Activate laser with **A** key
   - Press **E** to simulate E-stop
   - Physically press E-stop button on Arduino
   - Verify laser/servo power cuts immediately
   - Confirm system requires re-initialization

**Interactive Controls:**
- **A** – Activate laser (servo angle 100)
- **E** – Simulate E-stop (press physical E-stop after)
- **q** – Exit

**Expected Results:**
- ✓ Laser turns off within 1 frame when safety entity detected
- ✓ E-stop immediately cuts power to laser and servo
- ✓ System requires explicit re-arm after E-stop release

### Automated Testing Suite

Run all three test categories and generate reports in one command:

```bash
.venv/bin/python run_all_tests.py \
    --video-uniform test_uniform.mp4 \
    --video-harsh test_harsh.mp4 \
    --video-dim test_dim.mp4 \
    --video-safety test_hand.mp4 \
    --laser-port /dev/ttyACM0 \
    --output-dir thesis_test_results
```

**Output Files:**
- `fps_and_latency.csv` – Frame-by-frame timing data
- `detection_quality.csv` – Error frame logs for each lighting condition
- `servo_movement_times.csv` – Servo response times
- `safety_verification.csv` – Safety test results
- `table_4_1.csv` – Summary table (CSV format)
- `table_4_1.md` – Summary table (Markdown for thesis)
