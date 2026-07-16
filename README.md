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
2. **HSV Color Filtering**: OpenCV processes HSV color space to detect all green vegetation
3. **Differential Detection**: By comparing YOLO detections with all green areas, the system identifies weeds as green objects not classified as potato plants
4. **Target Marking**: Detected weeds are marked with virtual laser dots, indicating precise targeting coordinates for the laser elimination system

### Key Features

- Real-time video processing capability
- Adjustable confidence thresholds for varying field conditions
- Morphological operations for noise reduction
- Bounding box grouping to prevent duplicate detections
- Visual feedback with color-coded detection boxes:
  - **Blue boxes**: Potato plants (protected)
  - **Red boxes with laser dots**: Weeds (targets)
- **Safety System**: Automatic laser deactivation when humans or animals are detected
  - Monitors for: humans, dogs, cats, horses, sheep, cows, elephants, bears, zebras, giraffes
  - Real-time safety status displayed on screen
  - Prevents accidental targeting of protected entities

## 📁 Repository Structure

```
computer-vision-tool/
├── best.pt                    # Trained YOLOv8 model for potato plant detection
├── yolov8n.pt                 # Pre-trained YOLOv8 model for human/animal detection
├── detect_video.py            # Main video processing pipeline with safety features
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

1. Clone the repository:

```bash
git clone https://github.com/kaarelkilki/computer-vision-tool.git
cd computer-vision-tool
```

2. Install required dependencies:

```bash
pip install ultralytics opencv-python numpy torch
```

3. Ensure both model files are in the root directory:
   - `best.pt` - Custom trained model for potato plant detection
   - `yolov8n.pt` - Pre-trained model for safety system (human/animal detection)

## 💻 Usage

### Video Processing (Main Script)

Process video footage for real-time detection with safety features:

```bash
python detect_video.py
```

**Features:**

- Processes video frame-by-frame with dual YOLO models
- Automatic safety system monitoring for humans and animals
- Visual laser status indicator (green = safe, red = deactivated)
- Press 'q' to exit the video window

**Customization:**
Edit the `VIDEO_PATH` variable in `detect_video.py` to process different videos:

```python
VIDEO_PATH = 'testing_files/your-video.mp4'  # Or use 0 for webcam
```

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

**HSV Green Range** (all scripts):

```python
lower_green = np.array([25, 30, 30])
upper_green = np.array([90, 255, 255])
```

- Adjust based on lighting conditions and plant maturity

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
