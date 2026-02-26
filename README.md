# Glue Strip Detection System

An industrial machine vision application for **real-time glue strip quality inspection** on manufacturing production lines. Built with OpenCV and PySide6.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![PySide6](https://img.shields.io/badge/PySide6-6.6+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Overview

This system detects and measures adhesive glue strips applied to components during manufacturing. It performs automated **OK/NG quality judgment** based on configurable dimensional tolerances (strip count, length, width), enabling real-time defect screening on production lines.

### Key Features

- **Real-time Inspection** — Hardware-triggered GigE Vision camera integration with continuous frame processing
- **HSV Color Enhancement** — Multi-range green-channel extraction with adjustable hue shift, saturation, and brightness
- **Morphological Detection** — Noise removal → contour extraction → min-area rectangle fitting → dimensional filtering
- **OK/NG Judgment** — Configurable pass criteria: expected strip count, length range, width range
- **Production Statistics** — Live OK/NG counts, yield rate tracking, and one-click reset
- **Data Export** — Save annotated result images (auto-timestamped) and export measurement data to CSV

---

## Detection Pipeline

```
Input Image
    │
    ▼
┌─────────────────────┐
│  HSV Color Enhancement  │  ← Adjustable green_shift, sat_scale, val_scale
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Multi-range HSV Mask   │  ← 3 overlapping green ranges for robustness
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Morphology (Open+Close)│  ← Remove noise, fill gaps
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Contour Extraction     │  ← External contours only
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Dimensional Filtering  │  ← Area, length, width, aspect ratio
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  OK/NG Judgment         │  ← Count check + tolerance check
└──────────┬──────────┘
           ▼
    Annotated Result
    (OK/NG + dimensions)
```

---

## Screenshots

> Place your detection result screenshots in the `samples/` folder

| Input Image | Detection Result (NG) |
|:-----------:|:---------------------:|
| Raw camera capture | Annotated with bounding boxes, dimensions, and OK/NG verdict |

*Sample detection results showing glue strip measurement and NG classification*

---

## Project Structure

```
glue-strip-detection/
├── main.py           # GUI application (PySide6) + detection algorithms
├── camera_sdk.py     # GigE Vision camera wrapper (SciCamera SDK)
├── requirements.txt  # Python dependencies
├── LICENSE           # MIT License
├── .gitignore        # Git ignore rules
├── samples/          # Sample detection result images
│   └── ...
└── docs/             # Additional documentation
    └── ...
```

> **Note:** The proprietary camera SDK files (`SciCam_class.py`, etc.) are **not included** in this repository. See [Camera SDK Setup](#camera-sdk-setup) below.

---

## Getting Started

### Prerequisites

- Python 3.9+
- GigE Vision industrial camera (with SciCamera SDK)
- Network connection to camera (GigE)

### Installation

```bash
# Clone the repository
git clone https://github.com/babyMoss00/glue-strip-detection.git
cd glue-strip-detection

# Install dependencies
pip install -r requirements.txt
```

### Camera SDK Setup

This project uses a proprietary GigE Vision SDK. You need to obtain the following files from your camera vendor and place them in the project root:

- `SciCam_class.py`
- `SciCamErrorDefine_const.py`
- `SciCamInfo_header.py`
- `SciCamPayload_header.py`

These files are excluded from version control via `.gitignore`.

### Run

```bash
python main.py
```

### Offline Mode (without camera)

You can test the detection algorithm without a camera:

1. Launch the application
2. Click **"Open Image"** to load a test image
3. Click **"Process Image"** to run detection
4. Adjust parameters in the **"Parameters"** tab and re-process

---

## Configuration

All parameters are adjustable through the GUI in real-time:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Min Area | 30,000 px² | Minimum contour area to consider |
| Length Min/Max | 1,800–2,200 px | Acceptable strip length range |
| Width Min/Max | 20–35 px | Acceptable strip width range |
| Green Shift | -28° | Hue rotation for green channel |
| Saturation Scale | 2.6× | Color saturation multiplier |
| Brightness Scale | 1.5× | Brightness multiplier |
| Exposure Time | 20 ms | Camera exposure (requires connection) |

---

## Tech Stack

- **Computer Vision:** OpenCV (HSV processing, morphology, contour analysis)
- **GUI Framework:** PySide6 (Qt for Python)
- **Camera Interface:** GigE Vision via SciCamera SDK (ctypes)
- **Concurrency:** QThread + Queue for non-blocking real-time processing

---

## Roadmap

- [ ] Replace HSV thresholding with deep learning (YOLOv8) for more robust detection
- [ ] Add defect classification (missing glue, offset, bubbles)
- [ ] Implement SPC (Statistical Process Control) charting
- [ ] Support multiple camera configurations
- [ ] Add web-based remote monitoring dashboard

---

## Author

**AnneMoss** — Machine Vision Engineer transitioning into AI / Computer Vision

- GitHub: [@babyMoss00](https://github.com/babyMoss00)

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- [OpenCV](https://opencv.org/) for the computer vision library
- [PySide6](https://doc.qt.io/qtforpython-6/) for the GUI framework
