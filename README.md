# People Detection, Tracking & Bidirectional Counting

An AI-powered people detection, tracking, and bidirectional counting application developed as part of the **Webtezza Pvt Ltd – AI Developer Intern Assessment**.

The application uses YOLO26 for person detection and ByteTrack for multi-object tracking. It identifies people crossing a configurable counting line and records their movement as IN or OUT.

## 1. Project Links

- **Hosted Application:** [Add your deployed Streamlit application URL]
- **Source Code Repository:** [Add your GitHub repository URL]
- **Developer:** Nehansa Wijewardhana

The hosted application is intended to be accessible to the recruitment team for testing and evaluation.

## 2. Project Overview

The objective of this project is to develop a computer vision application that can:

- Detect people in uploaded video footage.
- Track individual people across video frames.
- Identify when a tracked person crosses a configurable counting line.
- Classify crossing directions as IN or OUT.
- Display live counting results during video processing.
- Generate an annotated output video.
- Export detected crossing events as a CSV file.
- Display processing information, including frame count, processing time, and processing FPS.

The application uses the bottom-center point of each person's bounding box as the reference point for counting.

## 3. Technologies and Dependencies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| Ultralytics YOLO26n | Person detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and annotation |
| NumPy | Numerical operations and geometry |
| Pandas | Event data processing and CSV export |
| PyTorch | Deep learning inference |

### Dependencies

Install the required packages:

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```text
streamlit
ultralytics
opencv-python-headless
numpy
pandas
torch
```

Use a compatible PyTorch installation for your hardware and CUDA version. The deployed environment may require a CPU-compatible installation.

## 4. Model and Tracker Selection

### YOLO26n – Person Detection

The application uses the Ultralytics YOLO26n model.

Reasons for selecting this model:

- Lightweight model suitable for real-time detection experiments.
- Detects multiple people in a single frame.
- Provides bounding boxes, class IDs, and confidence scores.
- Supports integration with Ultralytics tracking functionality.

Only the person class (class ID 0) is considered for the counting process.

### ByteTrack – Object Tracking

ByteTrack is used to maintain tracking identities across consecutive frames.

Each detected person receives a tracking ID. The ID helps the application maintain the person's previous position and determine whether that person has crossed the counting line.

The tracker is configured using `people_bytetrack.yaml`.

Example configuration:

```yaml
tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.10
new_track_thresh: 0.25
track_buffer: 45
match_thresh: 0.80
fuse_score: True
```

The tracker buffer helps maintain tracking identities during short detection interruptions.

## 5. Counting Logic

The application uses a geometric line-crossing approach combined with tracking information.

### Step 1: Person Detection

YOLO26n detects people in each video frame and returns their bounding boxes and confidence scores.

### Step 2: Object Tracking

ByteTrack assigns tracking IDs to detected people and maintains their identities across frames.

### Step 3: Reference Point Calculation

The bottom-center point of each bounding box is used as the reference point:

```python
foot_point = (
    int((x1 + x2) / 2),
    int(y2)
)
```

This point provides a practical reference for determining when a person passes through the counting line.

### Step 4: Signed Distance Calculation

The perpendicular signed distance between the reference point and the counting line is calculated.

The sign identifies which side of the line the person occupies.

### Step 5: Deadband and Stable-Side Confirmation

A configurable margin around the counting line creates a deadband.

Points inside this margin are treated as neutral. A crossing is confirmed only after the person remains on the opposite side for a specified number of consecutive frames.

This helps reduce duplicate counts caused by small movements or detection fluctuations near the line.

### Step 6: Finite Line Intersection Validation

The movement segment between the previous stable position and the current position is checked against the actual counting line segment.

This prevents counting movements that cross only the infinite extension of the line.

### Step 7: Direction Classification

The direction is determined from the previous and current sides:

- Negative to Positive
- Positive to Negative

The selected IN direction determines which transition is counted as IN. The opposite transition is counted as OUT.

### Step 8: Event Recording

Each confirmed crossing is recorded with:

- Frame number
- Timestamp in seconds
- Tracking ID
- Direction
- X coordinate
- Y coordinate

The results are displayed in the application and can be exported as a CSV file.

## 6. Application Setup

### Prerequisites

- Python 3.10 or a compatible version.
- pip package manager.
- Git.
- A compatible CPU or NVIDIA GPU environment.

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/people-detection-tracking-bidirectional-counting.git

cd people-detection-tracking-bidirectional-counting
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

### Project Structure

```text
people-detection-tracking-bidirectional-counting/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   └── yolo26n.pt
│
├── config/
│   └── people_bytetrack.yaml
│
└── .streamlit/
    └── config.toml
```

The actual repository may contain additional files for testing and documentation.

## 7. Input Video Requirements

The application validates uploaded videos before processing.

| Requirement | Limit |
|---|---|
| Supported format | MP4 |
| Maximum file size | 25 MB |
| Maximum duration | 180 seconds |
| Maximum resolution | 1280 × 720 |

The application checks video metadata and displays an appropriate validation message when the uploaded video does not meet the requirements.

## 8. Testing and Results

Two different video clips were used during development and testing to evaluate person detection, tracking, and bidirectional counting.

The following results represent the crossing events recorded by the application.

### Test 1: CCTV Demo

**Recorded crossing events:** 21

| Metric | Actual result |
|---|---:|
| IN count | 14 |
| OUT count | 7 |
| Total crossings | 21 |

### Test 2: People Walking Video

**Recorded crossing events:** 41

| Metric | Actual result |
|---|---:|
| IN count | 22 |
| OUT count | 19 |
| Total crossings | 41 |

### Expected vs Actual Results

Expected counts should be established by manually reviewing and annotating the videos. The following table is provided for comparison.

| Test video | Expected IN | Actual IN | Expected OUT | Actual OUT |
|---|---:|---:|---:|---:|
| CCTV Demo | To be verified | 14 | To be verified | 7 |
| People Walking | To be verified | 22 | To be verified | 19 |

**Note:** Actual counts are based on the crossing events recorded by the application. Expected counts must be independently verified against the original video footage before final submission.

### Observations and Potential Failure Cases

During testing, the following situations were considered:

1. **Occlusion:** When people walk close together or hide behind other people, the tracker may temporarily lose an identity.
2. **ID Switching:** A tracking ID may change when a person is temporarily lost and detected again.
3. **Line Boundary Fluctuations:** Small movements near the counting line can cause incorrect crossing decisions. The deadband and stable-frame confirmation help reduce this issue.
4. **Fast Movement:** Rapid movement between frames may affect tracking continuity or crossing detection.
5. **Bounding Box Variation:** Changes in detected bounding boxes can affect the bottom-center reference point.
6. **Line Configuration:** Incorrect line placement or direction selection can produce incorrect IN/OUT classifications.

The system reduces these issues through stable-side confirmation, finite-segment intersection validation, tracking IDs, and stale-track cleanup. However, perfect counting accuracy is not guaranteed in crowded or heavily occluded scenes.

## 9. Performance Information

The application records the following performance metrics:

- Total processed frames.
- Video frame rate.
- Total processing time.
- Processing FPS.
- Selected inference device (CPU or GPU).
- Final IN and OUT counts.

Processing FPS is calculated using:

```python
processing_fps = frames_processed / processing_seconds
```

Actual performance depends on the input video, hardware, model settings, and deployment environment.

## 10. Known Limitations

- Tracking performance may decrease during heavy occlusion.
- ID switching can result in missed or duplicate crossing events.
- The bottom-center reference point may not represent the exact physical crossing position in every situation.
- Very fast movement can affect tracking continuity.
- Counting accuracy depends on appropriate counting-line placement.
- The application uses a single configurable counting line.
- CPU-based deployment may have slower processing performance than GPU-based execution.
- The current implementation is designed for video-based counting rather than guaranteed real-world occupancy measurement.

## 11. AI Tools and External Code Disclosure

AI tools and publicly available documentation were used as development references.

- **ChatGPT:** Used for development guidance, debugging assistance, code explanations, README preparation, and reviewing the counting logic.
- **Ultralytics:** Used for YOLO model inference and tracking integration.
- **ByteTrack:** Used as the multi-object tracking algorithm through the Ultralytics tracking interface.
- **OpenCV:** Used for video reading, frame processing, drawing annotations, and video writing.

The application-specific integration, configurable counting-line geometry, signed-distance calculation, stable-side confirmation, direction classification, event recording, Streamlit interface, validation, and result presentation were implemented and adapted for this assessment.

External libraries and models are credited to their respective authors and projects. AI-generated suggestions were reviewed and adapted during development rather than treated as verified results.

## 12. Conclusion

This project demonstrates an end-to-end computer vision application for people detection, tracking, and bidirectional counting.

By combining YOLO26n, ByteTrack, geometric line-crossing validation, and a Streamlit interface, the application provides an interactive way to process video footage, identify movement directions, and generate counting reports.

The implementation focuses on reducing duplicate counts and improving crossing reliability through stable-side confirmation and finite-line intersection validation.

---

**Developed by:** Nehansa Wijewardhana  
**Assessment:** AI Developer Intern – Webtezza Pvt Ltd  
**Project:** People Detection, Tracking & Bidirectional Counting
