# VisionDrive: Real-Time ADAS Collision Risk from Dashcam Video

VisionDrive is a driver-assistance prototype that watches a dashcam video (or live camera), detects and tracks road users, estimates their distance and motion, and flags collision risk using **Time-To-Collision (TTC)**. It also detects lane boundaries and warns when the vehicle drifts out of its lane.

---

## Table of Contents
1. [Features](#features)
2. [System Pipeline](#system-pipeline)
3. [Model Description](#model-description)
4. [Dataset](#dataset)
5. [Evaluation Metrics Explained](#evaluation-metrics-explained)
6. [Results](#results)
7. [KITTI Image Test Output](#kitti-image-test-output)
8. [Collision Risk Logic](#collision-risk-logic)
9. [Lane Detection and Departure Warning](#lane-detection-and-departure-warning)
10. [Project Structure](#project-structure)
11. [Installation](#installation)
12. [Usage](#usage)
13. [Configuration Reference](#configuration-reference)
14. [Limitations](#limitations)

---

## Features
- Object detection with a **YOLO11n** model fine-tuned on **KITTI**
- Multi-object tracking with **ByteTrack** (persistent track IDs)
- Image-plane **motion estimation** per tracked object
- **Monocular depth estimation** to estimate distance to each object
- **Collision risk estimation** (SAFE / CAUTION / DANGER) from distance, closing speed and TTC
- **Lane detection** with lane curvature and lateral offset estimation
- **Lane departure warning** for drifting and departure to the left or right
- On-screen **ADAS dashboard** with overall status and per-object risk
- Saves an **annotated output video** and a **CSV risk log**

---

## System Pipeline

```
Camera / Video
      |
      v
 YOLO11n detection  -->  ByteTrack tracking (track IDs)
      |                          |
      |                          v
      |                 Motion estimation (image plane)
      v
 Depth estimation (every N frames)  -->  Object distance
      |
      v
 Collision risk estimator (distance history -> closing speed -> TTC)
      |
      v
 Risk level + dashboard + annotated video + CSV log
```

Lane pipeline (runs on every frame, alongside the object pipeline):

```
Frame --> Grayscale + blur --> Canny edges --> Region of interest
      --> Polynomial fit (left, right) --> Curvature + lateral offset
      --> Lane departure warning --> Dashboard + annotated video
```

---

## Model Description

| Item | Value |
|---|---|
| Architecture | YOLO11n (Ultralytics), the smallest YOLO11 variant, chosen for speed on CPU and edge devices |
| Task | 2D object detection |
| Initial weights | `yolo11n.pt` (pretrained) |
| Fine-tuning data | KITTI object detection (Ultralytics `kitti.yaml`) |
| Training image size | 640 |
| Inference image size (real-time) | 416 |
| Tracker | ByteTrack (`bytetrack.yaml`) |
| Epochs | `<50>` |
| Batch size | `4` |
| Training hardware | ` Google Colab T4 GPU` |
| Final weights | `experiments/kitti_yolo11n/weights/best.pt` |

**Detected classes** (from the KITTI configuration): car, van, truck, pedestrian, person_sitting, cyclist, tram, misc. The risk analysis considers only road-user classes (see `RISK_CLASSES` in `realtime_adas.py`).

**Depth model:** `< src/depth_estimation.py>`

---

## Dataset

- **KITTI** object detection benchmark (downloaded and converted automatically by Ultralytics via `kitti.yaml`).
- `kitti.yaml` defines the dataset root, the `train` and `val` image folders, the class names, and the download script. Labels are found automatically by replacing `images` with `labels` in each image path.

| Split | Images |
|---|---|
| Train | `5895` |
| Val | `1496` |

---

## Evaluation Metrics Explained

### Building blocks
| Term | Meaning |
|---|---|
| **IoU** (Intersection over Union) | Overlap between a predicted box and the ground-truth box: `area of overlap / area of union`. 1.0 is a perfect match. |
| **Confidence (`conf`)** | The model's score (0-1) for each detection. Detections below the `conf` threshold are discarded. |
| **TP / FP / FN** | True positive (correct detection), false positive (wrong or phantom detection), false negative (missed object). |

### Detection metrics
| Metric | Meaning |
|---|---|
| **Precision** | `TP / (TP + FP)`. Of all detections, how many were correct. Low precision means many false alarms. |
| **Recall** | `TP / (TP + FN)`. Of all real objects, how many were found. Low recall means missed objects, which is critical for collision warning. |
| **AP** (Average Precision) | Area under the precision-recall curve for one class, covering all confidence thresholds. |
| **mAP50** | Mean AP over all classes, counting a detection as correct when **IoU ≥ 0.50**. Lenient: measures "does it find the object?" |
| **mAP50-95** | Mean AP averaged over IoU thresholds 0.50 to 0.95 (step 0.05). Rewards tight, accurate boxes. The main number for comparing models. |
| **Per-class AP** | mAP50-95 for each class separately, showing which classes are weak. |

### Plots produced by evaluation
- `PR_curve.png`: precision vs. recall per class
- `F1_curve.png`: F1 score vs. confidence (the peak suggests a good deployment `conf`)
- `confusion_matrix.png`: which classes are confused with each other

### ADAS metrics (logged during real-time processing)
| Metric | Meaning |
|---|---|
| **Distance (m)** | Estimated range to the object from the depth map |
| **Closing speed (m/s)** | Rate at which the distance is shrinking |
| **TTC (s)** | Time-to-collision: `distance / closing speed` |
| **Risk level** | SAFE, CAUTION, DANGER (plus intermediate states, see below) |
| **Processing FPS** | Frames processed per second, showing whether the pipeline runs in real time |

---

## Results

### Detection results on KITTI validation set

| Model | Epochs | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| YOLO11n (trained) | `50` | `0.8664738912460691` | `0.6078027365892957` | `0.8676512319265642` | `0.7740844300941627` |



### Evaluation plots
<!-- Copy the plots from experiments/kitti_eval_<name>/ into docs/images/ and update the paths below. -->

| PR curve | Confusion matrix |
|---|---|
| ![PR curve](./experiments/kitti_evaluation-3/BoxPR_curve.png) | ![Confusion matrix](./experiments/kitti_evaluation-3/confusion_matrix.png) |



## KITTI Image Test Output

Produced by `test_kitti_images.py` (predictions on `datasets/kitti/images/val`, saved to `outputs/kitti_predictions/`).

<!-- Replace the placeholders below with images from outputs/kitti_predictions/ -->

| Example 1 | Example 2 |
|---|---|
| ![KITTI prediction 1](./000012.jpg) | ![KITTI prediction 2](./000001.jpg) |

| Example 3 | Example 4 |
|---|---|
| ![KITTI prediction 3](./000042.jpg) | ![KITTI prediction 4](./000098.jpg) |

**Observations:** `Cars detected reliably, distant pedestrians sometimes missed`

---

## Collision Risk Logic

Risk is calculated per tracked object, using `CollisionRiskEstimator` with these defaults (in `realtime_adas.py`):

| Parameter | Value | Meaning |
|---|---|---|
| `caution_ttc` | 4.0 s | TTC below this gives **CAUTION** |
| `danger_ttc` | 2.0 s | TTC below this gives **DANGER** |
| `min_closing_speed` | 0.5 m/s | Ignore objects that are not approaching meaningfully |
| `history_size` | 5 | Number of distance measurements used for the closing speed estimate |
| `corridor_half_width` | 0.18 | Half-width of the central danger corridor, as a fraction of frame width |

**Risk states shown on screen:**

| State | Meaning |
|---|---|
| WAITING FOR DEPTH | No depth measurement yet for this object |
| COLLECTING DATA | Gathering enough distance measurements |
| OUTSIDE CORRIDOR | Object is not in the vehicle's path |
| SAFE | In the corridor, no meaningful collision threat |
| CAUTION | TTC below the caution threshold |
| DANGER | TTC below the danger threshold (forward collision warning) |

The overall dashboard shows **FORWARD COLLISION WARNING!** if any object is in DANGER, **COLLISION RISK - CAUTION** if any is in CAUTION, otherwise **ROAD STATUS: MONITORING**.

---

## Lane Detection and Departure Warning

Lane detection (`src/lane_detection.py`) uses classical computer vision, so it needs **no training**:

1. Convert to grayscale, apply a Gaussian blur and detect edges with Canny (50, 150).
2. Keep only the edges inside a trapezoidal road region.
3. Split the edge pixels into left and right halves and fit a second-order polynomial to each.
4. Smooth each fit over the last 5 detections.
5. Estimate curvature (in pixels) and the vehicle's lateral offset from the lane centre.

The offset is normalised by lane width. A positive value means the vehicle is right of the lane centre, assuming the camera is mounted centrally. Lane widths outside 20% to 85% of the frame width are rejected. A road with an average curvature radius above 3000 px is classed as nearly straight.

`LaneDepartureWarning` (`src/lane_departure.py`) uses these defaults:

| Parameter | Value | Meaning |
|---|---|---|
| `warning_threshold` | 0.36 | Normalised offset at which the vehicle is near a boundary |
| `departure_threshold` | 0.48 | Normalised offset that counts as lane departure |
| `drift_threshold` | 0.025 /s | Outward rate of change that counts as drifting |
| `history_size` | 5 | Offsets used to estimate the drift rate |

| Lane status | Meaning |
|---|---|
| CENTRED | Offset is below the warning threshold |
| NEAR LEFT / RIGHT BOUNDARY | Close to a boundary but not drifting further |
| DRIFTING LEFT / RIGHT | Close to a boundary and still moving outward |
| LEFT / RIGHT LANE DEPARTURE | Offset is at or beyond the departure threshold |
| LANE DATA UNAVAILABLE | No valid lane estimate for the frame |

---

## Project Structure

```
VisionDrive/
├── src/
│   ├── detection / tracking modules
│   ├── motion_estimation.py     # ObjectMotionEstimator
│   ├── depth_estimation.py      # DepthEstimator
│   ├── collision_warning.py     # CollisionRiskEstimator
│   ├── lane_detection.py        # LaneDetector
│   └── lane_departure.py        # LaneDepartureWarning
├── models/yolo11n.pt            # pretrained starting weights
├── datasets/                    # KITTI data and dashcam videos
├── runs/detect/experiments/kitti_yolo11n/weights/best.pt
├── experiments/                 # training and evaluation outputs
├── outputs/                     # predictions, annotated video, risk log
├── download_kitti.py            # triggers KITTI download via a 1-epoch run
├── train_kitti.py               # fine-tune YOLO11n on KITTI
├── evaluate_kitti.py            # compute mAP, precision, recall
├── test_kitti_images.py         # run inference on KITTI val images
├── realtime_dashcam.py          # detection + tracking only
├── realtime_adas.py             # full ADAS pipeline with risk and lane warnings
├── test_lane_detection.py       # lane detection and departure warning only
└── requirements.txt
```

---

## Installation

```bash
git clone <your-repo-url>
cd VisionDrive

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Place the pretrained `yolo11n.pt` in `models/`.

---

## Usage

**1. Download KITTI (first time only)**
```bash
python download_kitti.py
```

**2. Train** (a GPU such as Google Colab is recommended; set `device=0` and a larger `epochs`) 
```bash
python train_kitti.py
```

**3. Evaluate on KITTI validation set**
```bash
python evaluate_kitti.py
```

**4. Run inference on KITTI images**
```bash
python test_kitti_images.py
```
Results are saved in `outputs/kitti_predictions/`.

**5. Detection and tracking on a video**
```bash
python realtime_dashcam.py
```

**6. Lane detection only**
```bash
python test_lane_detection.py
```

**7. Full ADAS pipeline**
```bash
python realtime_adas.py
```
Press **Q** to quit. Outputs:
- `outputs/visiondrive_realtime_adas.mp4`: annotated video
- `outputs/realtime_risk_log.csv`: columns `timestamp, track_id, class_name, risk, distance_m, closing_speed_mps, ttc_seconds` (lane status is shown on screen but not logged)

---

## Configuration Reference

| Setting | File | Default | Purpose |
|---|---|---|---|
| `VIDEO_SOURCE` | `realtime_adas.py` | `datasets/dashcam_video.mp4` | Video path, or camera index `0` for a live camera |
| `IMAGE_SIZE` | `realtime_adas.py` | 416 | Inference resolution (smaller is faster) |
| `CONFIDENCE` | `realtime_adas.py` | 0.25 | Minimum detection confidence |
| `DEPTH_EVERY_N_FRAMES` | `realtime_adas.py` | 5 | Run depth estimation every N frames to save compute |
| `conf` | `test_kitti_images.py` | 0.35 | Confidence threshold for saved prediction images |
| `RISK_CLASSES` | `realtime_adas.py` | road-user classes | Classes analysed for collision risk |

---

## Limitations
- Distance is estimated from **monocular depth**, which may not be metrically accurate without calibration.
- The danger corridor is a fixed region of the image and does not follow the detected lane.
- Lane detection relies on edges, so shadows, vehicles, faded markings, night or rain can cause wrong or missing lanes.
- The lane region of interest is fixed and may need tuning for a different camera position.
- Lane detection and departure warnings have not been quantitatively evaluated.
- KITTI is small and mostly European daytime driving; performance on other roads, at night, or in rain is not guaranteed.
- Risk updates depend on how often depth is computed.
- Not validated against ground-truth distances or on-road tests.

## Author
**Arjo Ghosh**, M.Tech CSE, IIT Bhubaneswar
GitHub: [ArjoGhosh12](https://github.com/ArjoGhosh12)
`
