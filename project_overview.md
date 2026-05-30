## Best Project for You: **Real-Time Construction PPE Compliance & Safety Event Monitoring System**

Do **not** build only a basic “YOLO webcam detects helmet” project. That is beginner-level and very common.

Build a deployable system that:

* Detects workers and required PPE in real time.
* Identifies safety violations such as **no helmet** or **no safety vest**.
* Tracks workers across frames so the same violation is not logged repeatedly.
* Supports configurable restricted zones.
* Exports the trained YOLO model to **ONNX**.
* Benchmarks accuracy, latency, FPS, preprocessing, postprocessing, model size, and calibration.
* Logs safety incidents with timestamps, confidence scores, worker ID, screenshot evidence, and optional video clips.

This fits the job description directly: **custom dataset → annotation → YOLO fine-tuning → ONNX export → real-time deployment → performance evaluation and optimization**.

---

# 1. Proposed Project

## **SiteGuard AI: Real-Time PPE Compliance and Restricted-Zone Monitoring**

### Problem Statement

Construction and industrial sites require workers to wear protective equipment such as helmets and safety vests. Manual supervision is unreliable and does not scale. Your system monitors a live camera or recorded CCTV stream and automatically detects:

* Workers wearing proper PPE.
* Workers missing helmets.
* Workers missing safety vests.
* Entry into restricted zones.
* Repeated or prolonged safety violations.

### Core Output

For each detected worker, display:

```text
Worker #12 | Helmet: Missing | Vest: Present | Violation: High Risk
```

When a violation persists for several frames:

```text
[ALERT] Worker #12 entered Zone A without helmet at 14:22:09
```

The system stores:

```json
{
  "timestamp": "2026-05-28T14:22:09",
  "track_id": 12,
  "event_type": "NO_HELMET_IN_RESTRICTED_ZONE",
  "confidence": 0.91,
  "zone": "Zone A",
  "image_path": "evidence/event_0012.jpg"
}
```

---

# 2. Why This Is a Strong Mid-Level / Senior-Level Project

A normal portfolio project stops here:

```text
Train YOLO → run webcam → show bounding boxes.
```

Your project should go further:

| Level        | What You Build                                                                                                                                           |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Beginner     | Detect helmet and vest on images                                                                                                                         |
| Junior       | Fine-tune YOLO and run it on webcam                                                                                                                      |
| Mid-level    | ONNX deployment, real-time pipeline, proper evaluation, API/UI, event logging                                                                            |
| Senior-style | Tracking, temporal alert filtering, calibration, latency breakdown, quantization, deployment benchmarking, failure analysis, system design documentation |

Your final project should demonstrate that you understand not only model training, but also **production computer vision engineering**.

---

# 3. Best Public Dataset

## Recommended Dataset: **Construction-PPE**

Ultralytics provides a public Construction-PPE object detection dataset designed for real-world construction-site safety monitoring. It includes workers and protective equipment such as helmets, vests, gloves, boots, goggles, together with missing-equipment categories, which is especially useful for detecting violations rather than only detecting visible PPE. The listed dataset license is AGPL-3.0. ([Ultralytics Docs][1])

### Why This Dataset Is Better Than a Simple Helmet Dataset

A helmet-only dataset lets you detect:

```text
helmet
person
```

But a real monitoring system needs:

```text
person
helmet
vest
no_helmet
no_vest
```

The missing-equipment labels make the demo more convincing because your application can immediately generate safety violation events.

### Suggested Class Selection

Do not use every available class in your first version. Build a clean baseline using:

| Class       | Purpose                    |
| ----------- | -------------------------- |
| `person`    | Locate and track workers   |
| `helmet`    | Confirm helmet compliance  |
| `vest`      | Confirm vest compliance    |
| `no_helmet` | Direct violation detection |
| `no_vest`   | Direct violation detection |

Later, extend to:

```text
gloves, no_gloves, boots, no_boots, goggles, no_goggles
```

### Alternative Dataset

The Roboflow Construction Site Safety dataset is also widely used and available through Kaggle in YOLOv8 format. It includes classes such as hardhat, safety vest, person, no-hardhat, and no-safety-vest. ([Kaggle][2])

For your project, the **Ultralytics Construction-PPE dataset** is the cleaner primary choice because its documentation and training integration are straightforward.

---

# 4. System Features You Should Build

## Phase 1: Detection Model

Train a custom YOLOv8 detector using the PPE dataset.

### Models to Compare

Use two models:

| Model        | Reason                                          |
| ------------ | ----------------------------------------------- |
| `yolov8n.pt` | Fast, deployment-friendly baseline              |
| `yolov8s.pt` | Better accuracy with acceptable real-time speed |

Do **not** begin with a large model. The point of the project is the accuracy-speed tradeoff.

### Training Output

Save:

```text
best.pt
last.pt
confusion_matrix.png
results.png
precision_recall_curve.png
validation_predictions/
```

---

## Phase 2: Real-Time Detection Pipeline

Input sources:

```text
Webcam
MP4 video
RTSP CCTV stream
Uploaded image
```

Output:

```text
Bounding boxes
Class labels
Confidence score
FPS
Latency
Violation alerts
Saved evidence frames
```

Example screen overlay:

```text
FPS: 37.4
Inference: 18.6 ms
Preprocess: 2.1 ms
Postprocess: 3.7 ms

Worker #4: NO HELMET
Worker #7: SAFE
Zone A Violations: 2
```

---

## Phase 3: Tracking

Detection alone sees individual frames. Tracking lets you understand the same worker over time.

Use:

```text
ByteTrack
```

Ultralytics supports real-time multi-object tracking workflows using YOLO models. ([Ultralytics Docs][3])

### Why Tracking Matters

Without tracking:

```text
A worker missing a helmet for 10 seconds may create 300 duplicate alerts.
```

With tracking:

```text
Worker #12 has been missing a helmet continuously for 10 seconds.
Create one event and update its duration.
```

Store:

| Field              | Example     |
| ------------------ | ----------- |
| Track ID           | `12`        |
| First detected     | `14:22:09`  |
| Violation duration | `10.4 sec`  |
| Violation type     | `NO_HELMET` |
| Maximum confidence | `0.94`      |

---

## Phase 4: Restricted-Zone Monitoring

Let the user draw a polygonal danger zone on the video frame.

Example:

```text
Zone A: Heavy Machinery Area
Zone B: Helmet Mandatory Area
```

When a tracked person enters a zone without correct PPE:

```text
Critical Alert: Worker #12 entered Zone A without helmet.
```

### Important Clarification

This is **event logic**, not human action recognition.

You are not claiming the model understands actions such as:

```text
falling
running
lifting dangerously
fighting
```

You are detecting objects, tracking them, and applying business rules. This is technically correct and still very valuable.

---

## Phase 5: Incident Logging Dashboard

Save every confirmed event in a database such as SQLite.

### Event Database Schema

```sql
events
------
id
timestamp
track_id
event_type
zone_name
confidence
duration_seconds
frame_path
video_clip_path
status
```

### Events to Log

| Event                     | Logic                                        |
| ------------------------- | -------------------------------------------- |
| `NO_HELMET`               | Worker missing helmet for more than N frames |
| `NO_VEST`                 | Worker missing vest for more than N frames   |
| `ZONE_INTRUSION`          | Worker enters configured polygon             |
| `PPE_ZONE_VIOLATION`      | Worker enters zone without PPE               |
| `LONG_DURATION_VIOLATION` | Violation continues beyond threshold         |

### Avoid False Alert Spam

Do not log a violation immediately from one uncertain frame.

Use temporal confirmation:

```python
Trigger event only if:
- violation is detected in at least 10 of the previous 15 frames
- confidence > calibrated threshold
- same track_id has not generated the same event within cooldown period
```

This is one of the features that makes your project look production-oriented.

---

# 5. Model Evaluation: Do More Than Accuracy

The client specifically wants real-time detection. So reporting only mAP is incomplete.

## A. Detection Accuracy Metrics

Report:

| Metric           | Meaning                                   |
| ---------------- | ----------------------------------------- |
| `mAP50`          | Detection quality at IoU 0.50             |
| `mAP50-95`       | Stricter overall detector quality         |
| Precision        | How many predicted violations are correct |
| Recall           | How many actual violations are detected   |
| F1-score         | Balance of precision and recall           |
| Confusion matrix | Which PPE classes are confused            |

For a safety monitoring use case, **recall for violation classes** matters strongly because missing a worker without a helmet is worse than generating a small number of extra reviews.

---

## B. Per-Class Evaluation

Do not report only one overall mAP score.

Create a table like this:

| Class     | Precision | Recall | mAP50 | mAP50-95 |
| --------- | --------: | -----: | ----: | -------: |
| Person    |           |        |       |          |
| Helmet    |           |        |       |          |
| Vest      |           |        |       |          |
| No Helmet |           |        |       |          |
| No Vest   |           |        |       |          |

Your most important classes are:

```text
no_helmet
no_vest
```

---

## C. Speed and Latency Evaluation

Measure the entire real-time pipeline, not just model inference.

| Component          | What to Measure                               |
| ------------------ | --------------------------------------------- |
| Frame decoding     | Time to read frame from camera/video          |
| Preprocessing      | Resize, normalization, conversion             |
| Model inference    | ONNX/PyTorch forward pass                     |
| Postprocessing     | Confidence filtering, NMS, coordinate scaling |
| Tracking           | ByteTrack update time                         |
| Event rules        | Zone check and temporal filtering             |
| Rendering          | Drawing boxes and dashboard overlay           |
| End-to-end latency | Full frame processing time                    |
| Effective FPS      | Real display throughput                       |

Example result table:

| Backend      | Model   | Precision | mAP50-95 | Model Size | Inference ms | End-to-End ms | FPS |
| ------------ | ------- | --------: | -------: | ---------: | -----------: | ------------: | --: |
| PyTorch FP32 | YOLOv8n |           |          |            |              |               |     |
| ONNX FP32    | YOLOv8n |           |          |            |              |               |     |
| ONNX INT8    | YOLOv8n |           |          |            |              |               |     |
| PyTorch FP32 | YOLOv8s |           |          |            |              |               |     |
| ONNX FP32    | YOLOv8s |           |          |            |              |               |     |
| ONNX INT8    | YOLOv8s |           |          |            |              |               |     |

Ultralytics benchmarking tools report metrics such as model size, `mAP50-95`, and inference time across export formats including ONNX, TensorRT, and OpenVINO. ([Ultralytics Docs][4])

---

## D. Confidence Calibration Evaluation

This is a very good addition because most YOLO portfolio projects ignore it.

A model may say:

```text
Confidence = 0.90
```

But that does not always mean the prediction is correct 90% of the time.

### What to Evaluate

* Reliability diagram.
* Expected Calibration Error, or ECE.
* Precision-recall tradeoff at different confidence thresholds.
* Separate threshold for safety violations.

Example:

| Threshold | No Helmet Precision | No Helmet Recall | False Alerts / Minute |
| --------: | ------------------: | ---------------: | --------------------: |
|      0.25 |                     |                  |                       |
|      0.40 |                     |                  |                       |
|      0.55 |                     |                  |                       |
|      0.70 |                     |                  |                       |

### Deployment Decision

You may choose:

```text
No helmet threshold = 0.40
No vest threshold = 0.50
Helmet threshold = 0.45
```

Because violation recall may be more important than generic average accuracy.

---

# 6. ONNX Integration and Optimization

## Required Pipeline

```text
YOLOv8 PyTorch training
        ↓
best.pt
        ↓
Export to ONNX
        ↓
ONNX Runtime inference
        ↓
Real-time camera/video application
```

Ultralytics supports exporting trained YOLO models into ONNX format for deployment across different runtimes and hardware platforms. ([Ultralytics Docs][5])

ONNX Runtime provides execution providers for deploying ONNX models across CPU, GPU, and edge-device acceleration backends. ([ONNX Runtime][6])

---

## Models You Should Export

```text
weights/best.pt
weights/ppe_yolov8n_fp32.onnx
weights/ppe_yolov8n_int8.onnx
weights/ppe_yolov8s_fp32.onnx
weights/ppe_yolov8s_int8.onnx
```

## Optimization Experiments

| Experiment                     | Purpose                               |
| ------------------------------ | ------------------------------------- |
| FP32 ONNX                      | Baseline exported model               |
| INT8 ONNX quantization         | Smaller and faster CPU model          |
| Smaller image size: 640 → 512  | Test speed gain versus accuracy loss  |
| YOLOv8n versus YOLOv8s         | Accuracy-speed tradeoff               |
| Frame skipping                 | Process every second frame under load |
| Asynchronous capture/inference | Prevent camera-reading bottleneck     |
| Batch size 1 benchmark         | Correct real-time deployment setting  |

ONNX Runtime supports converting FP32 models to INT8 models through quantization APIs, including preprocessing, dynamic or static quantization, and debugging workflows. ([ONNX Runtime][7])

---

# 7. Suggested Architecture

```text
Camera / Video / RTSP Stream
        │
        ▼
Frame Capture Thread
        │
        ▼
Resize + Normalize + Letterbox
        │
        ▼
ONNX Runtime YOLOv8 Detector
        │
        ▼
Bounding Box Decoder + NMS
        │
        ▼
ByteTrack Multi-Object Tracker
        │
        ▼
PPE Compliance Rule Engine
        │
        ├── Helmet Missing
        ├── Vest Missing
        ├── Restricted Zone Entry
        └── Persistent Violation Detection
        │
        ▼
SQLite Event Logger + Evidence Saver
        │
        ▼
FastAPI Backend / Streamlit Dashboard
```

---

# 8. Recommended Technology Stack

| Component           | Tool                               |
| ------------------- | ---------------------------------- |
| Data annotation     | CVAT or Roboflow                   |
| Model training      | Ultralytics YOLOv8                 |
| Experiment tracking | MLflow or Weights & Biases         |
| Data validation     | Python scripts + visual inspection |
| Deployment model    | ONNX                               |
| Inference runtime   | ONNX Runtime                       |
| Tracking            | ByteTrack                          |
| Video processing    | OpenCV                             |
| API                 | FastAPI                            |
| Dashboard           | Streamlit or React frontend        |
| Database            | SQLite initially                   |
| Containerization    | Docker                             |
| Testing             | Pytest                             |
| Code quality        | Ruff + Black                       |

For your portfolio, **FastAPI + simple Streamlit dashboard** is enough. Do not spend too much time building a large frontend before your computer vision system is strong.

---

# 9. Dataset and Annotation Workflow

Even though you use a public dataset, include a proper data engineering workflow.

## Step 1: Download Dataset

Use the official Construction-PPE dataset or the Kaggle/Roboflow Construction Site Safety dataset.

## Step 2: Inspect Class Distribution

Generate:

```text
Number of images
Number of bounding boxes
Objects per class
Bounding box size distribution
Empty annotation files
Invalid bounding boxes
Train/validation/test split distribution
```

Example output:

| Class     | Train Boxes | Validation Boxes | Test Boxes |
| --------- | ----------: | ---------------: | ---------: |
| Person    |             |                  |            |
| Helmet    |             |                  |            |
| Vest      |             |                  |            |
| No Helmet |             |                  |            |
| No Vest   |             |                  |            |

## Step 3: Annotation Quality Audit

Display random samples with bounding boxes.

Manually inspect:

* Incorrect labels.
* Missing boxes.
* Very small PPE objects.
* Workers partially occluded.
* Background helmets incorrectly labeled as worn equipment.
* Class imbalance.

## Step 4: Add a Small Custom Evaluation Set

This is important.

Do not only test on the same dataset distribution used for training. Create a small external test set of approximately:

```text
100–300 images or short video frames
```

Possible sources:

* Public construction safety videos with appropriate usage rights.
* Your own manually gathered evaluation images.
* A second public PPE dataset not used for training.

This shows whether your model generalizes beyond the training dataset.

---

# 10. Training Plan

## Baseline Training

```bash
yolo detect train \
  model=yolov8n.pt \
  data=construction-ppe.yaml \
  epochs=80 \
  imgsz=640 \
  batch=16 \
  patience=15 \
  device=0
```

Then train:

```bash
yolo detect train \
  model=yolov8s.pt \
  data=construction-ppe.yaml \
  epochs=80 \
  imgsz=640 \
  batch=16 \
  patience=15 \
  device=0
```

## Experiments to Run

| Experiment         | Model      |  Image Size | Goal                         |
| ------------------ | ---------- | ----------: | ---------------------------- |
| Baseline A         | YOLOv8n    |         640 | Fast baseline                |
| Baseline B         | YOLOv8s    |         640 | Accuracy baseline            |
| Speed Model        | YOLOv8n    |         512 | Higher FPS                   |
| Small-object Model | YOLOv8s    |         768 | Better distant PPE detection |
| ONNX FP32          | Best model | Chosen size | Deployment comparison        |
| ONNX INT8          | Best model | Chosen size | CPU optimization             |

---

# 11. Evaluation Experiments That Make the Project Stand Out

## Experiment 1: Accuracy Versus Speed

Question:

```text
Is YOLOv8s accurate enough to justify its lower FPS compared with YOLOv8n?
```

Produce:

| Model   | mAP50-95 | No Helmet Recall | ONNX FPS | Recommendation |
| ------- | -------: | ---------------: | -------: | -------------- |
| YOLOv8n |          |                  |          |                |
| YOLOv8s |          |                  |          |                |

---

## Experiment 2: Input Resolution Tradeoff

Question:

```text
Does increasing image size improve small helmet detection enough to justify latency?
```

| Image Size | mAP50-95 | No Helmet Recall | End-to-End FPS |
| ---------: | -------: | ---------------: | -------------: |
|        416 |          |                  |                |
|        512 |          |                  |                |
|        640 |          |                  |                |
|        768 |          |                  |                |

---

## Experiment 3: PyTorch Versus ONNX

Question:

```text
Does ONNX provide faster deployment without meaningful accuracy loss?
```

| Runtime      | Accuracy Difference | Inference Time | FPS | Model Size |
| ------------ | ------------------: | -------------: | --: | ---------: |
| PyTorch FP32 |            Baseline |                |     |            |
| ONNX FP32    |                     |                |     |            |
| ONNX INT8    |                     |                |     |            |

---

## Experiment 4: Alert Stability

Question:

```text
How many false alerts are reduced by temporal confirmation?
```

| Event Logic           | False Alerts / Minute | Missed Violations | Mean Alert Delay |
| --------------------- | --------------------: | ----------------: | ---------------: |
| Per-frame alerts      |                       |                   |                  |
| 5-frame confirmation  |                       |                   |                  |
| 10-of-15 confirmation |                       |                   |                  |
| Tracking + cooldown   |                       |                   |                  |

This is an excellent senior-style experiment because it measures application usefulness, not only model accuracy.

---

# 12. Repository Structure

```text
siteguard-ai/
│
├── README.md
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
│
├── configs/
│   ├── training.yaml
│   ├── inference.yaml
│   └── zones.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── samples/
│   └── external_test/
│
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_training_results.ipynb
│   ├── 03_calibration_analysis.ipynb
│   └── 04_speed_benchmark.ipynb
│
├── src/
│   ├── data/
│   │   ├── validate_dataset.py
│   │   ├── visualize_annotations.py
│   │   └── class_distribution.py
│   │
│   ├── training/
│   │   ├── train_yolo.py
│   │   ├── evaluate.py
│   │   └── export_onnx.py
│   │
│   ├── inference/
│   │   ├── pytorch_detector.py
│   │   ├── onnx_detector.py
│   │   ├── preprocess.py
│   │   ├── postprocess.py
│   │   └── benchmark.py
│   │
│   ├── tracking/
│   │   └── tracker.py
│   │
│   ├── events/
│   │   ├── rule_engine.py
│   │   ├── zone_monitor.py
│   │   └── event_logger.py
│   │
│   ├── api/
│   │   └── main.py
│   │
│   └── dashboard/
│       └── app.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_postprocessing.py
│   ├── test_zone_logic.py
│   └── test_event_logging.py
│
├── weights/
│   ├── best.pt
│   ├── model_fp32.onnx
│   └── model_int8.onnx
│
├── outputs/
│   ├── predictions/
│   ├── benchmark_results/
│   ├── evidence/
│   └── logs/
│
└── reports/
    ├── model_card.md
    ├── performance_report.md
    └── failure_analysis.md
```

---

# 13. Application Screens

Your demo application should contain four views.

## 1. Live Monitoring View

Shows:

```text
Live stream
Bounding boxes
Worker tracking IDs
Current FPS
Active violations
Zone overlays
```

## 2. Incident Log View

Shows:

| Time     | Worker ID | Event               | Confidence | Evidence   |
| -------- | --------: | ------------------- | ---------: | ---------- |
| 14:22:09 |        12 | No Helmet in Zone A |       0.91 | View Frame |

## 3. Performance Dashboard

Shows:

```text
Average FPS
P95 latency
Number of violations
False alert statistics
Backend selected: ONNX FP32 / ONNX INT8
```

## 4. Model Comparison View

Shows:

| Model   | Backend | mAP50-95 | FPS | Model Size |
| ------- | ------- | -------: | --: | ---------: |
| YOLOv8n | PyTorch |          |     |            |
| YOLOv8n | ONNX    |          |     |            |
| YOLOv8s | ONNX    |          |     |            |

---

# 14. What to Include in Your README

Your README must look like a proper engineering project, not a notebook dump.

## README Sections

```text
1. Project Overview
2. Problem Statement
3. Demo GIF / Video
4. Features
5. Dataset and Class Definitions
6. Model Training
7. ONNX Export and Runtime Integration
8. Tracking and Event Logic
9. Accuracy Evaluation
10. Latency and FPS Benchmarking
11. Calibration and Threshold Selection
12. Failure Analysis
13. Installation Instructions
14. API Usage
15. Docker Deployment
16. Limitations and Future Work
```

---

# 15. What Makes It Look Senior-Level

Add these items after completing the working system:

## Must Include

* Proper validation and external test split.
* ONNX inference without relying only on the Ultralytics predict wrapper.
* Latency profiling broken into preprocessing, inference, postprocessing, tracking, and rendering.
* FP32 versus INT8 benchmark.
* Confidence threshold selection based on precision-recall curves.
* Temporal rule engine to suppress repeated false alerts.
* Dockerized application.
* Unit tests for zone checking and event logging.
* Failure analysis report.

## Optional Strong Additions

* RTSP camera support.
* FastAPI endpoint for inference.
* Streamlit monitoring dashboard.
* Alert notification through email or webhook.
* MLflow experiment logging.
* Grafana dashboard for runtime statistics.
* TensorRT comparison when you have access to an NVIDIA GPU.

---

# 16. What Not to Do

Avoid making the project too large initially.

Do **not** begin with:

* Fire detection.
* Fall detection.
* Helmet detection.
* Vehicle detection.
* Face recognition.
* Pose estimation.
* Accident prediction.
* Multi-camera surveillance.

all in one repository.

That will become messy and unfinished.

Build one polished product:

```text
Real-time PPE violation monitoring with ONNX deployment, tracking, event logging, and performance benchmarking.
```

That is enough to strongly match the project description.

---

# 17. Execution Roadmap

## Stage 1: Dataset and Baseline Model

* Download Construction-PPE dataset.
* Audit annotations and class balance.
* Remap to five target classes.
* Train YOLOv8n and YOLOv8s.
* Compare validation performance.

## Stage 2: Deployment Model

* Export best checkpoint to ONNX.
* Implement ONNX Runtime inference.
* Verify prediction parity against PyTorch.
* Profile speed and memory.

## Stage 3: Real-Time Application

* Webcam/video input.
* Bounding boxes and FPS overlay.
* ByteTrack integration.
* Zone drawing and zone-violation logic.

## Stage 4: Event Intelligence

* Temporal confirmation.
* Cooldown-based duplicate suppression.
* SQLite incident logger.
* Evidence screenshot saving.

## Stage 5: Optimization and Reporting

* FP32 versus INT8.
* Resolution experiments.
* Latency breakdown.
* Calibration analysis.
* Failure case report.
* Docker deployment.
* Demo video and GitHub README.

---

# 18. Final Recommended Project Scope

## Build This

### **SiteGuard AI — Real-Time PPE Compliance and Restricted-Zone Safety Monitoring Using YOLOv8 and ONNX Runtime**

### Minimum Deliverables

| Deliverable                                  | Required |
| -------------------------------------------- | -------- |
| Public PPE dataset integration               | Yes      |
| Custom YOLOv8 fine-tuning                    | Yes      |
| Annotation analysis and visualization        | Yes      |
| PyTorch evaluation                           | Yes      |
| ONNX export                                  | Yes      |
| ONNX Runtime inference implementation        | Yes      |
| Webcam/video real-time demo                  | Yes      |
| FPS and latency profiling                    | Yes      |
| Precision, recall, mAP and confusion matrix  | Yes      |
| Tracking-based worker IDs                    | Yes      |
| Violation event logging                      | Yes      |
| Restricted-zone alerts                       | Yes      |
| FP32 versus INT8 comparison                  | Yes      |
| Calibration or confidence-threshold analysis | Yes      |
| Dockerized deployment                        | Yes      |
| Technical README and demo video              | Yes      |

### Recommended Technology Choice

```text
Dataset: Ultralytics Construction-PPE
Model: YOLOv8n and YOLOv8s
Deployment: ONNX Runtime
Tracking: ByteTrack
Backend: FastAPI
Dashboard: Streamlit
Storage: SQLite
Packaging: Docker
Experiment Tracking: MLflow or Weights & Biases
```

This gives you a project that is directly relevant to a paid YOLO/ONNX role, technically realistic, deployable, measurable, and much stronger than simply training an object detector and showing bounding boxes.

[1]: https://docs.ultralytics.com/datasets/detect/construction-ppe?utm_source=chatgpt.com "Construction-PPE Dataset"
[2]: https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow?utm_source=chatgpt.com "Construction Site Safety Image Dataset Roboflow"
[3]: https://docs.ultralytics.com/?utm_source=chatgpt.com "Ultralytics Docs: Home"
[4]: https://docs.ultralytics.com/modes/benchmark?utm_source=chatgpt.com "Model Benchmarking with Ultralytics YOLO"
[5]: https://docs.ultralytics.com/modes/export?utm_source=chatgpt.com "Model Export with Ultralytics YOLO"
[6]: https://onnxruntime.ai/docs/execution-providers/?utm_source=chatgpt.com "ONNX Runtime Execution Providers"
[7]: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html?utm_source=chatgpt.com "Quantize ONNX models | onnxruntime"
