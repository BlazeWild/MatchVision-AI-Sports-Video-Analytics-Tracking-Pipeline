# MatchVision AI

Real-time football analytics system using YOLO + ONNX Runtime for detection, tracking, team assignment, possession estimation, and event intelligence.

## Project Goals

This project implements the full pipeline:

- SoccerNet-style data preparation to YOLO format
- YOLOv8 training (`Player`, `Ball`, `Referee`)
- ONNX export and runtime inference
- Real-time tracking and team classification
- Pitch-zone event intelligence
- Approximate possession analytics
- SQLite event logging with evidence images
- FastAPI backend + Streamlit dashboard
- End-to-end benchmark reporting

## Repository Structure

```text
configs/
data/
notebooks/
outputs/
reports/
src/
tests/
weights/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Download and Preprocess (Soccana)

Download + extract (resume supported):

```bash
./scripts/download_soccana_dataset.sh
```

Preprocess (deduplicate + balanced manifests):

```bash
./scripts/prepare_soccana_dataset.sh
```

Inspect split counts + class distribution:

```bash
./scripts/inspect_soccana_dataset.sh
```

Dataset path used by configs:

```text
data/raw/soccana_v1/V1
```

## 1) Data Conversion and Validation

The downloaded Soccana dataset is already in YOLO format at `data/raw/soccana_v1/V1`; you do not need to run the SoccerNet converter for it. Validate the included labels with:

```bash
python -m src.data.validate_dataset --dataset-dir data/raw/soccana_v1/V1
```

Only use the converter when you have your own video plus SoccerNet-style CSV/TXT annotations. Replace these placeholder paths with files that exist locally:

```bash
python -m src.data.convert_soccernet_to_yolo \
  --video path/to/match.mp4 \
  --annotations path/to/match_annotations.csv \
  --output-dir data/processed/soccernet \
  --extract-frames
```

Then validate the converted labels:

```bash
python -m src.data.validate_dataset --dataset-dir data/processed/soccernet
```

Remove duplicate YOLO label rows (optional but recommended):

```bash
python -m src.data.deduplicate_yolo_labels --labels-root data/raw/soccana_v1/V1/labels
```

Build an oversampled train manifest for imbalance handling (does not remove data):

```bash
python -m src.data.build_balanced_manifest \
  --dataset-root data/raw/soccana_v1/V1 \
  --split train \
  --output data/raw/soccana_v1/V1/train_balanced.txt \
  --strategy auto \
  --max-multiplier 4.0
```

Create train/val/test split expected by `configs/soccernet.yaml`:

```bash
python -m src.data.split_yolo_dataset \
  --dataset-root data/processed/soccernet \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --cleanup-original
```

Class distribution:

```bash
python -m src.data.class_distribution --labels-dir data/processed/soccernet/labels
```

## 2) Train and Evaluate YOLO

Train baselines:

```bash
python -m src.training.train_yolo --config configs/training.yaml
```

Train class-imbalance-aware variant (oversampling + class-weighted loss):

```bash
python -m src.training.train_yolo --config configs/training_soccana_weighted.yaml
```

Recommended v2 (moderate oversampling + moderate class weighting, `yolov8s` only):

```bash
python -m src.data.build_balanced_manifest \
  --dataset-root data/raw/soccana_v1/V1 \
  --split train \
  --output data/raw/soccana_v1/V1/train_balanced_v2.txt \
  --strategy fixed \
  --fixed-weights '0:1,1:2.7,2:1.8' \
  --max-multiplier 3.0 \
  --summary-json outputs/benchmark_results/train_manifest_summary_v2.json

python -m src.training.train_yolo --config configs/training_soccana_weighted_v2.yaml
```

Quick verification run (50% data, faster):

```bash
python -m src.training.train_yolo --config configs/training_soccana_weighted_v2_quick50.yaml
```

Evaluate checkpoint:

```bash
python -m src.training.evaluate \
  --model outputs/training_runs/yolov8s/weights/best.pt \
  --data configs/soccernet.yaml \
  --imgsz 640 \
  --output outputs/evaluation/yolov8s_metrics.json
```

## 3) Export ONNX

Export FP32 and optional INT8:

```bash
python -m src.training.export_onnx \
  --weights outputs/training_runs/yolov8s/weights/best.pt \
  --imgsz 640 \
  --output-dir weights \
  --int8
```

## 4) Run Real-Time Pipeline

```bash
python -m src.pipeline.run_realtime \
  --config configs/inference.yaml \
  --zones configs/zones.yaml \
  --source data/raw/match_clip.mp4 \
  --display
```

## 5) Benchmark

```bash
python -m src.inference.benchmark \
  --config configs/inference.yaml \
  --zones configs/zones.yaml \
  --source data/raw/match_clip.mp4 \
  --frames 400 \
  --output outputs/benchmark_results/latest.json
```

## 6) API and Dashboard

Run API:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Run Streamlit dashboard:

```bash
streamlit run src/dashboard/app.py
```

## Testing

```bash
pytest -q
```

## Notes on Scope

- Ball detection is expected to be the hardest class; tune class-specific thresholds.
- Possession is intentionally marked as approximate and stabilized with temporal rules.
- The default tracker is an IoU baseline for reliability; you can later replace it with ByteTrack/BoT-SORT.

## Suggested Next Technical Upgrades

1. Replace `IoUTracker` with ByteTrack or BoT-SORT and report HOTA/IDF1.
2. Add region-based second-stage ball detection for tiny-object recall.
3. Add automated calibration report for class thresholds and confidence reliability.
