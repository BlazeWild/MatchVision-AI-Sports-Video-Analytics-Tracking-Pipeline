#!/usr/bin/env bash
set -euo pipefail

# Post-download preprocessing for Soccana dataset.
# - deduplicate label rows
# - build balanced manifests (v1 auto + v2 fixed)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

log() {
  local level="$1"
  shift
  printf '[%s] %s\n' "$level" "$*"
}

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

DATASET_ROOT="${DATASET_ROOT:-data/raw/soccana_v1/V1}"

if [[ ! -d "$DATASET_ROOT/images/train" || ! -d "$DATASET_ROOT/labels/train" ]]; then
  log "ERROR" "Dataset not found at $DATASET_ROOT. Run scripts/download_soccana_dataset.sh first."
  exit 1
fi

log "INFO" "Using python interpreter: $PY"
log "INFO" "[1/3] Deduplicating labels"
"$PY" -m src.data.deduplicate_yolo_labels --labels-root "$DATASET_ROOT/labels"

log "INFO" "[2/3] Building auto balanced manifest (train_balanced.txt)"
"$PY" -m src.data.build_balanced_manifest \
  --dataset-root "$DATASET_ROOT" \
  --split train \
  --output "$DATASET_ROOT/train_balanced.txt" \
  --strategy auto \
  --max-multiplier 4.0 \
  --summary-json outputs/benchmark_results/train_manifest_summary.json

log "INFO" "[3/3] Building recommended v2 fixed manifest (train_balanced_v2.txt)"
"$PY" -m src.data.build_balanced_manifest \
  --dataset-root "$DATASET_ROOT" \
  --split train \
  --output "$DATASET_ROOT/train_balanced_v2.txt" \
  --strategy fixed \
  --fixed-weights '0:1,1:2.7,2:1.8' \
  --max-multiplier 3.0 \
  --summary-json outputs/benchmark_results/train_manifest_summary_v2.json

log "INFO" "Dataset preprocessing complete"
