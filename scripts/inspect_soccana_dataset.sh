#!/usr/bin/env bash
set -euo pipefail

# Quick dataset sanity report:
# - image counts per split
# - label file counts per split
# - class distribution summary from labels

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

if [[ ! -d "$DATASET_ROOT/images" || ! -d "$DATASET_ROOT/labels" ]]; then
  log "ERROR" "Dataset not found at $DATASET_ROOT"
  exit 1
fi

for split in train val test; do
  img_dir="$DATASET_ROOT/images/$split"
  lbl_dir="$DATASET_ROOT/labels/$split"
  if [[ -d "$img_dir" ]]; then
    img_count="$(find "$img_dir" -type f | wc -l)"
    log "INFO" "images/$split: $img_count"
  fi
  if [[ -d "$lbl_dir" ]]; then
    lbl_count="$(find "$lbl_dir" -type f -name '*.txt' | wc -l)"
    log "INFO" "labels/$split: $lbl_count"
  fi
done

if [[ -d "$DATASET_ROOT/labels/train" ]]; then
  log "INFO" "Class distribution (train labels):"
  "$PY" -m src.data.class_distribution \
    --labels-dir "$DATASET_ROOT/labels/train" \
    --class-names "Player,Ball,Referee"
fi
