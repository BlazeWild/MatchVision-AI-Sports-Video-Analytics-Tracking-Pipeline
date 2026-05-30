#!/usr/bin/env bash
set -euo pipefail

# Download + extract Soccana dataset used by this project.
# Usage:
#   ./scripts/download_soccana_dataset.sh
# Optional env overrides:
#   DATA_DIR=/path/to/data/raw
#   FORCE_REDOWNLOAD=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/raw}"
DOWNLOAD_DIR="$DATA_DIR/datasets_downloads"
ZIP_PATH="$DOWNLOAD_DIR/soccana_v1.zip"
EXTRACT_DIR="$DATA_DIR/soccana_v1"

DATASET_URL="https://huggingface.co/datasets/Adit-jain/Soccana_player_ball_detection_v1/resolve/main/V1.zip"

log() {
  local level="$1"
  shift
  printf '[%s] %s\n' "$level" "$*"
}

require_cmd() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    log "ERROR" "Missing required command: $cmd"
    exit 1
  fi
}

require_cmd wget
require_cmd unzip
require_cmd find
require_cmd wc

mkdir -p "$DOWNLOAD_DIR" "$EXTRACT_DIR"

if [[ "${FORCE_REDOWNLOAD:-0}" == "1" && -f "$ZIP_PATH" ]]; then
  log "INFO" "FORCE_REDOWNLOAD=1 set; removing existing zip at $ZIP_PATH"
  rm -f "$ZIP_PATH"
fi

log "INFO" "[1/3] Downloading dataset zip with resume enabled"
wget -c "$DATASET_URL" -O "$ZIP_PATH"

if [[ -f "$ZIP_PATH" ]]; then
  zip_size_gb="$(du -BG "$ZIP_PATH" | awk '{print $1}' | tr -d 'G')"
  log "INFO" "Downloaded zip size: ${zip_size_gb}GB"
fi

log "INFO" "[2/3] Extracting archive"
unzip -q -o "$ZIP_PATH" -d "$EXTRACT_DIR"

if [[ ! -d "$EXTRACT_DIR/V1/images/train" || ! -d "$EXTRACT_DIR/V1/labels/train" ]]; then
  log "ERROR" "Dataset extraction check failed. Expected folders missing under $EXTRACT_DIR/V1"
  exit 1
fi

log "INFO" "[3/3] Dataset ready at: $EXTRACT_DIR/V1"

train_count="$(find "$EXTRACT_DIR/V1/images/train" -type f | wc -l)"
test_count="$(find "$EXTRACT_DIR/V1/images/test" -type f | wc -l)"

log "INFO" "Train images count: $train_count"
log "INFO" "Test images count:  $test_count"
