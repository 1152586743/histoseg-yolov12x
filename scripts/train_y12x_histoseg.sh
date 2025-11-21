#!/usr/bin/env bash
set -euo pipefail

# 手动先在外面激活: conda activate yolo12

MODEL_INIT="/data/yhu10/puma_reproduce/4_model_test/yolo12/weights/yolov12x-seg.pt"
DATA_YAML="/data/yhu10/Tissue/Hist-seg/yolo12x/data/histoseg_p1024.yaml"
PROJECT="/data/yhu10/Tissue/Hist-seg/yolo12x/runs"
RUN_NAME="y12x_seg_histoseg_p1024_$(date +%m%d_%H%M)"

yolo train \
  model="$MODEL_INIT" \
  data="$DATA_YAML" \
  epochs=100 \
  imgsz=1024 \
  batch=6 \
  workers=8 \
  device=0 \
  project="$PROJECT" \
  name="$RUN_NAME" \
  amp=False \
  seed=42 \
  patience=20
