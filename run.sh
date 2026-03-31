#!/bin/bash

CFG=$1
NAME=$(basename "$CFG" .yaml)

python train.py \
  --cfg "$CFG" \
  --name "$NAME" \
  --project /home/huangda508/wwj/Clutter-detection/runs/train/resample \
  --batch 64 \
  --workers 16 \
  --cache \
  --device 0