#!/bin/bash
CFG=$1
NAME=$(basename "$CFG" .yaml)

python train.py --cfg "$CFG" --name "$NAME" --batch 128 --workers 16 --cache --device 0