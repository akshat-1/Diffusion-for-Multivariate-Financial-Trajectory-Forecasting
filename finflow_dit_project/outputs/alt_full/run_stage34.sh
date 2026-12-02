#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/akshat/Documents/Diffusion/.venv311/bin/python
CK=outputs/stage2_centered/stage2_matched_checkpoint.pt
$PY -u scripts/train_alternating.py --config configs/stage1_stage2.json --stage2-ckpt $CK --mode coupling   2>&1 | grep -v Warning | tee outputs/alt_full/stage3.log
$PY -u scripts/train_alternating.py --config configs/stage1_stage2.json --stage2-ckpt $CK --mode rloo_check 2>&1 | grep -v Warning | tee outputs/alt_full/stage4.log
