#!/usr/bin/env bash
# Stage 3 OT re-run (Sinkhorn 300 iters) + Stage 5 Exp G / H / I (step) / I (FLOPs-matched).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/akshat/Documents/Diffusion/.venv311/bin/python
CK=outputs/stage2_centered/stage2_matched_checkpoint.pt
CFG=configs/stage1_stage2.json
run() { local name=$1; shift; echo "=== $(date '+%F %T') START $name"; \
  $PY -u scripts/train_alternating.py --config $CFG --stage2-ckpt $CK "$@" 2>&1 | grep -v Warning | tee outputs/alt_full/$name.log; \
  echo "=== $(date '+%F %T') END $name"; }
run stage3_ot_iters300 --mode coupling --out-dir outputs/alt_full/stage3_iters300 --set 'coupling_study_modes=["ot"]'
run exp_g --mode alternating --tag exp_g
run exp_h --mode alternating --tag exp_h --set lambda_straight=0
run exp_i --mode sequential  --tag exp_i
run exp_i_flops --mode sequential --tag exp_i_flops --match-compute-from outputs/alt_full/exp_g/exp_g_metrics.json --match flops
echo "=== ALL DONE"
