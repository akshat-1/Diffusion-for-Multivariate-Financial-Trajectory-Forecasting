#!/usr/bin/env bash
# Resume the Stage 5 queue after the orphaned Exp G process (pid given as $1) exits.
set -euo pipefail
cd "$(dirname "$0")/../.."
while kill -0 "$1" 2>/dev/null; do sleep 30; done
PY=/home/akshat/Documents/Diffusion/.venv311/bin/python
CK=outputs/stage2_centered/stage2_matched_checkpoint.pt
CFG=configs/stage1_stage2.json
test -f outputs/alt_full/exp_g/deploy_checkpoint.pt || { echo "Exp G did not finish (no deploy checkpoint)"; exit 1; }
run() { local name=$1; shift; echo "=== $(date '+%F %T') START $name"; \
  $PY -u scripts/train_alternating.py --config $CFG --stage2-ckpt $CK "$@" 2>&1 | grep --line-buffered -v Warning | tee outputs/alt_full/$name.log; \
  echo "=== $(date '+%F %T') END $name"; }
run exp_h --mode alternating --tag exp_h --set lambda_straight=0
run exp_i --mode sequential  --tag exp_i
run exp_i_flops --mode sequential --tag exp_i_flops --match-compute-from outputs/alt_full/exp_g/exp_g_metrics.json --match flops
echo "=== ALL DONE"
