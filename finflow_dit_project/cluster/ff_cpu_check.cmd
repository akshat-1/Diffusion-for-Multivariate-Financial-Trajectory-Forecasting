#!/bin/bash
#PBS -N ff_check
#PBS -o ff_check.log
#PBS -e ff_check.err
#PBS -l walltime=02:00:00
#PBS -l select=1:ncpus=8:mem=32gb
# CPU validation of the FinFlow code on the cluster env: unit gates + tiny smoke runs.
set -euo pipefail
PROJECT_DIR="$HOME/scratch/finflow/finflow_dit_project"
cd "$PROJECT_DIR"
source cluster/ff_env.sh
"$PY" -c "import torch, numpy, pandas, sklearn, scipy; print('env', torch.__version__, numpy.__version__, pandas.__version__, sklearn.__version__)"
"$PY" -W ignore -m unittest tests.test_engineering_gates 2>&1 | tail -4
"$PY" -W ignore scripts/train_score_generator.py --data synthetic --train-days 3000 --steps 20 --log-every 10 \
    --n-eval 24 --M-eval 16 --arms es_anchor --symmetric --M 16 --batch 4 --out /tmp/ff_smoke_syn_$$
"$PY" -W ignore scripts/multimarket_scaling.py --arms p1 --steps 10 --log-every 5 --M 16 --batch 4 --M-eval 16 \
    --out /tmp/ff_smoke_mm_$$ 2>&1 | grep -E "data\]|heldout|Error|Trace" | cut -c1-200
rm -rf /tmp/ff_smoke_syn_$$ /tmp/ff_smoke_mm_$$
echo "FF_CHECK_OK"
