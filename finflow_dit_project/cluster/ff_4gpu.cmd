#!/bin/bash
#PBS -N ff_conv
#PBS -o ff_conv.log
#PBS -e ff_conv.err
#PBS -l walltime=12:00:00
#PBS -l select=2:ncpus=32:ngpus=2:mem=160gb
#PBS -q gpuq
# FinFlow v2 convergence-with-compute study: 4 INDEPENDENT single-GPU experiments (no DDP),
# two per node, picked by node rank. Outputs: $PROJECT_DIR/outputs/cluster/<exp>/
set -euo pipefail
PROJECT_DIR="$HOME/scratch/finflow/finflow_dit_project"
cd "$PROJECT_DIR"
TAG="$(printf '%s' "${PBS_JOBID:-local}" | tr -c 'A-Za-z0-9_.-' '_')"
mapfile -t NODES < <(sort -u "$PBS_NODEFILE")
NODE0="$(echo "${NODES[0]}" | cut -d. -f1)"
LAUNCHER="$PROJECT_DIR/cluster/.ff_node_${TAG}.sh"
cat > "$LAUNCHER" <<LEOF
#!/bin/bash
set -uo pipefail
PROJECT_DIR="$PROJECT_DIR"
cd "\$PROJECT_DIR"
source cluster/ff_env.sh
H=\$(hostname -s)
mkdir -p outputs/cluster
exec >> "outputs/cluster/node_\${H}_${TAG}.log" 2>&1
echo "[node \$H] start \$(date)"; nvidia-smi --query-gpu=index,name,memory.total --format=csv
if [[ "\$H" == "$NODE0" ]]; then
  EXP_A=(syn_sym_200k_M16 scripts/train_score_generator.py --data synthetic --train-days 200000 --arms es_anchor --symmetric --M 16 --batch 16 --steps 40000 --log-every 2000)
  EXP_B=(syn_sym_20k_M16_lr6e-4 scripts/train_score_generator.py --data synthetic --train-days 20000 --arms es_anchor --symmetric --M 16 --batch 16 --steps 40000 --lr 6e-4 --log-every 2000)
else
  EXP_A=(mm_p4_M16 scripts/multimarket_scaling.py --arms p4 --M 16 --batch 16 --steps 20000 --log-every 1000)
  EXP_B=(mm_p4_M16_large scripts/multimarket_scaling.py --config configs/stage1_stage2_large.json --arms p4 --M 16 --batch 16 --steps 20000 --log-every 1000)
fi
run() { local gpu=\$1; shift; local name=\$1; shift; local out=outputs/cluster/\$name; mkdir -p \$out
  echo "[node \$H] gpu \$gpu -> \$name"
  CUDA_VISIBLE_DEVICES=\$gpu "\$PY" -W ignore "\$@" --out \$out > \$out/run.log 2>&1; echo "[node \$H] \$name exit \$? \$(date)"; }
run 0 "\${EXP_A[@]}" &
run 1 "\${EXP_B[@]}" &
wait
echo "[node \$H] done \$(date)"
LEOF
chmod +x "$LAUNCHER"
echo "ff_conv on ${NODES[*]}"
/opt/pbs/bin/pbsdsh -v -- "$LAUNCHER"
STATUS=$?
rm -f "$LAUNCHER"
exit $STATUS
