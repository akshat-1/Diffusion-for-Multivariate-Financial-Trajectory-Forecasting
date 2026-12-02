#!/bin/bash
# FinFlow daily live verification (forecasting only, NO trading). Run once per weekday evening.
#  1. NIFTY 50: fetch fresh data, register write-once forecasts, score the ledger, report
#  2. Cross-market (US / Europe / Japan / India Next 50): fresh download + register latest forecasts
#  3. Cross-market: score + report every registered forecast
# Re-running on the same day is safe: forecasts are write-once per (model, origin).
set -uo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/Documents/Diffusion/.venv311/bin/python}"
CKPTS=(outputs/multimarket_scaling/p4_skew.pt outputs/score_generator_real/es_anchor.pt
       outputs/score_generator_real/es_noanchor.pt outputs/stage2_centered/stage2_matched_checkpoint.pt)
cd "$PROJECT_DIR"
mkdir -p logs/daily_live
LOG="logs/daily_live/$(date +%Y%m%d_%H%M).log"
exec >> "$LOG" 2>&1
CK_ARGS=(); for c in "${CKPTS[@]}"; do CK_ARGS+=(--ckpt "$c"); done
step() { echo; echo "=== $1 ($(date '+%F %T %Z'))"; shift; "$@"; echo "=== exit $?"; }
step "NIFTY 50 daily" "$PY" -W ignore scripts/live_forecast.py daily "${CK_ARGS[@]}"
step "cross-market register" "$PY" -W ignore scripts/cross_market_eval.py --latest-only "${CK_ARGS[@]}"
step "cross-market score+report" "$PY" -W ignore scripts/cross_market_live.py score report
echo "=== done $(date '+%F %T %Z')"
