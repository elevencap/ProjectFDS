#!/usr/bin/env bash
# Bounded Track C profiling pilot: the unchanged recipe from scripts/train.sh, stopped after
# PILOT_STEPS updates, with per-phase timers, one torch.profiler window, compiler graph-break /
# recompile logs and a read-only nvidia-smi monitor. Pilot numbers are NOT a timing result:
# the phase timers add CUDA synchronizations. See proposal/INSTRUMENTATION.md.
#
#   GPU_ID=0 bash scripts/profile.sh
#   GPU_ID=0 PILOT_STEPS=300 PROFILE_WINDOW=100:10 OUT_DIR=runs/pilot_profile_a bash scripts/profile.sh
#   # resume from a branch checkpoint to profile a later stage (mixture / full-softmax cooldown):
#   GPU_ID=0 OUT_DIR=runs/pilot_profile_cooldown bash scripts/profile.sh --resume runs/ref/stage1_end.pt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
steps="${PILOT_STEPS:-300}"
window="${PROFILE_WINDOW:-100:10}"
save_interval="${PILOT_SAVE_INTERVAL:-200}"
gpu_id="${GPU_ID:-0}"
export GPU_ID="$gpu_id"
export OUT_DIR="${OUT_DIR:-runs/pilot_profile_$(date +%Y%m%d_%H%M%S)}"
export TORCH_LOGS="${TORCH_LOGS:-graph_breaks,recompiles}"
# Later flags win in argparse, so these override the launcher's --save-interval 1000.
export EXTRA_TRAIN_ARGS="--stop-after-steps $steps --profile-steps $window --phase-timing --save-interval $save_interval ${EXTRA_TRAIN_ARGS:-}"

mkdir -p "$OUT_DIR"
monitor_pid=""
if command -v nvidia-smi >/dev/null 2>&1; then
  # Read-only utilisation/power/clock/memory monitor, one sample per second.
  nvidia-smi dmon -i "$gpu_id" -s pucm -o T >"$OUT_DIR/gpu_dmon.log" 2>&1 &
  monitor_pid=$!
fi
trap '[[ -n "$monitor_pid" ]] && kill "$monitor_pid" 2>/dev/null || true' EXIT
echo "profiling pilot -> $OUT_DIR ($steps updates, profiler window $window)"
bash scripts/train.sh "$@"
