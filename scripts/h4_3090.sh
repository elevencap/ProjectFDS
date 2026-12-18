#!/usr/bin/env bash
# RTX 3090: the unchanged reference run (Track C matched control, ~11 h), then H4 cooldown-only
# branches from its stage1_end.pt (~3.5 h each). Run from the repository root inside tmux, after
# scripts/install.sh and with the prepared corpus in data/ultrafineweb_3b:
#
#   bash scripts/h4_3090.sh                         # reference + 1-sqrt + 1-square
#   H4_SHAPES="1-sqrt 1-square linear-0.7" bash scripts/h4_3090.sh
#   AUTO_STOP=1 bash scripts/h4_3090.sh             # Vast.ai: STOP (not destroy) the instance
#                                                   # when the script ends, success or failure
#
# AUTO_STOP=1 needs the Vast CLI (`uv tool install vastai`) and the per-instance variables
# CONTAINER_ID / CONTAINER_API_KEY. They are checked at start (a harmless "start instance" call
# on the running instance), so a broken setup fails now, not after the night. Ctrl+C by hand
# does NOT stop the instance. Stop keeps the disk (runs, checkpoints, data); storage is billed.
#
# Re-running skips finished parts (a completed reference / branch is detected by its final
# checkpoint). An interrupted reference is NOT resumed automatically: its Track C timer would no
# longer be a single process; decide by hand. Outputs: runs/ref_3090, runs/h4_<shape>,
# runs/h4_summary.md, runs/h4_results.tar.gz (logs only).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"
REF=runs/ref_3090
SHAPES="${H4_SHAPES:-1-sqrt 1-square}"
mkdir -p runs
log() { echo "$(date -Is) $*" | tee -a runs/h4_3090.log; }

gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ "$gpu" != *"RTX 3090"* || "$gpu" == *"3090 Ti"* ]]; then
  log "ABORT: Track C requires an RTX 3090 (found '$gpu')"; exit 2
fi
[[ -f "$DATA_DIR/metadata.json" ]] || { log "ABORT: $DATA_DIR not prepared"; exit 1; }
# Same compiler logging in every arm (only prints at compile time).
export TORCH_LOGS="${TORCH_LOGS:-graph_breaks,recompiles}"

# Read-only GPU monitor for one run (1 sample/s): power, utilisation, clocks, memory.
start_dmon() { nvidia-smi dmon -i 0 -s pucm -o T >"$1/gpu_dmon.log" 2>&1 & DMON=$!; }
stop_dmon() { [[ -n "${DMON:-}" ]] && kill "$DMON" 2>/dev/null; DMON=""; }

# Optional Vast.ai self-stop at the end (see header).
AUTO_STOP="${AUTO_STOP:-0}"
VASTAI="$(command -v vastai || echo "$HOME/.local/bin/vastai")"
INTERRUPTED=0
if [[ "$AUTO_STOP" == 1 ]]; then
  [[ -n "${CONTAINER_ID:-}" && -n "${CONTAINER_API_KEY:-}" ]] \
    || { log "ABORT: AUTO_STOP=1 but CONTAINER_ID/CONTAINER_API_KEY are not set"; exit 2; }
  [[ -x "$VASTAI" ]] || { log "ABORT: AUTO_STOP=1 but the vastai CLI is missing (uv tool install vastai)"; exit 2; }
  "$VASTAI" start instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >runs/auto_stop_check.txt 2>&1 \
    || { log "ABORT: AUTO_STOP=1 but the Vast CLI test call failed (see runs/auto_stop_check.txt)"; exit 2; }
  log "AUTO_STOP armed: instance $CONTAINER_ID will be STOPPED (not destroyed) when this script ends"
fi
finish() {
  local code=$?
  stop_dmon
  if [[ "$AUTO_STOP" == 1 && "$INTERRUPTED" == 0 ]]; then
    log "AUTO_STOP: script ended (code $code); stopping instance $CONTAINER_ID in ${AUTO_STOP_DELAY:-60} s"
    sync; sleep "${AUTO_STOP_DELAY:-60}"
    "$VASTAI" stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >>runs/h4_3090.log 2>&1
  fi
}
trap 'INTERRUPTED=1; log "interrupted by hand: AUTO_STOP disabled"; exit 130' INT
trap finish EXIT

run_arm() {  # run_arm OUT_DIR "EXTRA_TRAIN_ARGS" [train.sh args...]
  local out="$1" extra="$2"; shift 2
  mkdir -p "$out"
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE >"$out/gpu_state_before.txt" 2>&1
  start_dmon "$out"
  OUT_DIR="$out" EXTRA_TRAIN_ARGS="$extra" bash scripts/train.sh "$@" >"$out/stdout.txt" 2>&1
  local code=$?
  stop_dmon
  log "EXIT $out code=$code status=$(cat "$out/status" 2>/dev/null)"
  return $code
}

# 1) Reference: unchanged recipe, linear cooldown, real target (target.pt at first crossing).
if [[ -f "$REF/final_l3_mix.pt" ]]; then
  log "reference already complete, skipping"
elif [[ -e "$REF/metrics.jsonl" ]]; then
  log "ABORT: $REF exists but is incomplete (interrupted?). Do not resume blindly: check it first."
  exit 1
else
  log "START reference (~11 h) -> $REF"
  run_arm "$REF" "" || { log "reference failed"; exit 1; }
fi
[[ -f "$REF/stage1_end.pt" ]] || { log "ABORT: $REF/stage1_end.pt missing"; exit 1; }

# 2) H4 branches: cooldown only, from the reference's stage1_end.pt (shape change allowed only here).
for shape in $SHAPES; do
  out="runs/h4_$shape"
  if [[ -f "$out/final_l3_mix.pt" ]]; then log "branch $shape already complete, skipping"; continue; fi
  if [[ -e "$out/metrics.jsonl" ]]; then log "SKIP: $out exists but is incomplete; check it by hand"; continue; fi
  log "START branch $shape (~3.5 h) -> $out"
  run_arm "$out" "--decay-shape $shape" --resume "$REF/stage1_end.pt" \
    || log "branch $shape failed"
done

# 3) Summary and log package (no checkpoints, no compile caches).
branches=(); for shape in $SHAPES; do [[ -f "runs/h4_$shape/metrics.jsonl" ]] && branches+=("runs/h4_$shape"); done
.venv/bin/python scripts/summarize_h4.py "$REF" "${branches[@]}" --out runs/h4_summary.md \
  >/dev/null 2>&1 || log "WARN: summary failed"
tar --exclude='*.pt' --exclude='compile_cache' -czf runs/h4_results.tar.gz \
  runs/h4_3090.log runs/h4_summary.md "$REF" "${branches[@]}" 2>/dev/null
log "DONE -> runs/h4_summary.md, runs/h4_results.tar.gz ($(du -h runs/h4_results.tar.gz | cut -f1))"
