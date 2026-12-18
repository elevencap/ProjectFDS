#!/usr/bin/env bash
# RTX 3090, H8: longer LR cooldown. One branch from the reference's mix_start.pt (update 9,155,
# the data-mixture boundary) with the LR decaying linearly from there instead of from 12,817.
# Data mixture, full-softmax switch, tokens and data order are unchanged (~9,155 updates, ~5 h).
# Run from the repository root inside tmux, after scripts/h4_3090.sh produced runs/ref_3090:
#
#   bash scripts/h8_3090.sh
#   AUTO_STOP=1 bash scripts/h8_3090.sh     # Vast.ai: STOP (not destroy) the instance at the end
#   COOLDOWN_BETA2=0.999 AUTO_STOP=1 bash scripts/h8_3090.sh   # H8 + higher AdamW beta2 in the
#                                            # cooldown (Dremov et al. 2025)
#
# Decision rules are written in proposal/PROPOSAL.md before each run.
# Outputs: runs/<TAG>, runs/<TAG>_summary.md, runs/<TAG>_results.tar.gz (logs only), with
# TAG = h8_decay9155 or h8_decay9155_b2_<COOLDOWN_BETA2>.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"
REF=runs/ref_3090
DECAY_START_TOKENS="${DECAY_START_TOKENS:-1500000000}"   # = --mix-start-tokens -> update 9,155
COOLDOWN_BETA2="${COOLDOWN_BETA2:-}"                      # empty = recipe beta2 (0.95)
OUT="${OUT:-runs/h8_decay9155${COOLDOWN_BETA2:+_b2_$COOLDOWN_BETA2}}"
EXTRA="--decay-start-tokens $DECAY_START_TOKENS${COOLDOWN_BETA2:+ --cooldown-beta2 $COOLDOWN_BETA2}"
TAG="$(basename "$OUT")"
mkdir -p runs
log() { echo "$(date -Is) $*" | tee -a runs/h8_3090.log; }

gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ "$gpu" != *"RTX 3090"* || "$gpu" == *"3090 Ti"* ]]; then
  log "ABORT: Track C requires an RTX 3090 (found '$gpu')"; exit 2
fi
[[ -f "$DATA_DIR/metadata.json" ]] || { log "ABORT: $DATA_DIR not prepared"; exit 1; }
[[ -f "$REF/mix_start.pt" ]] || { log "ABORT: $REF/mix_start.pt missing (run scripts/h4_3090.sh first)"; exit 1; }
grep -q -- "--decay-start-tokens" train.py || { log "ABORT: this train.py has no --decay-start-tokens (upload the new one)"; exit 1; }
[[ -z "$COOLDOWN_BETA2" ]] || grep -q -- "--cooldown-beta2" train.py \
  || { log "ABORT: this train.py has no --cooldown-beta2 (upload the new one)"; exit 1; }
export TORCH_LOGS="${TORCH_LOGS:-graph_breaks,recompiles}"

start_dmon() { nvidia-smi dmon -i 0 -s pucm -o T >"$1/gpu_dmon.log" 2>&1 & DMON=$!; }
stop_dmon() { [[ -n "${DMON:-}" ]] && kill "$DMON" 2>/dev/null; DMON=""; }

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
    "$VASTAI" stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >>runs/h8_3090.log 2>&1
  fi
}
trap 'INTERRUPTED=1; log "interrupted by hand: AUTO_STOP disabled"; exit 130' INT
trap finish EXIT

if [[ -f "$OUT/final_l3_mix.pt" ]]; then
  log "branch already complete, skipping"
elif [[ -e "$OUT/metrics.jsonl" ]]; then
  log "ABORT: $OUT exists but is incomplete; check it by hand"; exit 1
else
  mkdir -p "$OUT"
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE >"$OUT/gpu_state_before.txt" 2>&1
  log "START H8 branch (~5 h): $EXTRA -> $OUT"
  start_dmon "$OUT"
  OUT_DIR="$OUT" EXTRA_TRAIN_ARGS="$EXTRA" \
    bash scripts/train.sh --resume "$REF/mix_start.pt" >"$OUT/stdout.txt" 2>&1
  code=$?
  stop_dmon
  log "EXIT $OUT code=$code status=$(cat "$OUT/status" 2>/dev/null)"
  # The latest/stage checkpoints of the branch are not needed for the decision; free the disk.
  rm -f "$OUT/latest.pt"
fi

# Compare with the plain H8 branch too, when it exists and this is a different run.
others=()
[[ "$OUT" != runs/h8_decay9155 && -f runs/h8_decay9155/metrics.jsonl ]] && others=(runs/h8_decay9155)
.venv/bin/python scripts/summarize_h4.py "$REF" "${others[@]}" "$OUT" --out "runs/${TAG}_summary.md" \
  >/dev/null 2>&1 || log "WARN: summary failed"
tar --exclude='*.pt' --exclude='compile_cache' -czf "runs/${TAG}_results.tar.gz" \
  runs/h8_3090.log "runs/${TAG}_summary.md" "$OUT" 2>/dev/null
log "DONE -> runs/${TAG}_summary.md, runs/${TAG}_results.tar.gz ($(du -h "runs/${TAG}_results.tar.gz" | cut -f1))"
