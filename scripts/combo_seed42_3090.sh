#!/usr/bin/env bash
# RTX 3090, Track C: SEED-42 REPLICA of scripts/combo_3090.sh (seed 1337 crossed the target at
# update 17,000 on 2026-12-09). Identical recipe and flags except --seed 42, which changes both the
# weight initialization and the data-loader sampling order (train.py seeds MemmapTokenLoader with
# args.seed + offset). One uninterrupted run FROM SCRATCH (~10.1 h):
#   H8   LR cooldown from the data-mixture boundary  --decay-start-tokens 1500000000
#   β2   AdamW beta2 0.999 in the cooldown           --cooldown-beta2 0.999
#   H15  value residual learning (+34 params)        --value-residual
#   H16  NorMuon per-neuron normalization            --normuon
# H15 changes the architecture and H16 the optimizer state, so neither can be switched on in a
# branch: this is a fresh run with the recipe's data order, mixture boundaries and token budget.
# Run from the repository root inside tmux:
#
#   AUTO_STOP=1 AUTO_STOP_DELAY=1800 bash scripts/combo_seed42_3090.sh
#
# Decision rule (proposal/DIARIO.md 2026-12-09, written before the run). Outputs:
# runs/combo_h8b2_h15_h16_seed42, its _summary.md and _results.tar.gz (logs only).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"
REF=runs/ref_3090
OUT="${OUT:-runs/combo_h8b2_h15_h16_seed42}"
EXTRA="--decay-start-tokens 1500000000 --cooldown-beta2 0.999 --value-residual --normuon --seed 42"
TAG="$(basename "$OUT")"
mkdir -p runs
log() { echo "$(date -Is) $*" | tee -a runs/combo_seed42_3090.log; }

gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ "$gpu" != *"RTX 3090"* || "$gpu" == *"3090 Ti"* ]]; then
  log "ABORT: Track C requires an RTX 3090 (found '$gpu')"; exit 2
fi
[[ -f "$DATA_DIR/metadata.json" ]] || { log "ABORT: $DATA_DIR not prepared"; exit 1; }
for flag in --decay-start-tokens --cooldown-beta2 --value-residual --normuon; do
  grep -q -- "$flag" train.py || { log "ABORT: this train.py has no $flag (upload the new one)"; exit 1; }
done
grep -q "neuron_second_moment" muon.py || { log "ABORT: this muon.py has no NorMuon (upload the new one)"; exit 1; }
grep -q "value_residual" model.py || { log "ABORT: this model.py has no value residual (upload the new one)"; exit 1; }
busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
[[ "$busy" == 0 ]] || { log "ABORT: $busy process(es) already on the GPU"; exit 1; }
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
    "$VASTAI" stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >>runs/combo_seed42_3090.log 2>&1
  fi
}
trap 'INTERRUPTED=1; log "interrupted by hand: AUTO_STOP disabled"; exit 130' INT
trap finish EXIT

if [[ -f "$OUT/final_l3_mix.pt" ]]; then
  log "combo run already complete, skipping"
elif [[ -e "$OUT/metrics.jsonl" ]]; then
  # An interrupted Track C run is not resumed: its timer would no longer be one process.
  log "ABORT: $OUT exists but is incomplete; check it by hand"; exit 1
else
  mkdir -p "$OUT"
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE >"$OUT/gpu_state_before.txt" 2>&1
  log "START combo seed-42 replica from scratch (~10.1 h): $EXTRA -> $OUT"
  start_dmon "$OUT"
  OUT_DIR="$OUT" EXTRA_TRAIN_ARGS="$EXTRA" bash scripts/train.sh >"$OUT/stdout.txt" 2>&1
  code=$?
  stop_dmon
  log "EXIT $OUT code=$code status=$(cat "$OUT/status" 2>/dev/null)"
  seed="$(head -1 "$OUT/metrics.jsonl" | .venv/bin/python -c 'import json,sys; print(json.loads(sys.stdin.readline())["args"]["seed"])' 2>/dev/null)"
  [[ "$seed" == 42 ]] && log "seed check OK (42)" || log "WARN: metrics.jsonl start args report seed='$seed', expected 42"
fi

# Compare with the reference and the H8+beta2 branch when they are on this disk.
others=()
for run in runs/h8_decay9155 runs/h8_decay9155_b2_0.999 runs/combo_h8b2_h15_h16; do
  [[ -f "$run/metrics.jsonl" ]] && others+=("$run")
done
.venv/bin/python scripts/summarize_h4.py "$REF" "${others[@]}" "$OUT" --out "runs/${TAG}_summary.md" \
  >/dev/null 2>&1 || log "WARN: summary failed"
tar --exclude='*.pt' --exclude='compile_cache' -czf "runs/${TAG}_results.tar.gz" \
  runs/combo_seed42_3090.log "runs/${TAG}_summary.md" "$OUT" 2>/dev/null
log "DONE -> runs/${TAG}_summary.md, runs/${TAG}_results.tar.gz ($(du -h "runs/${TAG}_results.tar.gz" | cut -f1))"
