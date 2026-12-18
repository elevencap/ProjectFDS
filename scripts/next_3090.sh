#!/usr/bin/env bash
# RTX 3090, Track C, 2026-12-10: two runs FROM SCRATCH, one after the other (~18.5 h in total).
# Each changes ONE factor on top of the replicated combo (H8 + cooldown beta2 0.999 + H15 + H16;
# target crossed at update 17,000 with seed 1337 and at 16,750 with seed 42). Seed 1337 for both.
#
#   H18  shorter token budget: total 16,000 updates (2,621,440,000 tokens) instead of 18,310.
#        Only --decay-tokens changes (521,502,720 = 3,183 updates of the 50/25/25 cooldown mix
#        instead of 5,493). The stable stage, the mix boundary (9,155), the LR cooldown start
#        (9,155) and the full-softmax boundary (12,817) are unchanged; the linear LR cooldown
#        reaches zero at 16,000 instead of 18,310.
#   H10  batch-size warmup (Merrill et al. 2025, arXiv:2505.23971) at the full budget:
#        --batch-ramp 220000000:4,655000000:2 --batch-ramp-lr constant (local pilots: -0.112
#        +/- 0.003 over two seeds at 840 updates).
#
# Run from the repository root inside tmux (tmux new -s next 'bash scripts/next_3090.sh'):
#   AUTO_STOP=1 AUTO_STOP_DELAY=1800 bash scripts/next_3090.sh
# AUTO_STOP only STOPS the instance (never destroys) when the script ends. Unlike combo_3090.sh it
# does NOT call "vastai start instance" as a test: on 2026-12-09 that call restarted the container
# twice (proposal/DIARIO.md). Decision rules: proposal/DIARIO.md 2026-12-10, written before launch.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"
COMBO="--decay-start-tokens 1500000000 --cooldown-beta2 0.999 --value-residual --normuon"
LOG=runs/next_3090.log
mkdir -p runs
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ "$gpu" != *"RTX 3090"* || "$gpu" == *"3090 Ti"* ]]; then
  log "ABORT: Track C requires an RTX 3090 (found '$gpu')"; exit 2
fi
[[ -f "$DATA_DIR/metadata.json" ]] || { log "ABORT: $DATA_DIR not prepared"; exit 1; }
for flag in --decay-start-tokens --cooldown-beta2 --value-residual --normuon --batch-ramp; do
  grep -q -- "$flag" train.py || { log "ABORT: this train.py has no $flag"; exit 1; }
done
busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
[[ "$busy" == 0 ]] || { log "ABORT: $busy process(es) already on the GPU"; exit 1; }
export TORCH_LOGS="${TORCH_LOGS:-graph_breaks,recompiles}"

AUTO_STOP="${AUTO_STOP:-0}"
VASTAI="$(command -v vastai || echo "$HOME/.local/bin/vastai")"
INTERRUPTED=0
if [[ "$AUTO_STOP" == 1 ]]; then
  [[ -n "${CONTAINER_ID:-}" && -n "${CONTAINER_API_KEY:-}" ]] \
    || { log "ABORT: AUTO_STOP=1 but CONTAINER_ID/CONTAINER_API_KEY are not set"; exit 2; }
  [[ -x "$VASTAI" ]] || { log "ABORT: AUTO_STOP=1 but the vastai CLI is missing"; exit 2; }
  log "AUTO_STOP armed (no test call): instance $CONTAINER_ID will be STOPPED (not destroyed) at the end"
fi
start_dmon() { nvidia-smi dmon -i 0 -s pucm -o T >"$1/gpu_dmon.log" 2>&1 & DMON=$!; }
stop_dmon() { [[ -n "${DMON:-}" ]] && kill "$DMON" 2>/dev/null; DMON=""; }
finish() {
  local code=$?
  stop_dmon
  if [[ "$AUTO_STOP" == 1 && "$INTERRUPTED" == 0 ]]; then
    log "AUTO_STOP: script ended (code $code); stopping instance $CONTAINER_ID in ${AUTO_STOP_DELAY:-60} s"
    sync; sleep "${AUTO_STOP_DELAY:-60}"
    "$VASTAI" stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >>"$LOG" 2>&1
  fi
}
trap 'INTERRUPTED=1; log "interrupted by hand: AUTO_STOP disabled"; exit 130' INT
trap finish EXIT

run() {  # run OUT DESCRIPTION EXTRA [ENV...]
  local out=$1 desc=$2 extra=$3; shift 3
  local tag; tag="$(basename "$out")"
  if [[ -f "$out/final_l3_mix.pt" ]]; then log "$out already complete, skipping"; return 0; fi
  if [[ -e "$out/metrics.jsonl" ]]; then log "SKIP: $out exists but is incomplete; check it by hand"; return 1; fi
  mkdir -p "$out"
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE >"$out/gpu_state_before.txt" 2>&1
  log "START $desc: $extra $* -> $out"
  start_dmon "$out"
  env "$@" OUT_DIR="$out" EXTRA_TRAIN_ARGS="$extra" bash scripts/train.sh >"$out/stdout.txt" 2>&1
  local code=$?
  stop_dmon
  log "EXIT $out code=$code status=$(cat "$out/status" 2>/dev/null)"
  .venv/bin/python scripts/summarize_h4.py runs/ref_3090 runs/combo_h8b2_h15_h16 \
    runs/combo_h8b2_h15_h16_seed42 "$out" --out "runs/${tag}_summary.md" >/dev/null 2>&1 \
    || log "WARN: summary failed for $out"
  tar --exclude='*.pt' --exclude='compile_cache' -czf "runs/${tag}_results.tar.gz" \
    "$LOG" "runs/${tag}_summary.md" "$out" 2>/dev/null
  log "DONE $out -> runs/${tag}_results.tar.gz ($(du -h "runs/${tag}_results.tar.gz" | cut -f1))"
}

# H18: same stage-1 and mix boundary, shorter cooldown data stage (train.sh reads DECAY_TOKENS).
run runs/h18_combo_T16000 "H18 combo, total 16,000 updates (~8.9 h)" "$COMBO" DECAY_TOKENS=521502720
# H10: combo + batch-size warmup at the full budget.
run runs/h10_combo_ramp "H10 combo + batch ramp (~10.2 h)" \
  "$COMBO --batch-ramp 220000000:4,655000000:2 --batch-ramp-lr constant"
log "ALL DONE"
