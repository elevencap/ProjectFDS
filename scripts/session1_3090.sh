#!/usr/bin/env bash
# First session on a rented RTX 3090 (Track C diagnosis, ~30-45 min of GPU after setup).
# Run from the repository root inside tmux, after scripts/install.sh and with the prepared
# corpus in data/ultrafineweb_3b (see proposal/VASTAI_3090.md):
#
#   bash scripts/session1_3090.sh            # full session
#   SKIP_PILOT=1 bash scripts/session1_3090.sh   # only checks + loss microbenchmark
#
# Produces runs/session1/ and runs/session1_results.tar.gz (logs only, no checkpoints).
# Pilot numbers are diagnostics, not a Track C timing result (phase timers add syncs).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=runs/session1
DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"
PY=.venv/bin/python
mkdir -p "$OUT"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }

log "STEP 1/6 hardware and software record"
{
  nvidia-smi
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE,MEMORY
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit,clocks.max.sm --format=csv
  echo "--- CPU / RAM / disk"; nproc; lscpu | grep -E "Model name|Socket|Thread|Core"; free -g; df -h .
  echo "--- software"; $PY -m pip freeze
} >"$OUT/env.txt" 2>&1
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
log "GPU: $gpu"
if [[ "$gpu" != *"RTX 3090"* || "$gpu" == *"3090 Ti"* ]]; then
  log "ABORT: Track C requires an RTX 3090 (not '$gpu')"; exit 2
fi
others="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
[[ -z "$others" ]] || { log "ABORT: other processes on the GPU: $others"; exit 2; }

log "STEP 2/6 frozen artifacts and unit tests"
python3 scripts/verify_artifacts.py --checkpoints none >"$OUT/verify_artifacts.txt" 2>&1 \
  || { log "ABORT: verify_artifacts failed"; exit 1; }
$PY -m unittest discover -s tests >"$OUT/unittests.txt" 2>&1 \
  || { log "ABORT: unit tests failed (see $OUT/unittests.txt)"; exit 1; }

log "STEP 3/6 prepared data check ($DATA_DIR)"
[[ -f "$DATA_DIR/metadata.json" ]] || { log "ABORT: $DATA_DIR/metadata.json missing"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY -u train.py --data-dir "$DATA_DIR" --validate-data-only \
  >"$OUT/validate_data.txt" 2>&1 || { log "ABORT: data validation failed"; exit 1; }
sha256sum "$DATA_DIR"/*.bin "$DATA_DIR/metadata.json" >"$OUT/data_sha256.txt"

log "STEP 4/6 H6 loss-backend microbenchmark at the 3090 shape (40,960 rows)"
$PY scripts/bench_loss.py --rows 40960 --reps 20 --warmup 5 \
  --backends liger compiled-chunked-2048 compiled-chunked-8192 \
  --out "$OUT/bench_loss.jsonl" >"$OUT/bench_loss.txt" 2>&1 || log "WARN: bench_loss failed"

if [[ -z "${SKIP_PILOT:-}" ]]; then
  log "STEP 5/6 profiling pilot: 300 updates of the unchanged recipe (H1/H2/H3/D1)"
  GPU_ID=0 DATA_DIR="$DATA_DIR" PILOT_STEPS=300 PROFILE_WINDOW=100:3 OUT_DIR="$OUT/pilot" \
    bash scripts/profile.sh >"$OUT/pilot_stdout.txt" 2>&1 || log "WARN: pilot exited non-zero"
  log "pilot status: $(cat "$OUT/pilot/status" 2>/dev/null)"
else
  log "STEP 5/6 skipped (SKIP_PILOT set)"
fi

log "STEP 6/6 pack results (no checkpoints, no raw trace)"
tar --exclude='*.pt' --exclude='compile_cache' --exclude='trace_steps_*.json' \
  -czf runs/session1_results.tar.gz -C runs session1
log "DONE -> runs/session1_results.tar.gz ($(du -h runs/session1_results.tar.gz | cut -f1))"
