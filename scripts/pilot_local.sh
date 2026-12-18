#!/usr/bin/env bash
# Local development mini-run (e.g. RTX 3070 Ti 8 GB under WSL2), identical for every team member.
# It is a smoke/relative check, NOT a Track C timing result: different GPU, micro-batch 2 x 40,
# phase timers add CUDA syncs, tiny reconstructed subset. See proposal/GUIDA_TEAM.md.
#
#   bash scripts/pilot_local.sh baseline                        # reference mini-run, no extra flags
#   bash scripts/pilot_local.sh h4_sqrt --decay-shape 1-sqrt    # same mini-run with one idea's flag(s)
#
# Compare: python scripts/compare_pilots.py runs/local_baseline runs/local_h4_sqrt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
name="${1:?usage: bash scripts/pilot_local.sh NAME [extra train.py flags...]}"
shift
[[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "NAME may contain only letters, digits, _ . -" >&2; exit 2; }

# Subset sized for the 163,840-token update: 400 stage-1 updates, mixture switch at 200, 40 cooldown.
# Do not change these per person: the comparisons only make sense on the same data and schedule.
export DATA_DIR="${DATA_DIR:-data/pilot_subset_3070ti}"
export STAGE1_TOKENS=65536000 MIX_START_TOKENS=32768000 DECAY_TOKENS=6553600
export OUT_DIR="runs/local_${name}"
# WSL appends the Windows PATH; a protected Windows directory makes Inductor's informational
# `nvcc --version` probe raise PermissionError instead of FileNotFoundError. Linux-only PATH.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -)"
export PATH
# 120 updates; a short profiler window (60:10 produced a ~1 GB trace on the 3070 Ti).
export PILOT_STEPS="${PILOT_STEPS:-120}" PROFILE_WINDOW="${PROFILE_WINDOW:-60:3}" PILOT_SAVE_INTERVAL=60
# Deliberately loose target so the first validation exercises target.pt (training continues).
export TARGET_LOSS=8
# Same 163,840 tokens/update as the recipe, split for 8 GB: 2 x 2048 x 40. Idea flags go last.
export EXTRA_TRAIN_ARGS="--micro-batch 2 --grad-accum 40 --eval-interval 50 $*"

mkdir -p "$OUT_DIR"
.venv/bin/python -m pip freeze >"$OUT_DIR/environment.txt" 2>/dev/null || true
printf 'name=%s\nflags=%s\n' "$name" "$*" >"$OUT_DIR/pilot_local.args"
echo "$(date -Is) local mini-run '$name' -> $OUT_DIR (extra flags: ${*:-none})"
bash scripts/profile.sh
code=$?
echo "$(date -Is) exit=$code status=$(cat "$OUT_DIR/status" 2>/dev/null)"
exit "$code"
