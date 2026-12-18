#!/usr/bin/env bash
# H1 end-to-end A/B on the RTX 3090: the unchanged recipe (max-autotune-no-cudagraphs) vs the same
# recipe with CUDA graphs (--compile-mode max-autotune). Real data, optimizer, accumulation; no
# phase timers or profiler (they add syncs that would hide a CUDA-graph gain). Each arm: cold
# compile cache, STEPS updates of the stable phase. ~15 min per arm. Alternates the order
# (A B B A by default) so drift in clocks/temperature does not favour one arm.
#   bash scripts/h1_cudagraphs_3090.sh
#   STEPS=400 ORDER="A B" bash scripts/h1_cudagraphs_3090.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DATA_DIR="${DATA_DIR:-data/ultrafineweb_3b}"
STEPS="${STEPS:-300}"
ORDER="${ORDER:-A B B A}"
OUT=runs/h1_cudagraphs
mkdir -p "$OUT"
export TARGET_LOSS=  TORCH_LOGS="${TORCH_LOGS:-graph_breaks,recompiles}"
i=0
for arm in $ORDER; do
  i=$((i + 1))
  if [[ $arm == A ]]; then mode=max-autotune-no-cudagraphs; else mode=max-autotune; fi
  d="$OUT/${i}_${arm}_${mode}"
  echo "$(date -Is) START $d"
  nvidia-smi dmon -i 0 -s pucm -o T >"$d.gpu_dmon.log" 2>&1 & mon=$!
  OUT_DIR="$d" EXTRA_TRAIN_ARGS="--stop-after-steps $STEPS --save-interval 100000 --eval-interval 100000 --compile-mode $mode" \
    bash scripts/train.sh >"$d.stdout.txt" 2>&1
  code=$?; kill $mon 2>/dev/null
  echo "$(date -Is) EXIT $d code=$code status=$(cat "$d/status" 2>/dev/null)"
done
echo "--- summary (median tok/s over logged windows after the first; train loss at common steps)"
.venv/bin/python - "$OUT" <<'EOF'
import json, statistics, sys
from pathlib import Path
runs = sorted(p for p in Path(sys.argv[1]).iterdir() if p.is_dir())
loss = {}
for r in runs:
    mf = r / "metrics.jsonl"
    ev = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()] if mf.exists() else []
    tr = [e for e in ev if e.get("event") == "train"]
    tok = [e["tokens_per_second"] for e in tr[1:] if e.get("tokens_per_second")]
    if not tok:
        print(f"{r.name:<42} FAILED or too short (no train windows); see {r.name}.stdout.txt")
        continue
    first = tr[0]["process_elapsed_s"] if tr else float("nan")
    loss[r.name] = {e["step"]: e["loss"] for e in tr}
    print(f"{r.name:<42} first update at {first:6.1f} s | median {statistics.median(tok):,.0f} tok/s | "
          f"peak {max(e.get('peak_allocated_gib', 0) for e in tr):.2f} GiB | steps {tr[-1]['step'] if tr else 0}")
names = list(loss)
if len(names) > 1:
    common = sorted(set.intersection(*(set(v) for v in loss.values())))
    ref = names[0]
    for n in names[1:]:
        print(f"max |train loss diff| {n} vs {ref}: {max(abs(loss[n][s] - loss[ref][s]) for s in common):.2e} over {len(common)} steps")
EOF
grep -h -i "skipping cudagraphs\|cudagraph" "$OUT"/*B_max-autotune*.stdout.txt 2>/dev/null | sort | uniq -c | head -20
tar -czf runs/h1_cudagraphs_results.tar.gz --exclude='*.pt' --exclude='compile_cache' "$OUT"
echo "DONE -> runs/h1_cudagraphs_results.tar.gz"
