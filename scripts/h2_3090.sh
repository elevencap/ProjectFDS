#!/usr/bin/env bash
# H2 on the RTX 3090 without training data: compile cost vs steady-state speed of the real model,
# one cold process (fresh Inductor/Triton caches) per torch.compile mode. ~10-20 min.
#   bash scripts/h2_3090.sh
#   MODES="default max-autotune-no-cudagraphs" bash scripts/h2_3090.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODES="${MODES:-eager default max-autotune-no-cudagraphs max-autotune}"
OUT=runs/h2_3090
mkdir -p "$OUT"
for m in $MODES; do
  cache="$OUT/cache_$m"; rm -rf "$cache"; mkdir -p "$cache"
  echo "$(date -Is) START $m"
  TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" \
    .venv/bin/python scripts/bench_compile.py --mode "$m" --out "$OUT/results.jsonl" \
    >"$OUT/$m.log" 2>&1
  echo "$(date -Is) EXIT $m code=$?"; grep -E "first step|FAILED" "$OUT/$m.log"
  rm -rf "$cache"
done
echo "--- summary"
.venv/bin/python - "$OUT/results.jsonl" <<'EOF'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "error" in r:
        print(f"{r['mode']:<28} FAILED: {r['error'][:120]}"); continue
    s, f = r["sampled"], r["full"]
    print(f"{r['mode']:<28} sampled {s['median_ms']:7.1f} ms ({s['tokens_per_s']:,.0f} tok/s, first {s['first_step_s']:.0f} s) | "
          f"full {f['median_ms']:7.1f} ms ({f['tokens_per_s']:,.0f} tok/s, first {f['first_step_s']:.0f} s) | process {r['process_s']:.0f} s")
EOF
