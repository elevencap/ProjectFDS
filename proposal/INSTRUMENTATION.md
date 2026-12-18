# Track C instrumentation (changes to the handout code)

Added 2026-11-23. Applies **identically** to the matched reference and to every candidate, so it is part of the measurement, not of the candidate change. It does not change the model, data order, loss, optimizer or schedule. On a tiny CPU run, per-update losses were bit-identical with and without these options.

## What changed

| File | Change |
|---|---|
| `train.py` | Monotonic process timer started before the heavy imports; `process_elapsed_s` added to every `metrics.jsonl` record. |
| `train.py` | Secondary timer: `train_loop_start` event immediately before the first update (`setup_seconds`). `train_elapsed_s` added to train, validation, checkpoint and target events. |
| `train.py` | `--target-loss X`: at the first **scheduled** validation with CE ≤ X, save `target.pt`, synchronize, then log `target_reached`. That event carries the step, tokens and loss, the preceding validation, the save time, both timers and the run-wide peak allocated/reserved VRAM. Later crossings are ignored. On resume, an existing `target.pt` is never overwritten. |
| `train.py` | `--stop-at-target`: exit right after `target.pt` (no final checkpoint). Optional. |
| `train.py` | `environment` event (read-only): GPU name/UUID/capability; `nvidia-smi` UUID, driver, power limit, max clocks, persistence, temperature, compute mode; Python, PyTorch/CUDA/cuDNN; flash-attn, liger-kernel and triton versions; thread settings; compile flags; cache directories and state; git revision and dirty files. |
| `train.py` | `eval_seconds` on each validation. `checkpoint_saved` events with `save_seconds` for `mix_start`, `stage1_end`, `latest` and `final`. Window peak memory on each train event. |
| `train.py` | Pilot-only options: `--stop-after-steps N` (bounded pilot), `--phase-timing` (synchronized per-phase seconds: `data`, `candidates_cpu`, `candidates_h2d`, `forward`, `backward`, `grad_clip`, `optimizer`, `validation`, `checkpoint`), `--profile-steps START:COUNT` (torch.profiler Chrome trace + kernel table in `OUT_DIR/profile/`). |
| `scripts/train.sh` | `TARGET_LOSS` (default `3.0081611946225166`; `TARGET_LOSS=` disables it). `EXTRA_TRAIN_ARGS`, appended before `--resume`; later flags win in argparse. `COMPILE_CACHE=fresh` (default): per-run `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR` inside `OUT_DIR/compile_cache`, so every fresh run is **cold-cache by construction**; a resume reuses that run's own cache (logged as `warm_own_run_cache`). `MINIPLE_LAUNCH_UNIX`: wall-clock launcher start. |
| `scripts/profile.sh` | New bounded profiling pilot: the unchanged recipe plus `--stop-after-steps` (default 300), `--phase-timing`, a profiler window (default `100:10`), `--save-interval 200`, `TORCH_LOGS=graph_breaks,recompiles` and a read-only `nvidia-smi dmon` log. |
| `tests/test_track_c_instrumentation.py` | CPU tests for the target rule, timers, phase timer, environment record, flag defaults, and launcher forwarding (target, extra args, cold cache, pilot bounds). |

## Timer definitions used in the report

- **Primary:** `process_elapsed_s` of the `target_reached` event. It is measured from the first statement of `train.py` to the completed qualifying validation plus saved `target.pt`, with CUDA synchronized. It includes imports, CUDA/model/optimizer/loader setup, compilation/autotuning, updates, data waits, all scheduled validations and all checkpoint writes before the target.
  - Not included, and equal for both runs: Python interpreter start-up (milliseconds), and the launcher's preceding CPU data validation and GPU wait. The gap can be computed from `MINIPLE_LAUNCH_UNIX` against `process_start_unix` in the `environment` event, and is reported separately. Offline data preparation is also excluded and reported separately.
- **Secondary:** `train_elapsed_s` of the same event, from immediately before the first update.
- The historical reference has neither timer (only `time_unix`). Use it as context, never as the comparison: the matched reference must be rerun with this code.

## Commands

```bash
# Matched reference (cold cache, target checkpoint on by default)
GPU_ID=0 OUT_DIR=runs/ref_trackc_s1337 bash scripts/train.sh

# Bounded profiling pilot of the reference recipe (not a timing result)
GPU_ID=0 OUT_DIR=runs/pilot_profile_l2 bash scripts/profile.sh
# Later stages: resume a branch checkpoint of the reference into a new pilot directory
GPU_ID=0 OUT_DIR=runs/pilot_profile_cooldown bash scripts/profile.sh --resume runs/ref_trackc_s1337/stage1_end.pt

# Extract timers
grep '"target_reached"' runs/ref_trackc_s1337/metrics.jsonl
```

Open `OUT_DIR/profile/*.json` in https://ui.perfetto.dev. Graph breaks and recompiles are in `train.log`.

## Caveats

- `--phase-timing` adds CUDA synchronizations and removes CPU/GPU overlap. Its totals show *where* time goes, not the real throughput. Inside the profiler window the synchronizations are switched off, so the trace shows the real overlap.
- The full training loop was exercised only on CPU (tiny synthetic data, metadata checks patched). The first GPU pilot is the real test of the CUDA paths (profiler CUDA activity, `nvidia-smi` queries).
