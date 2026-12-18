#!/usr/bin/env python3
"""H2 (and part of H1) microbenchmark: compile cost vs steady-state speed of the real model.

Runs forward+backward of the unchanged MiniPLE (flash attention, Liger loss, bf16 autocast) on
synthetic tokens with the recipe's microbatch shape (20 x 2048), for ONE torch.compile mode per
process (fresh Inductor/Triton cache, i.e. a cold start like the reference):
  phase "sampled": sampled softmax with P candidates (stable phase; default P = 10,240)
  phase "full":    full-vocabulary loss (cooldown), which recompiles the loss shape
It reports the time until the first step of each phase finishes (compile + autotune included),
the median steady-state step time, tokens/s and peak memory. The optimizer is not included
(Muon is ~1% of compute); synthetic tokens have the same compute as real data.

    python scripts/bench_compile.py --mode max-autotune-no-cudagraphs
    for m in eager default max-autotune-no-cudagraphs max-autotune; do
      TORCHINDUCTOR_CACHE_DIR=$(mktemp -d) TRITON_CACHE_DIR=$(mktemp -d) \
        python scripts/bench_compile.py --mode $m --out runs/bench_compile.jsonl; done

A microbenchmark, not a Track C timing result.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", required=True,
                   help="eager | default | max-autotune-no-cudagraphs | max-autotune | reduce-overhead")
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--sampled-p", type=int, default=10240)
    p.add_argument("--steps", type=int, default=25, help="steps per phase (first ones are warm-up)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/bench_compile.jsonl"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t_process = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    cfg = MiniPLEConfig(max_seq_len=args.seq_len)
    cfg.attn_backend, cfg.loss_backend = "flash", "liger"
    raw = MiniPLE(cfg).to(device)
    model = raw if args.mode == "eager" else torch.compile(raw, mode=args.mode, dynamic=False)
    params = [p for p in raw.parameters() if p.requires_grad]

    b, t, v = args.micro_batch, args.seq_len, cfg.vocab_size
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    x = torch.randint(0, v, (b, t), generator=g).to(device)
    y = torch.randint(0, v, (b, t), generator=g).to(device)
    cand = torch.randperm(v, generator=g)[: args.sampled_p].to(device)
    tpos = torch.randint(0, args.sampled_p, (b, t), generator=g).to(device)

    def step(phase: str) -> float:
        for prm in params:
            prm.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if phase == "sampled":
                loss = model(x, y, sampled_candidates=cand, sampled_targets=tpos)
            else:
                loss = model(x, y)
        loss.backward()
        return float(loss.detach())

    result = {"event": "result", "mode": args.mode, "micro_batch": b, "seq_len": t,
              "sampled_p": args.sampled_p, "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__,
              "inductor_cache": os.environ.get("TORCHINDUCTOR_CACHE_DIR", "default")}
    try:
        for phase in ("sampled", "full"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            step(phase)
            torch.cuda.synchronize()
            first = time.perf_counter() - t0
            times = []
            for i in range(args.steps - 1):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                loss = step(phase)
                e.record()
                torch.cuda.synchronize()
                if i + 1 >= args.warmup:
                    times.append(s.elapsed_time(e))
            med = statistics.median(times)
            result[phase] = {
                "first_step_s": first, "median_ms": med, "min_ms": min(times), "max_ms": max(times),
                "tokens_per_s": b * t / (med / 1000), "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
                "loss": loss,
            }
            print(f"{args.mode:<28}{phase:<8} first step {first:7.1f} s | median {med:8.1f} ms "
                  f"(min {min(times):.1f}) | {b * t / (med / 1000):,.0f} tok/s fwd+bwd | "
                  f"peak {result[phase]['peak_alloc_gib']:.2f} GiB", flush=True)
    except Exception as exc:  # keep the other modes going; record why this one failed
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        print(f"{args.mode:<28}FAILED: {result['error'][:300]}", flush=True)
    result["process_s"] = time.perf_counter() - t_process
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result) + "\n")
    return 0 if "error" not in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
