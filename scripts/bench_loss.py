#!/usr/bin/env python3
"""H6 microbenchmark: forward+backward of the existing linear+cross-entropy loss backends.

Uses the model's own code paths (Liger fused linear CE, MiniPLE._chunked_linear_cross_entropy),
under the training autocast (bf16), with the training shapes:
  rows = micro-batch x 2048 (40,960 on the 3090 recipe, 4,096 for the local 2 x 40 split)
  d = 640, vocabulary 32,768; sampled softmax P = 10,240 / 14,336, full vocabulary in cooldown.
The tied embedding is an FP32 parameter; the sampled weight is gathered and cast to bf16 exactly
as in MiniPLE.forward, so backward includes the scatter into the embedding.

    python scripts/bench_loss.py                       # default grid
    python scripts/bench_loss.py --rows 40960 --vocab 32768 --reps 30

Prints a table and writes JSON lines to --out. A microbenchmark, not a Track C timing result.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE  # noqa: E402

D_MODEL, FULL_VOCAB = 640, 32768


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rows", type=int, nargs="+", default=[4096, 40960])
    p.add_argument("--vocab", type=int, nargs="+", default=[10240, 14336, 32768],
                   help="P for sampled softmax; 32768 = full vocabulary")
    p.add_argument("--backends", nargs="+",
                   default=["liger", "chunked-2048", "chunked-8192",
                            "compiled-chunked-2048", "compiled-chunked-8192"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/bench_loss/results.jsonl"))
    return p.parse_args()


def make_loss_fn(name: str):
    if name == "liger":
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        liger = LigerFusedLinearCrossEntropyLoss()
        return lambda h, w, y: liger(w, h, y)
    compiled = name.startswith("compiled-")
    chunk = int(name.rsplit("-", 1)[1])

    def chunked(h, w, y):
        return MiniPLE._chunked_linear_cross_entropy(h, w, y, chunk)

    if compiled:
        # Same compile mode as the recipe; in training this path is traced inside the model.
        # Fresh Dynamo state per configuration: otherwise the shared code object hits the
        # recompile limit (8) and later shapes silently fall back to eager.
        torch._dynamo.reset()
        return torch.compile(chunked, mode="max-autotune-no-cudagraphs", dynamic=False)
    return chunked


def one_step(loss_fn, emb, hidden, targets, candidates):
    emb.grad = None
    hidden.grad = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if candidates is None:
            weight = emb
        else:
            weight = emb.index_select(0, candidates).to(torch.bfloat16)
        loss = loss_fn(hidden, weight, targets)
    loss.backward()
    return loss


def bench(name, rows, vocab, args, device):
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    emb = torch.nn.Parameter(torch.randn(FULL_VOCAB, D_MODEL, generator=g).mul_(0.02).to(device))
    hidden = (torch.randn(rows, D_MODEL, generator=g)).to(device, torch.bfloat16).requires_grad_()
    targets = torch.randint(0, vocab, (rows,), generator=g).to(device)
    candidates = None if vocab == FULL_VOCAB else torch.randperm(FULL_VOCAB, generator=g)[:vocab].to(device)
    loss_fn = make_loss_fn(name)

    t0 = time.perf_counter()
    for _ in range(args.warmup):  # includes torch.compile / autotune for compiled-*
        one_step(loss_fn, emb, hidden, targets, candidates)
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        loss = one_step(loss_fn, emb, hidden, targets, candidates)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return {
        "backend": name, "rows": rows, "vocab": vocab,
        "median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times),
        "warmup_s": warmup_s, "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
        "loss": float(loss.detach()),
        "grad_hidden": hidden.grad.detach().float().clone(), "grad_emb_norm": float(emb.grad.norm()),
    }


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    # Same numerics settings as train.py.
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = {"gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
           "torch": torch.__version__, "reps": args.reps, "warmup": args.warmup}
    print(json.dumps(env))
    with args.out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "env", **env}) + "\n")
        for rows in args.rows:
            for vocab in args.vocab:
                ref = None
                for name in args.backends:
                    try:
                        r = bench(name, rows, vocab, args, device)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        print(f"{name:<24}{rows:>7}{vocab:>7}  OOM")
                        fh.write(json.dumps({"event": "oom", "backend": name, "rows": rows, "vocab": vocab}) + "\n")
                        continue
                    gh = r.pop("grad_hidden")
                    if ref is None:
                        ref = (r["backend"], r["loss"], gh)
                    r["ref_backend"] = ref[0]
                    r["loss_diff_vs_ref"] = abs(r["loss"] - ref[1])
                    r["grad_hidden_maxdiff_vs_ref"] = float((gh - ref[2]).abs().max())
                    print(f"{name:<24}{rows:>7}{vocab:>7}  median {r['median_ms']:8.2f} ms"
                          f"  (min {r['min_ms']:.2f})  peak {r['peak_alloc_gib']:.2f} GiB"
                          f"  warmup {r['warmup_s']:.1f} s  |dloss| {r['loss_diff_vs_ref']:.2e}"
                          f"  |dgrad|max {r['grad_hidden_maxdiff_vs_ref']:.2e}")
                    fh.write(json.dumps({"event": "result", **r}) + "\n")
                    fh.flush()
                    del gh
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
