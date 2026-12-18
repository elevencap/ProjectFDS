#!/usr/bin/env python3
"""Summarize the 3090 reference and its H4 cooldown branches from their metrics.jsonl files.

    python3 scripts/summarize_h4.py runs/ref_3090 runs/h4_1-sqrt runs/h4_1-square [--out FILE]

The first run is the reference (linear cooldown, uninterrupted). Everything printed comes from the
logs. Branch times are NOT Track C timing results (the primary timer needs one uninterrupted
process from launch); they only show where each shape crosses the target. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

TARGET = 3.0081611946225166


def load(run: Path) -> dict:
    events: dict[str, list[dict]] = {}
    for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            events.setdefault(rec.get("event", "?"), []).append(rec)
    start = (events.get("start") or [{}])[-1]
    args = start.get("args", {})
    vals = {r["step"]: r["loss"] for r in events.get("validation", [])}
    train = events.get("train", [])
    by_stage: dict[str, list[float]] = {}
    for r in train[1:]:  # first window holds compile/autotune warm-up
        if r.get("tokens_per_second"):
            by_stage.setdefault(r.get("stage", "?"), []).append(r["tokens_per_second"])
    target = (events.get("target_reached") or [None])[0]
    env = (events.get("environment") or [{}])[0]
    return {
        "name": run.name,
        "shape": args.get("decay_shape", "linear") + (
            f" from {args['decay_start_tokens']:,} tok" if args.get("decay_start_tokens") else "")
        + (f", cooldown β2 {args['cooldown_beta2']}" if args.get("cooldown_beta2") else ""),
        "resume": args.get("resume"), "vals": vals, "target": target,
        "tok_s": {k: statistics.median(v) for k, v in by_stage.items()},
        "peak_gib": max((r.get("peak_allocated_gib") or 0) for r in train) if train else None,
        "gpu": (env.get("gpu") or {}).get("name"), "first_val_step": min(vals) if vals else None,
        "complete": bool(events.get("checkpoint_saved")) and any(
            r.get("kind") == "final" for r in events.get("checkpoint_saved", [])),
    }


def fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def first_crossing(vals: dict[int, float]) -> tuple[int | None, float | None]:
    for step in sorted(vals):
        if vals[step] <= TARGET:
            return step, vals[step]
    return None, None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    runs = [load(r) for r in a.runs]
    ref = runs[0]
    lines = [f"# H4 on the RTX 3090: reference vs cooldown branches (target {TARGET})", ""]
    lines.append("| Run | Shape | GPU | First scheduled crossing (update, CE) | Final CE | Δ final vs ref | Peak GiB |")
    lines.append("|---|---|---|---|---:|---:|---:|")
    for r in runs:
        step, ce = first_crossing(r["vals"])
        last = max(r["vals"]) if r["vals"] else None
        final = r["vals"].get(last) if last else None
        ref_final = ref["vals"].get(max(ref["vals"])) if ref["vals"] else None
        delta = (final - ref_final) if (final is not None and ref_final is not None and r is not ref) else None
        cross = f"{step} ({ce:.6f})" if step else "not reached"
        lines.append(f"| {r['name']} | {r['shape']} | {r['gpu']} | {cross} | "
                     f"{fmt(final, '.6f')} | {fmt(delta, '+.6f')} | "
                     f"{fmt(r['peak_gib'], '.2f')} |")
    lines += ["", "## Validation CE during the cooldown (scheduled evaluations)", ""]
    cooldown_steps = sorted({s for r in runs for s in r["vals"]
                             if s >= min((x["first_val_step"] or 0) for x in runs[1:] or [ref])})
    lines.append("| Update | " + " | ".join(r["name"] for r in runs) + " |")
    lines.append("|---:|" + "---:|" * len(runs))
    for s in cooldown_steps:
        cells = []
        for r in runs:
            v = r["vals"].get(s)
            cells.append("-" if v is None else (f"**{v:.6f}**" if v <= TARGET else f"{v:.6f}"))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += ["", "## Throughput by stage (median tok/s, first window excluded)", ""]
    for r in runs:
        lines.append(f"- {r['name']}: " + ", ".join(f"{k} {v:,.0f}" for k, v in sorted(r["tok_s"].items())))
    t = ref["target"]
    lines += ["", "## Reference timers (Track C, from the reference only)", ""]
    if t:
        lines.append(f"- target reached at update {t['step']}: process {t['process_elapsed_s']:.1f} s, "
                     f"train loop {t['train_elapsed_s']:.1f} s, CE {t['loss']:.6f}")
    else:
        lines.append("- reference did not reach the target at a scheduled validation (report 'not reached')")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
