#!/usr/bin/env python3
"""Compare local mini-runs (scripts/pilot_local.sh) read from their metrics.jsonl files.

    python scripts/compare_pilots.py runs/local_baseline runs/local_h4_sqrt [...]

The first run is the reference. Everything printed comes straight from the logs; only runs made
on the same machine with the same pilot settings are comparable. Not a Track C timing result.
Standard library only.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def load(run: Path) -> dict:
    path = run / "metrics.jsonl"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    events: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            events.setdefault(record.get("event", "?"), []).append(record)
    train = events.get("train", [])
    # The first logged window contains compile/autotune warm-up; leave it out of throughput.
    steady = [r["tokens_per_second"] for r in train[1:] if r.get("tokens_per_second")]
    start = (events.get("start") or [{}])[0]
    env = (events.get("environment") or [{}])[0]
    target = (events.get("target_reached") or [None])[0]
    return {
        "name": run.name,
        "gpu": (env.get("gpu") or {}).get("name", "?"),
        "params": env.get("parameters"),
        # Launch -> first logged update: includes torch.compile / autotune (the cold start).
        "first_update_s": train[0].get("process_elapsed_s") if train else None,
        "tok_s_median": statistics.median(steady) if steady else None,
        "peak_alloc_gib": max((r.get("peak_allocated_gib") or 0) for r in train) if train else None,
        "train_loss": {r["step"]: r["loss"] for r in train},
        "val_loss": {r["step"]: r["loss"] for r in events.get("validation", [])},
        "target": target,
        "stopped": bool(events.get("stopped_early")),
        "steps": max((r["step"] for r in train), default=0),
        "args": start.get("args", {}),
    }


def fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip())
        return 2
    runs = [load(Path(a)) for a in argv]
    ref = runs[0]
    print(f"reference: {ref['name']}\n")
    header = f"{'run':<28}{'steps':>6}{'1st upd s':>10}{'tok/s med':>11}{'vs ref':>8}{'peak GiB':>9}{'params':>13}"
    print(header)
    print("-" * len(header))
    for r in runs:
        ratio = (r["tok_s_median"] / ref["tok_s_median"]
                 if r["tok_s_median"] and ref["tok_s_median"] else None)
        print(f"{r['name']:<28}{r['steps']:>6}{fmt(r['first_update_s'], '.1f'):>10}"
              f"{fmt(r['tok_s_median'], ',.0f'):>11}{fmt(ratio, '.3f'):>8}"
              f"{fmt(r['peak_alloc_gib'], '.2f'):>9}{fmt(r['params'], ','):>13}")
    gpus = {r["gpu"] for r in runs}
    if len(gpus) > 1:
        print(f"\nWARNING: different GPUs {sorted(gpus)}: throughput is not comparable.")

    print("\nvalidation CE (full vocabulary) by step")
    steps = sorted(set().union(*(r["val_loss"] for r in runs)))
    print(f"{'run':<28}" + "".join(f"{s:>10}" for s in steps))
    for r in runs:
        print(f"{r['name']:<28}" + "".join(f"{fmt(r['val_loss'].get(s), '.4f'):>10}" for s in steps))

    print("\ntrain loss, max |difference| from reference over common logged steps")
    for r in runs[1:]:
        common = sorted(set(r["train_loss"]) & set(ref["train_loss"]))
        if not common:
            print(f"  {r['name']}: no common steps")
            continue
        diffs = [abs(r["train_loss"][s] - ref["train_loss"][s]) for s in common]
        first = common[0]
        print(f"  {r['name']}: max {max(diffs):.4g} over {len(common)} steps "
              f"(step {first}: {r['train_loss'][first]:.4f} vs {ref['train_loss'][first]:.4f})")

    print("\nchanged train.py arguments vs reference")
    for r in runs[1:]:
        keys = sorted(set(r["args"]) | set(ref["args"]))
        diff = {k: (ref["args"].get(k), r["args"].get(k)) for k in keys
                if k not in {"out_dir"} and ref["args"].get(k) != r["args"].get(k)}
        print(f"  {r['name']}: {diff or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
