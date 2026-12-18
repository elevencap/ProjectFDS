#!/usr/bin/env python3
"""Compare validation curves of batch-ramp pilots against seed-replicated baselines, at equal tokens.

    python scripts/compare_ramp.py --baselines runs/local1h_baseline runs/local1h_s42_baseline \
        runs/local1h_s2024_baseline --arms runs/local1h_ramp_sqrt runs/local1h_ramp_constant

Validation points share token positions because the ramp keeps the scheduled-update grid.
"Token-equivalent" = the tokens at which the seed-1337 baseline (first --baselines entry) reaches
the arm's loss, by linear interpolation of its validation curve. This is an analysis aid for a
development pilot only, not an observed Track B crossing. Standard library only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def validations(run: Path) -> dict[int, float]:
    out = {}
    for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("event") == "validation":
                out[int(r["tokens"])] = float(r["loss"])
    return out


def token_equivalent(curve: dict[int, float], loss: float) -> float | None:
    """First token count where the (monotone-ish) reference curve falls to `loss`."""
    points = sorted(curve.items())
    if loss >= points[0][1]:
        return None
    for (t0, l0), (t1, l1) in zip(points, points[1:]):
        if l1 <= loss <= l0 and l0 != l1:
            return t0 + (l0 - loss) / (l0 - l1) * (t1 - t0)
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baselines", type=Path, nargs="+", required=True)
    p.add_argument("--arms", type=Path, nargs="+", required=True)
    args = p.parse_args()
    bases = [validations(b) for b in args.baselines]
    arms = {a.name: validations(a) for a in args.arms if (a / "metrics.jsonl").is_file()}
    ref = bases[0]
    tokens = sorted(set.intersection(*(set(b) for b in bases)))
    header = f"{'tokens (M)':>10} | {'base 1337':>9} | {'base min-max':>15}"
    for name in arms:
        header += f" | {name[-14:]:>14} {'Δ1337':>7} {'tok-eq':>7}"
    print(header)
    print("-" * len(header))
    for t in tokens:
        values = [b[t] for b in bases]
        row = f"{t / 1e6:10.1f} | {ref[t]:9.4f} | {min(values):7.4f}-{max(values):.4f}"
        for curve in arms.values():
            if t in curve:
                eq = token_equivalent(ref, curve[t])
                gain = f"{eq / t:6.2f}x" if eq else "    n/a"
                row += f" | {curve[t]:14.4f} {curve[t] - ref[t]:+7.4f} {gain:>7}"
            else:
                row += f" | {'':14} {'':7} {'':7}"
        print(row)
    final = tokens[-1]
    spread = max(b[final] for b in bases) - min(b[final] for b in bases)
    print(f"\nfinal CE: baselines {', '.join(f'{b[final]:.4f}' for b in bases)} (spread {spread:.4f})")
    for name, curve in arms.items():
        if final in curve:
            print(f"final CE: {name} {curve[final]:.4f} ({curve[final] - ref[final]:+.4f} vs seed 1337)")
    print("tok-eq: baseline tokens needed for the arm's loss / tokens the arm used (>1 = arm ahead; "
          "meaningful in the stable phase only, not across the cooldown)")


if __name__ == "__main__":
    main()
