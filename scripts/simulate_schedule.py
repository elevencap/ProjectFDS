"""CPU-only LR-schedule simulator from convex theory (Schaipp et al., arXiv:2501.18965v2).

Uses the last-iterate SGD bound of Thm. 3.1 / Eqs. (7)-(8), with constant gradient norm G:

    Omega_T = D^2 / (2 gamma S_T) + gamma G^2 * T2(eta),   S_T = sum_t eta_t,
    T2 = (1/(2 S_T)) sum_t eta_t^2
         + 1/2 sum_{k<T} [eta_k / sum_{t>k} eta_t] (1 / sum_{t>=k} eta_t) sum_{t>=k} eta_t^2

D, gamma and G are unknown, so validation CE is modelled as  c0 + c1 * f1 + c2 * f2  with
f1 = 1/(2 S_T), f2 = T2 and c >= 0, fitted on ONE run (the reference) and then used to
PREDICT other schedules. Convex SGD theory vs. our Muon + AdamW run with data-mixture switches:
the fit is a heuristic to rank schedules, never a measured result.

    python scripts/simulate_schedule.py --fit runs/3090_h4/ref_3090/metrics.jsonl \
        --check 1-sqrt=runs/3090_h4/h4_1-sqrt/metrics.jsonl --check 1-square=...
"""
import argparse
import json
import math

import numpy as np

TOTAL, STAGE1, WARMUP = 18310, 12817, 62


def schedule(shape="linear", total=TOTAL, decay_start=STAGE1, warmup=WARMUP, start=1.0):
    """LR factor per update (index 0 = first update), same formulas as train.wsd_lr."""
    lr = np.ones(total)
    lr[:warmup] = (np.arange(warmup) + 1) / warmup
    n = total - decay_start
    frac = np.minimum(1.0, np.arange(n) / max(1, n - 1))
    f = {"linear": 1 - frac, "1-sqrt": 1 - np.sqrt(frac), "1-square": 1 - frac ** 2,
         "linear-0.7": 0.7 * (1 - frac)}[shape]
    lr[decay_start:] = start * f
    return lr


def features(eta, steps):
    """(f1, f2) of the bound after `steps` updates, for each requested step."""
    out = []
    for s in steps:
        e = eta[:s]
        e = e[: np.max(np.nonzero(e)) + 1]  # trailing zero-LR updates do not move SGD
        S = e.sum()
        r0 = np.cumsum(e[::-1])[::-1]          # sum_{t>=k}
        q = np.cumsum((e ** 2)[::-1])[::-1]    # sum_{t>=k} eta^2
        r1 = r0[1:]                             # sum_{t>k}, k = 0..T-2
        t2 = (e ** 2).sum() / (2 * S) + 0.5 * np.sum(e[:-1] / r1 * q[:-1] / r0[:-1])
        out.append((1 / (2 * S), t2))
    return np.array(out)


def validation(path):
    pts = {}
    for line in open(path, encoding="utf-8"):
        e = json.loads(line)
        if e.get("event") == "validation":
            pts[int(e["step"])] = float(e["loss"])
    return pts


def fit(steps, loss, eta):
    X = np.column_stack([np.ones(len(steps)), features(eta, steps)])
    best = None
    for active in ([0, 1, 2], [0, 1], [0, 2]):  # tiny non-negative least squares
        c, *_ = np.linalg.lstsq(X[:, active], loss, rcond=None)
        if np.all(c[1:] >= 0):
            full = np.zeros(3); full[active] = c
            err = np.sum((X @ full - loss) ** 2)
            if best is None or err < best[1]:
                best = (full, err)
    return best[0]


def predict(c, eta, steps):
    return np.column_stack([np.ones(len(steps)), features(eta, steps)]) @ c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", required=True, help="reference metrics.jsonl (linear schedule)")
    ap.add_argument("--fit-from", type=int, default=STAGE1, help="first update used in the fit")
    ap.add_argument("--check", action="append", default=[], help="SHAPE=metrics.jsonl to predict")
    ap.add_argument("--whatif", action="append", default=[],
                    help="SHAPE:DECAY_START[:TOTAL] schedule to predict (no measurement)")
    ap.add_argument("--target", type=float, default=3.0081611946225166)
    a = ap.parse_args()

    ref = validation(a.fit)
    steps = sorted(s for s in ref if s >= a.fit_from)
    eta_ref = schedule()
    c = fit(steps, np.array([ref[s] for s in steps]), eta_ref)
    resid = predict(c, eta_ref, steps) - np.array([ref[s] for s in steps])
    print(f"fit on reference, updates {steps[0]}-{steps[-1]} ({len(steps)} points): "
          f"c = {c.round(6).tolist()}, RMSE {math.sqrt(np.mean(resid ** 2)):.4f}")
    ref_final = predict(c, eta_ref, [TOTAL])[0]
    print(f"reference final: measured {ref[TOTAL]:.4f}, model {ref_final:.4f}")

    for item in a.check:
        shape, path = item.split("=", 1)
        meas = validation(path)
        st = sorted(s for s in meas if s > STAGE1 and s in ref)
        eta = schedule(shape)
        pred = predict(c, eta, st)
        m = np.array([meas[s] for s in st]); r = np.array([ref[s] for s in st])
        pr = predict(c, eta_ref, st)
        print(f"\n{shape}: delta vs reference (branch - ref), measured | predicted")
        for s, dm, dp in zip(st, m - r, pred - pr):
            if s % 1000 == 0 or s == TOTAL:
                print(f"  {s:6d}  {dm:+.4f} | {dp:+.4f}")

    # What-if: model delta vs the reference model, added to the MEASURED reference curve, then
    # the first scheduled validation (every 250 updates + final) at or below the target.
    grid = sorted(s for s in ref if s >= 1000)
    for item in a.whatif:
        parts = item.split(":")
        shape, start = parts[0], int(parts[1])
        total = int(parts[2]) if len(parts) > 2 else TOTAL
        eta = schedule(shape, total=total, decay_start=start)
        st = [s for s in grid if s < total] + [total]
        st = [s for s in st if s in ref]
        curve = np.array([ref[s] for s in st]) + predict(c, eta, st) - predict(c, eta_ref, st)
        hit = next((s for s, v in zip(st, curve) if v <= a.target), None)
        where = f"crosses at update {hit} ({hit / TOTAL:.1%} of the tokens)" if hit else "not reached"
        print(f"what-if {shape} cooldown {start}->{total} ({(total - start) / total:.0%} of run): "
              f"final {curve[-1]:.4f} ({curve[-1] - ref[TOTAL]:+.4f} vs ref); {where}")


if __name__ == "__main__":
    main()
