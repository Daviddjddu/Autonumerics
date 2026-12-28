"""Check which equation the candidates of the high-frequency Helmholtz pilot actually solved. No API calls.

Problem (outside the 12-problem panel): -Lap u - 900 u = 0 on 0.5 < r < 1 with u = g_a cos(3 theta) on r = 0.5 and
u = g_b cos(3 theta) on r = 1. Every executed output is compared on the annulus with the exact solution of
  the stated equation      (k = 30):  u = [A J_3(kr) + B Y_3(kr)] cos(3 theta)
  the sign-flipped equation -Lap u + 900 u = 0 (modified Helmholtz):  u = [C I_3(kr) + D K_3(kr)] cos(3 theta)
Coarse pre-check outputs of the multi-agent system are excluded; only target-grid outputs and samples count.

Writes tables/helmholtz_pilot_check.csv and tables/helmholtz_pilot_check_summary.json.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import iv, jv, kv, yv

WORK = Path(__file__).resolve().parent
PROBLEM = "helmholtz_2d_annulus_high_frequency"
A, B, N, K = 0.5, 1.0, 3, 30.0
G_A, G_B = -0.19401825782012266, 0.129211228759725
TOL = 0.1


def coefficients(first, second):
    matrix = np.array([[first(N, K * A), second(N, K * A)], [first(N, K * B), second(N, K * B)]])
    return np.linalg.solve(matrix, [G_A, G_B])


HELMHOLTZ, MODIFIED = coefficients(jv, yv), coefficients(iv, kv)


def errors(path):
    data = np.load(path)
    u = np.squeeze(data["u"])
    x, y = data["coord_x"], data["coord_y"]
    best = None
    for X, Y in (np.meshgrid(x, y, indexing="ij"), np.meshgrid(x, y, indexing="xy")):
        if X.shape != u.shape:
            continue
        r, theta = np.hypot(X, Y), np.arctan2(Y, X)
        mask = (r > A + 0.02) & (r < B - 0.02) & np.isfinite(u)
        exact = (HELMHOLTZ[0] * jv(N, K * r) + HELMHOLTZ[1] * yv(N, K * r)) * np.cos(N * theta)
        flipped = (MODIFIED[0] * iv(N, K * r) + MODIFIED[1] * kv(N, K * r)) * np.cos(N * theta)
        pair = (float(np.linalg.norm((u - exact)[mask]) / np.linalg.norm(exact[mask])),
                float(np.linalg.norm((u - flipped)[mask]) / np.linalg.norm(flipped[mask])))
        if best is None or min(pair) < min(best):
            best = pair
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=WORK / "runs/realtime_pilot")
    args = ap.parse_args()
    rows = []
    for attempt in sorted(args.runs.glob(f"pilot__{PROBLEM}__*__00/attempt_*")):
        system = attempt.parent.name.split("__")[2]
        for path in sorted(attempt.rglob("solver_output.npz")):
            candidate = path.parent.relative_to(attempt)
            if "_coarse_" in str(candidate):
                continue
            pair = errors(path)
            if pair is None:
                verdict, e_exact, e_flipped = "not evaluable", None, None
            else:
                e_exact, e_flipped = pair
                verdict = ("stated equation" if e_exact < TOL else
                           "sign-flipped equation" if e_flipped < TOL else "neither")
            rows.append({"system": system, "candidate": str(candidate), "error_vs_stated": e_exact,
                         "error_vs_sign_flipped": e_flipped, "verdict": verdict})
    with open(WORK / "tables/helmholtz_pilot_check.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {system: dict(Counter(r["verdict"] for r in rows if r["system"] == system))
               for system in sorted({r["system"] for r in rows})}
    summary["tolerance"] = TOL
    (WORK / "tables/helmholtz_pilot_check_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
