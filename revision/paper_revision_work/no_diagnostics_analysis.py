"""Experiments A (single agent without diagnostics) and C (selector without diagnostics) against their archived counterparts. Local, no API."""
import collections, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
W = "paper_revision_work/runs"
NEW, SINGLE, SHOT, MAIN = (ROOT / d / W for d in ("server_results_no_diagnostics_20261229", "server_results_matched_20261229",
                                                  "server_results_one_shot_extra_20261229", "server_results_20261220"))


def load(root, condition):
    out = {}
    for d in root.glob(f"*__{condition}__*"):
        done = sorted(d.glob("attempt_*/result.json"))
        if not done:
            print("UNFINISHED", d.name)
            continue
        r = json.loads(done[-1].read_text())
        out[r["problem_id"], int(r["trial"])] = r
    return out


def ok(r, limit):
    e = (r.get("private_evaluation") or {}).get("relative_l2")
    return float(r["status"] == "pass") if limit is None else float(e is not None and r["status"] in ("pass", "quality_fail") and e <= limit and (r["status"] == "pass"))


def compare(with_d, without, limit, paired):
    rng, draws, points = np.random.default_rng(1), [], []
    for p in sorted({k[0] for k in with_d}):
        a, b = (np.array([ok(d[p, t], limit) for t in range(1, 11)]) for d in (with_d, without))
        i, j = rng.integers(10, size=(2, 10000, 10))
        draws.append(a[i].mean(1) - b[i if paired else j].mean(1))
        points.append(a.mean() - b.mean())
    return 100 * np.mean(points), np.percentile(100 * np.mean(draws, 0), [2.5, 97.5])


if __name__ == "__main__":
    pairs = {"A single agent": (load(SINGLE / "matched_budget", "single_agent_matched"), load(NEW / "matched_no_diagnostics", "single_agent_matched_no_diagnostics"), False),
             "C multi-agent pools": (load(MAIN / "realtime", "multi_full"), load(NEW / "selector_no_diagnostics", "multi_no_diagnostics"), True),
             "C one-shot pools": (load(SHOT / "matched_budget", "one_shot_matched"), load(NEW / "selector_no_diagnostics", "one_shot_no_diagnostics"), True)}
    for name, (a, b, paired) in pairs.items():
        print(f"\n== {name}: {len(a)} with, {len(b)} without; status without {dict(collections.Counter(r['status'] for r in b.values()))}; "
              f"tokens {np.mean([r['token_total'] for r in a.values()]):.0f} / {np.mean([r['token_total'] for r in b.values()]):.0f}; USD {sum(r['estimated_cost_usd'] or 0 for r in b.values()):.2f}")
        for limit in (None, 1e-3):
            d, ci = compare(a, b, limit, paired)
            print(f"  {'1e-2' if limit is None else '1e-3'}: with {sum(ok(r, limit) for r in a.values()):.0f}, without {sum(ok(r, limit) for r in b.values()):.0f}; "
                  f"with minus without {d:+.1f} points [{ci[0]:.1f}, {ci[1]:.1f}]")
        if paired:
            print("  gained by diagnostics", sum(ok(a[k], None) > ok(b[k], None) for k in a), "lost", sum(ok(a[k], None) < ok(b[k], None) for k in a))
        print("  ", {p.split('_1d')[0].split('_2d')[0] + ('_bl' if 'boundary' in p else '_disk' if 'disk' in p else ''): (int(sum(ok(a[p, t], None) for t in range(1, 11))), int(sum(ok(b[p, t], None) for t in range(1, 11)))) for p in sorted({k[0] for k in a})})
