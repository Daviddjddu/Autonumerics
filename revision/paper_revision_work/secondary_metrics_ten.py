"""Supplement S1 with all ten one-shot trials per problem: frozen runs plus the extra one-shot trials (6-10).
Same metric code as secondary_metrics.py; no API calls. Writes tables/secondary_ten/."""
import csv, json, sys, tempfile
from collections import Counter
from pathlib import Path
import secondary_metrics as sm

BASE = sm.WORK.parent / "server_results_20261220/paper_revision_work"
EXTRA = sm.WORK.parent / "server_results_one_shot_extra_20261229/paper_revision_work/runs/realtime_one_shot_extra"


def main():
    rows = list(csv.DictReader((BASE / "tables/realtime/per_trial.csv").open()))
    seen, cost = {r["job_id"] for r in rows}, 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "runs/realtime").mkdir(parents=True); (tmp / "tables/realtime").mkdir(parents=True)
        for d in (BASE / "runs/realtime").iterdir():
            (tmp / "runs/realtime" / d.name).symlink_to(d.resolve())
        n = 0
        for d in sorted(EXTRA.glob("main__*__one_shot_bok__*")):
            r = json.loads((sorted(d.glob("attempt_*"))[-1] / "result.json").read_text())
            if r["job_id"] in seen:
                continue
            n += 1; cost += r["estimated_cost_usd"]
            (tmp / "runs/realtime" / d.name).symlink_to(d.resolve())
            rows.append({k: r.get(k, "") for k in rows[0]})
        assert n == 60, n
        with (tmp / "tables/realtime/per_trial.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
        out = sm.WORK / "tables/secondary_ten"
        old = sm.WORK
        sys.argv = ["x", "--root", str(tmp)]
        fake = tmp / "out"; fake.mkdir()
        sm.WORK = fake
        sm.main()
        sm.WORK = old
        out.mkdir(exist_ok=True)
        for f in (fake / "tables/secondary").iterdir():
            (out / f.name).write_bytes(f.read_bytes())
    per = Counter((r["problem_id"], r["status"] == "pass") for r in rows if r["condition"] == "one_shot_bok")
    for p in sorted({k[0] for k in per}):
        print("ONESHOT", p, per[p, True], per[p, True] + per[p, False])
    print("extra cost", round(cost, 2), "status", Counter(r["status"] for r in rows if r["condition"] == "one_shot_bok"))


if __name__ == "__main__":
    main()
