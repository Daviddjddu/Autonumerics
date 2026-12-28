"""Does any reference solution or score reach the selector? Offline.

1. Reference solution and scorer are replaced by functions that raise; evidence is recomputed and must equal the stored one.
2. Every request of the final selection is rebuilt and searched for fields or words that would reveal the truth."""
import collections, json, os, re, sys, tempfile, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import case_protocol, selection_evidence as se, auto_selector as a, smoke_test
from matched_budget import runner
S = {"with_ablation": False, "main": str(Path("../server_results_20261220/paper_revision_work/runs/realtime").resolve()),
     "matched": str(Path("../server_results_one_shot_extra_20261229/paper_revision_work/runs/matched_budget").resolve())}
def forbidden(*_, **__): raise RuntimeError("GROUND TRUTH USED")
def block():
    for module in (case_protocol, se, a, runner, a.public_checks):
        for name in ("reference", "score", "frozen_errors", "solve_ivp", "jv"):
            if hasattr(module, name): setattr(module, name, forbidden)
def recompute(job):
    warnings.simplefilter("ignore"); block()
    stored = json.loads(a.evidence_path(*job).read_text())
    with tempfile.TemporaryDirectory() as t:
        real, a.OUT = a.OUT, Path(t); table = json.loads((real / f"tables/panel/{job[1]}__r1.json").read_text())["table"]
        a.panel_evidence(job, S, table); new = json.loads(a.evidence_path(*job).read_text()); a.OUT = real
    def same(x, y):
        if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
        if isinstance(x, list): return len(x) == len(y) and all(map(same, x, y))
        if isinstance(x, float) and isinstance(y, (int, float)): return (x != x and y != y) or x == y or abs(x - y) <= 1e-6 * max(abs(x), abs(y))
        return x == y
    return job, same(stored["evidence"], new["evidence"])
WORDS = re.compile(r"exact[_ ]solution|analytic|ground[_ ]?truth|reference[_ ]solution|relative_l2|true[_ ]error|oracle|private|\bpassed\b|closed[- ]form", re.I)
if __name__ == "__main__":
    jobs = [j for j in a.panel_jobs(S) if j[2] in (1, 6)]
    with ProcessPoolExecutor(6) as p: R = list(p.map(recompute, jobs))
    print(f"evidence recomputed without access to any reference: {len(R)} pools, identical {sum(x[1] for x in R)}; different: {[x[0] for x in R if not x[1]]}")
    block(); keys, hits, example, count = collections.Counter(), collections.Counter(), {}, [0]
    def provider(payload):
        count[0] += 1; body = json.loads(payload["messages"][1]["content"]); keys.update("top:" + k for k in body)
        for c in body["candidates"]: keys.update("candidate:" + k for k in c)
        for part, text in [("task", json.dumps(body["problem_specification"]))] + [("candidate." + k, json.dumps(c[k])) for c in body["candidates"] for k in c]:
            for m in WORDS.finditer(text): hits[part, m.group().lower()] += 1; example.setdefault((part, m.group().lower()), text[max(0, m.start() - 90):m.end() + 90])
        return smoke_test.mock_provider(payload)
    a.runner.score = lambda *_: {"passed": False, "relative_l2": 1.0}
    with tempfile.TemporaryDirectory() as t:
        real = a.OUT; fake = Path(t).resolve(); (fake / "selection").mkdir()
        for name in ("evidence", "tables"): (fake / name).symlink_to(real / name)
        (fake / "selection/original24").symlink_to(real / "selection/original24")
        a.OUT = fake; out, sys.stdout = sys.stdout, open(os.devnull, "w"); a.select(S, 6, provider); sys.stdout = out; a.OUT = real
    print(count[0], "requests"); print(dict(keys)); print("suspicious words:", dict(hits))
    for k, v in example.items(): print(" ", k, "...", v.replace("\n", " "))
