"""Reselect from the archived candidate pools with the same LLM selector but WITHOUT the numerical diagnostics.

The pools, candidate order, merging of identical outputs, knockout, prompt, model and temperature are those of the
original selection. Only the field `numerical_diagnostics` is removed from what the selector reads; it still sees the
problem, the plan, the code summary and the execution metadata. No solver is generated or executed.

  multi_no_diagnostics      the 120 multi_full pools of the main runs
  one_shot_no_diagnostics   the one-shot pools cut to matched tokens (matched_budget.py)

  python selector_no_diagnostics.py test [--main DIR] [--matched DIR]    # offline, scripted selector, no API key
  python selector_no_diagnostics.py run --condition ... --workers N [--problem ID] [--trials N]
  python selector_no_diagnostics.py summary
"""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matched_budget as matched
from matched_budget import runner

WORK = Path(__file__).resolve().parent
CONDITIONS = {"multi_no_diagnostics": ("main", "multi_full"), "one_shot_no_diagnostics": ("matched", "one_shot_matched")}
matched.TRIALS.update({name: 10 for name in CONDITIONS})
SOURCES = {}
KEEP_DIAGNOSTICS = False  # only the offline test sets this, to check the rebuilt payload against the archive
_select_once = runner.select_once


def archive_of(condition, problem, trial):
    prefix, original = CONDITIONS[condition]
    return matched.latest_attempt(SOURCES[prefix], f"{prefix}__{problem}__{original}__{trial:02}")


def load_pool(archive):
    """Candidates in their original order: [(id, run directory, plan, spec)], plus the archived evidence."""
    stored = archive / "selection_evidence.json"
    if not stored.is_file():
        return [], {}
    evidence = json.loads(stored.read_text())["evidence"]
    plans = {}
    if (archive / "plans.json").is_file():
        plans = {p["plan_id"]: p for p in json.loads((archive / "plans.json").read_text())["plans"]}
    pool = []
    for name, item in evidence.items():
        if plans:
            digest = item["code_summary"]["code_sha256"]
            runs = [d for d in archive.glob(f"{name}_r*_dense_*") if (d / "execution.json").is_file()
                    and json.loads((d / "execution.json").read_text())["status"] == "succeeded"
                    and hashlib.sha256((d / "solver.py").read_bytes()).hexdigest() == digest]
            if len(runs) != 1:
                raise ValueError(f"{archive}: {len(runs)} runs match {name}")
            run = runs[0]
        else:
            run = archive / name
        request = json.loads((run / "request.json").read_text())
        pool.append((name, run, plans.get(name, request["plan"]), request["spec"]))
    return pool, evidence


def dispatch(task, directory, budget, condition):
    archive = archive_of(condition, budget.problem_id, int(directory.parent.name.rsplit("__", 1)[1]))
    pool, evidence = load_pool(archive)
    runner.save_json(directory / "reselection.json", {"archive": str(archive), "candidates": [name for name, *_ in pool],
                     "diagnostics_sent": KEEP_DIAGNOSTICS})
    if not pool:
        return "solver_failure", None, []  # the original trial had no executable candidate either
    ready, public, executed = {}, [], []
    for name, run, plan, spec in pool:
        matched.link_tree(run, directory / run.name)
        ready[name] = directory / run.name
        status = json.loads((run / "execution.json").read_text())
        executed.append({**status, "candidate": name})
        public.append({"blind_candidate_id": name, "plan": plan, "_spec": spec,
                       "execution_metadata": {"status": status["status"], "solver_seconds": status["runtime_seconds"],
                                              "output_shape": status["output_metadata"]["u_shape"]}})
    budget.archived_evidence = evidence
    return runner.blind_select(task, directory, budget, public, ready, executed)


def archived_evidence(task, budget, entries):
    if KEEP_DIAGNOSTICS:
        return {e["id"]: budget.archived_evidence[e["id"]] for e in entries}
    return {e["id"]: {"code_summary": budget.archived_evidence[e["id"]]["code_summary"],
                      "numerical_diagnostics": {"available": {}, "missing": []}} for e in entries}


def select_once(task, budget, items, evidence, label):
    if not KEEP_DIAGNOSTICS:
        evidence = {name: {"code_summary": item["code_summary"]} for name, item in evidence.items()}
    return _select_once(task, budget, items, evidence, label)


runner.pool_evidence = archived_evidence
runner.select_once = select_once
runner.multi_agent = dispatch


def test(trials):
    """Every archived pool with a scripted selector: payload content, pool order and grouping."""
    global KEEP_DIAGNOSTICS
    import smoke_test
    targets = matched.load_targets()
    sizes = collections.defaultdict(list)

    def provider(payload):
        budget = runner.active_budget.get()
        user = json.loads(payload["messages"][1]["content"])
        keys = {key for c in user["candidates"] for key in c}
        assert ("numerical_diagnostics" in keys) == KEEP_DIAGNOSTICS, keys
        assert keys - {"numerical_diagnostics"} == {"blind_candidate_id", "plan", "code_summary", "execution_metadata"}, keys
        sizes[str(budget.directory)].append(sum(len(m["content"]) for m in payload["messages"]))
        return smoke_test.mock_provider(payload)

    with TemporaryDirectory(prefix="reselect_") as temporary:
        for keep in (True, False):
            KEEP_DIAGNOSTICS = keep
            for condition, count in trials.items():
                root = Path(temporary).resolve() / f"{condition}_{keep}"
                root.mkdir()
                args = matched.runner_args(root, targets, None)
                rows = matched.jobs(condition, targets, None, count)
                with ThreadPoolExecutor(6) as pool:
                    states = collections.Counter(s for _, s, _ in pool.map(lambda r: runner.run_job(r, args, provider), rows))
                assert set(states) <= {"pass", "quality_fail", "solver_failure"}, states
                ratios = []
                for row in rows:
                    attempt = root / row["job_id"] / "attempt_001"
                    archive = archive_of(condition, row["problem_id"], row["trial"])
                    if not (archive / "blind_selection.json").is_file():
                        continue
                    old = json.loads((archive / "blind_selection.json").read_text())["rounds"]
                    new = json.loads((attempt / "blind_selection.json").read_text())["rounds"]
                    first = [r["aliases"] for r in old if r["label"].startswith("round1")]
                    assert first == [r["aliases"] for r in new if r["label"].startswith("round1")], row["job_id"]
                    calls = [c for c in json.loads((archive / "api_usage.json").read_text()) if c["stage"] == "blind_selection"]
                    if calls and calls[0]["status"] == "ok":
                        ratios.append(sizes[str(attempt)][0] / calls[0]["input_tokens"])
                sizes_note = f"characters per archived input token {min(ratios):.2f}-{max(ratios):.2f}"
                calls = sum(len(v) for k, v in sizes.items() if f"{condition}_{keep}/" in k)
                chars = sum(sum(v) for k, v in sizes.items() if f"{condition}_{keep}/" in k)
                print(f"  {condition}, diagnostics {'kept' if keep else 'removed'}: {len(rows)} pools, {dict(states)}, "
                      f"{calls} calls, {chars/1e6:.1f}M characters, {sizes_note}")
    KEEP_DIAGNOSTICS = False
    print("Offline reselection test passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("test", "run", "summary"))
    parser.add_argument("--condition", choices=tuple(CONDITIONS))
    parser.add_argument("--main", type=Path, default=WORK / "runs/realtime")
    parser.add_argument("--matched", type=Path, default=WORK / "runs/matched_budget")
    parser.add_argument("--output", type=Path, default=WORK / "runs/selector_no_diagnostics")
    parser.add_argument("--per-trial", type=Path, default=WORK / "tables/realtime/per_trial.csv")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--problem", action="append")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--retry-infrastructure", action="store_true")
    options = parser.parse_args()
    SOURCES.update(main=options.main.resolve(), matched=options.matched.resolve())
    options.source = SOURCES["main"]
    if options.command == "summary":
        return matched.summary(options)
    if options.command == "test":
        found = {name: min(sum(1 for _ in SOURCES[prefix].glob(f"{prefix}__{p}__{original}__*"))
                           for p in matched.load_targets()) for name, (prefix, original) in CONDITIONS.items()}
        return test({name: min(options.trials or 10, count) for name, count in found.items()})
    if not options.condition:
        parser.error("run needs --condition")
    for row in matched.jobs(options.condition, matched.load_targets(), options.problem, options.trials):
        archive_of(options.condition, row["problem_id"], row["trial"])  # stop before any call if a pool is missing
    options.output.mkdir(parents=True, exist_ok=True)
    mark = options.output / "condition_code.json"
    code = {"selector_no_diagnostics.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if mark.exists() and json.loads(mark.read_text()) != code:
        raise SystemExit("Results directory belongs to a different version of this script; use another --output")
    runner.save_json(mark, code)
    matched.run(options)


if __name__ == "__main__":
    main()
