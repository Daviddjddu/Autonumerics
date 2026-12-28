"""Matched-budget single agent WITHOUT the public numerical diagnostics.

Identical to single_agent_matched in matched_budget.py (same loop, prompts, token targets, stopping rule and scoring),
except that the feedback carries only what running the code shows: status, error, runtime and output metadata.
Self-convergence reruns, boundary/conservation checks and agreement with earlier versions are neither computed nor sent.
matched_budget.py is imported unchanged, so results directories frozen with it stay valid.

  python matched_no_diagnostics.py test                     # offline, scripted replies, no API key
  python matched_no_diagnostics.py run --workers N [--problem ID] [--trials 1] [--output DIR]
  python matched_no_diagnostics.py summary [--output DIR]
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matched_budget as matched
from matched_budget import runner

WORK = Path(__file__).resolve().parent
CONDITION = "single_agent_matched_no_diagnostics"
matched.TRIALS[CONDITION] = 10
FIELD = ', "public_numerical_diagnostics": {"available": {}}'
SENTENCE = " Diagnostics are reference-free (self-convergence reruns, public boundary/conservation checks)."
LEAKS = ("public_numerical_diagnostics", "Diagnostics are", "self_convergence", "agreement_with", "conservation")


class Nothing(dict):
    def __setitem__(self, key, value):
        pass


def no_evidence(task, budget, entries):
    return {entry["id"]: {"numerical_diagnostics": {"available": Nothing()}} for entry in entries}


def dispatch(task, directory, budget, condition):
    if condition != CONDITION:
        raise ValueError(condition)
    send = budget.call

    def call(messages, **options):
        last = messages[-1]
        if last["content"].startswith("Numerical sandbox feedback:"):
            last["content"] = last["content"].replace(FIELD, "").replace(SENTENCE, "")
            head = last["content"].split("No private evaluation")[0]
            if '"status": "succeeded"' in head and any(word in head for word in LEAKS):
                raise RuntimeError("Diagnostics reached the feedback")
        return send(messages, **options)
    budget.call = call
    return matched.single_agent_matched(task, directory, budget, budget.args.targets[budget.problem_id])


runner.pool_evidence = no_evidence
runner.agreement = lambda *_: {}
runner.multi_agent = dispatch


def test():
    import matched_smoke_test as smoke
    seen = []

    def watched(script):
        inner = smoke.provider(script)

        def call(payload):
            seen.append(json.loads(json.dumps(payload["messages"])))
            return inner(payload)
        return call

    def episode(root, name, script, target):
        args = matched.runner_args(root, {smoke.PROBLEM: target}, None, solver_timeout=20)
        row = {"job_id": f"matched__{smoke.PROBLEM}__{CONDITION}__{name}", "phase": "matched",
               "problem_id": smoke.PROBLEM, "condition": CONDITION, "trial": 1}
        state = runner.run_job(row, args, watched(script))[1]
        attempt = root / row["job_id"] / "attempt_001"
        turns = json.loads((attempt / "matched_turns.json").read_text())
        print(f"  {name}: {state}, {turns['tokens_used']}/{target} tokens, {len(turns['turns'])} replies, answer {turns['answer']}")
        assert not (attempt / "verification").exists(), "verification reruns were executed"
        return state, turns

    with TemporaryDirectory(prefix="matched_nodiag_") as temporary:
        root = Path(temporary).resolve()
        good, bad = smoke.GOOD, smoke.GOOD.replace("np.sin(np.pi*x)", "2*np.sin(np.pi*x)")
        broken = "def solve_pde(a, b):\n    return 1/0\n"
        state, turns = episode(root, "steady", [smoke.reply("submit", good)] * 40, 30000)
        assert state == "pass" and turns["turns"][-1]["final"] and .75 <= turns["tokens_used"] / 30000 <= 1.05
        state, turns = episode(root, "mixed", ["not json", smoke.reply("test", broken), smoke.reply("submit", good),
                               smoke.reply("test", bad), {"action": "submit", "version": 3}] + [smoke.reply("test", bad)] * 40, 60000)
        assert state == "pass" and turns["answer"] == 3
        state, turns = episode(root, "failure", [smoke.reply("submit", broken)] * 40, 20000)
        assert state == "solver_failure"
    feedback = [m["content"] for messages in seen for m in messages[2:] if m["role"] == "user"]
    assert feedback and not any(word in text for text in feedback for word in LEAKS), "diagnostics leaked"
    assert any("division by zero" in text for text in feedback), "error text is missing"
    print("  example feedback:", next(t for t in feedback if '"succeeded"' in t))
    print("Offline no-diagnostics test passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("test", "run", "summary"))
    parser.add_argument("--output", type=Path, default=WORK / "runs/matched_no_diagnostics")
    parser.add_argument("--per-trial", type=Path, default=WORK / "tables/realtime/per_trial.csv")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--problem", action="append")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--retry-infrastructure", action="store_true")
    options = parser.parse_args()
    options.condition, options.source = CONDITION, WORK / "runs/realtime"
    if options.command == "test":
        return test()
    if options.command == "summary":
        return matched.summary(options)
    options.output.mkdir(parents=True, exist_ok=True)
    mark = options.output / "condition_code.json"
    code = {"matched_no_diagnostics.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if mark.exists() and json.loads(mark.read_text()) != code:
        raise SystemExit("Results directory belongs to a different version of this script; use another --output")
    runner.save_json(mark, code)
    matched.run(options)


if __name__ == "__main__":
    main()
