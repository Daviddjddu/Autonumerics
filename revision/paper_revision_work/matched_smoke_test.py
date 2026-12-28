"""Offline test of matched_budget.py: scripted provider, real solver worker, no API calls.

  python matched_smoke_test.py                 # single agent only
  python matched_smoke_test.py --source DIR    # also replays every archived one-shot trial with a scripted selector
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import matched_budget as matched
import smoke_test as smoke
from matched_budget import runner

PROBLEM = smoke.PROBLEM  # laplace: not in the panel, so it needs its own target here
GOOD = smoke.SOLVER.replace("33", "n").replace("    x = ", "    n = int(plan['Nx'])\n    x = ", 1)
SLOW = GOOD.replace("    x = ", "    if n != 17:\n        while True: pass\n    x = ", 1)
PAD = "# " + "padding " * 700 + "\n"


def reply(action, code=None, nx=33, **extra):
    return {"action": action, "plan": {"Nx": nx, "Ny": nx}, **({"code": PAD + code} if code else {}), **extra}


def provider(script):
    turn = iter(script)

    def call(payload):
        text = next(turn)
        text = text if isinstance(text, str) else json.dumps(text)
        used = sum(len(m["content"]) for m in payload["messages"]) // 4
        out = len(text) // 4
        assert out <= payload["max_tokens"], "scripted reply longer than allowed"
        return {"choices": [{"message": {"content": text}}], "model": payload["model"],
                "usage": {"prompt_tokens": used, "completion_tokens": out, "total_tokens": used + out}}, "mock"
    return call


def episode(root, name, script, target, timeout=20):
    args = matched.runner_args(root, {PROBLEM: target}, None, solver_timeout=timeout)
    row = {"job_id": f"matched__{PROBLEM}__single_agent_matched__{name}", "phase": "matched", "problem_id": PROBLEM,
           "condition": "single_agent_matched", "trial": 1}
    state = runner.run_job(row, args, provider(script))[1]
    attempt = root / row["job_id"] / "attempt_001"
    turns = json.loads((attempt / "matched_turns.json").read_text())
    print(f"  {name}: {state}, {turns['tokens_used']}/{target} tokens, "
          f"{[t['action'] for t in turns['turns']]}, answer {turns['answer']}")
    return state, turns, json.loads((attempt / "result.json").read_text())


def single_agent(root):
    bad = GOOD.replace("np.sin(np.pi*x)", "2*np.sin(np.pi*x)")
    # Uses the budget, keeps revising after submissions, and is warned before the last reply.
    state, turns, result = episode(root, "steady", [reply("submit", GOOD)] * 40, 30000)
    assert state == "pass" and turns["turns"][-1]["final"], turns
    assert .75 <= turns["tokens_used"] / 30000 <= 1.05, turns
    assert result["token_total"] == turns["tokens_used"] and len(turns["turns"]) > 2
    # Every kind of reply; the last explicit choice wins over later tests.
    script = ["not json", reply("abstain"), reply("test", bad), reply("submit", GOOD), reply("test", bad),
              {"action": "submit", "version": 99}, {"action": "submit", "version": "v4"}] + [reply("test", bad)] * 40
    state, turns, _ = episode(root, "mixed", script, 60000)
    assert state == "pass" and turns["answer"] == 4 and not turns["answer_is_fallback"], turns
    # Never submits: the last working version counts.
    state, turns, _ = episode(root, "fallback", [reply("test", GOOD)] * 40, 20000)
    assert state == "pass" and turns["answer_is_fallback"], turns
    # Nothing ever runs.
    state, turns, _ = episode(root, "failure", [reply("submit", "def solve_pde(a, b):\n    return 1/0\n")] * 40, 20000)
    assert state == "solver_failure", state
    # Reruns that time out, followed by the same code again.
    state, turns, _ = episode(root, "timeout", [reply("submit", SLOW, 17)] * 40, 15000, timeout=2)
    assert state in ("pass", "quality_fail") and len(turns["turns"]) > 1, (state, turns)


def one_shot(root, source):
    targets = matched.load_targets()
    args = matched.runner_args(root, targets, source)
    rows = matched.jobs("one_shot_matched", targets)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda row: runner.run_job(row, args, smoke.mock_provider), rows))
    ratio, counts, new_runs = [], [], 0
    for row in rows:
        attempt = root / row["job_id"] / "attempt_001"
        result = json.loads((attempt / "result.json").read_text())
        assert result["status"] in ("pass", "quality_fail", "solver_failure"), (row["job_id"], result["status"], result.get("error"))
        prefix = json.loads((attempt / "matched_prefix.json").read_text())
        expected = prefix["generation_tokens"] + (matched.selector_estimate(prefix["distinct"]) if prefix["distinct"] else 0)
        assert expected <= targets[row["problem_id"]]
        ratio.append(expected / targets[row["problem_id"]])
        counts.append(prefix["samples"])
        archive = Path(prefix["archive"])
        new_runs += len(list((attempt / "verification").glob("*"))) - len(list((archive / "verification").glob("*")))
    print(f"  {len(rows)} archived trials: samples kept median {statistics.median(counts)} "
          f"(range {min(counts)}-{max(counts)}), expected tokens/target median {statistics.median(ratio):.2f} "
          f"(min {min(ratio):.2f}), verification runs not in the archive: {new_runs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path)
    options = parser.parse_args()
    with TemporaryDirectory(prefix="matched_smoke_") as temporary:
        root = Path(temporary).resolve()
        print("single_agent_matched")
        single_agent(root)
        if options.source:
            print("one_shot_matched")
            one_shot(root, options.source.resolve())
    print("Offline matched-budget test passed.")


if __name__ == "__main__":
    main()
