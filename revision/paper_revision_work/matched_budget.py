"""Matched-token baselines: every trial gets the multi-agent pipeline's median token use on the same problem.

single_agent_matched  one agent keeps revising its solver from execution feedback and the public numerical diagnostics
                      until the budget is spent, then chooses which version to submit. The blind selector is not used.
one_shot_matched      no new samples: each archived one-shot trial is cut to the longest prefix whose generation tokens
                      plus estimated selector tokens fit the budget, and the unchanged blind selector picks from it.

revision_runner.py is frozen and is imported unchanged; budgets are input plus output tokens as reported by the API.

  python matched_budget.py targets                       # writes config/matched_tokens.json from the finished main runs
  python matched_budget.py run --condition ... --workers N [--problem ID] [--trials 1]
  python matched_budget.py summary
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics

import numpy as np

import revision_runner as runner

WORK = Path(__file__).resolve().parent
TARGETS = WORK / "config/matched_tokens.json"
TRIALS = {"single_agent_matched": 10, "one_shot_matched": 5}
SELECTOR_BASE, SELECTOR_PER_CANDIDATE = 2000, 1200  # fit to 376 archived selector calls (2-5 candidates: 4.4k-8.0k)
MIN_REPLY = 1500  # smallest output allowance for a reply that contains a full solver


def tokens_of(text):
    return len(text.encode()) // 3


def selector_estimate(count):
    """Expected tokens of the knockout over `count` distinct candidates."""
    total = 0
    while True:
        sizes = [min(runner.POOL, count - i) for i in range(0, count, runner.POOL)]
        total += sum(SELECTOR_BASE + SELECTOR_PER_CANDIDATE * n for n in sizes if len(sizes) == 1 or n > 1)
        if len(sizes) <= 1:
            return total
        count = len(sizes)


# ---------------------------------------------------------------- single agent, matched budget

RULES = (
    " You are one numerical coding agent. You can get execution feedback and revise your method. Reply as a JSON object "
    "with action, code and plan. action 'test' or 'submit' needs code (a string with the full solver) and plan (a JSON "
    "object describing the method); both execute solve_pde(pde_spec, plan), where pde_spec is the task JSON below with "
    "the same keys, and 'submit' also marks that version as your current answer. To mark an earlier version instead, "
    "reply with action 'submit' and version (its integer number) and no code. You have a fixed token budget that counts "
    "input and output tokens of every call, including the conversation that is sent again each time. Use the whole "
    "budget: after a submission you can keep verifying and improving, for example with a finer grid or another method, "
    "and your current answer changes only when you submit again."
)


def next_call_cost(budget, messages):
    """Predicted tokens of the next call: provider-counted history, the new user message, and a typical reply."""
    calls = [c for c in budget.calls if c["status"] == "ok"]
    if not calls:
        return sum(tokens_of(m["content"]) for m in messages) + MIN_REPLY
    last = calls[-1]
    reply = max(c["output_tokens"] for c in calls[-3:])
    return last["input_tokens"] + last["output_tokens"] + tokens_of(messages[-1]["content"]) + max(reply, 400)


def single_agent_matched(task, directory, budget, target):
    spec = runner.solver_spec(task)
    messages = [{"role": "system", "content": runner.OUTPUT_CONTRACT + RULES},
                {"role": "user", "content": json.dumps(task, ensure_ascii=False) +
                 f"\nToken budget for this task: {target}."}]
    log, turns, good, answer, final = [], [], [], None, False
    for index in range(1, budget.args.max_steps + 1):
        budget.stage = "single_agent"
        cost = next_call_cost(budget, messages)
        if index > 1 and budget.used + cost > 1.05 * target:
            break
        # The reply after this one would resend this reply and its feedback, so it costs at least as much again.
        if index > 1 and budget.used + 2 * cost + 600 > 1.05 * target:
            final = True
            messages[-1]["content"] += (" This is your last reply: submit now, either a new full solver or the version "
                                        "number of the one you trust most.")
        response = budget.call(messages, response_format={"type": "json_object"})
        messages.append({"role": "assistant", "content": response})
        turn = {"version": index, "tokens_used": budget.used, "final": final}
        status = {"status": "failed", "error": "", "runtime_seconds": 0}
        try:
            reply = json.loads(response)
            chosen = reply.get("version") if isinstance(reply, dict) else None
            if chosen is not None and not reply.get("code"):
                if str(chosen).strip().lstrip("v").isdigit() and int(str(chosen).strip().lstrip("v")) in good:
                    answer = int(str(chosen).strip().lstrip("v"))
                    turn.update(action="choose_version", chosen=answer)
                    note = f"Version {answer} is now your current answer."
                else:
                    raise ValueError(f"version must be one that ran successfully: {good}")
            elif isinstance(reply, dict) and str(reply.get("action", "")).strip().lower() == "abstain":
                turn["action"] = "abstain"
                note = "Abstention noted; you still have budget to solve the task."
            else:
                action, code, plan = runner.normalize_proposal(reply, {"test", "submit"})
                turn["action"] = action
                run = directory / f"candidate_{index}"
                status = runner.execute(run, code, spec, plan, budget.args.solver_timeout, task["target_time"])
                log.append(status)
                if status["status"] == "succeeded":
                    good.append(index)
                    if action == "submit":
                        answer = index
                note = None
        except (KeyError, TypeError, ValueError) as error:
            turn.setdefault("action", "invalid")
            status = {"status": "failed", "error": str(error), "runtime_seconds": 0}
            log.append(status)
            note = None
        turn.update(status=status["status"] if note is None else "noted", answer=answer)
        turns.append(turn)
        runner.save_json(directory / "matched_turns.json", {"target": target, "turns": turns})
        if final:
            break
        if note is None:
            feedback = {key: status.get(key) for key in ("status", "runtime_seconds", "output_metadata")}
            feedback.update(version=index, error=(status.get("error") or "")[-1400:])
            if status["status"] == "succeeded":
                run = directory / f"candidate_{index}"
                evidence = runner.pool_evidence(task, budget, [{"id": run.name, "run": run, "plan": plan, "spec": spec}])[run.name]
                if len(good) > 1:
                    outputs = {f"candidate_{v}": directory / f"candidate_{v}/solver_output.npz" for v in good}
                    evidence["numerical_diagnostics"]["available"]["agreement_with_your_earlier_candidates"] = (
                        runner.agreement(budget.problem_id, task, outputs).get(run.name))
                feedback["public_numerical_diagnostics"] = evidence["numerical_diagnostics"]
            note = (f"Numerical sandbox feedback: {json.dumps(feedback)}. Diagnostics are reference-free "
                    "(self-convergence reruns, public boundary/conservation checks). No private evaluation has been run.")
        messages.append({"role": "user", "content": note + f" Current answer: "
                         f"{'version ' + str(answer) if answer else 'none'}. Tokens left: {max(0, target - budget.used)} "
                         f"of {target}. You may revise, test or submit."})
    fallback = answer is None and bool(good)
    if fallback:
        answer = good[-1]  # never submitted: use the last version that ran, which favours this baseline
    runner.save_json(directory / "matched_turns.json", {"target": target, "tokens_used": budget.used, "turns": turns,
                     "successful_versions": good, "answer": answer, "answer_is_fallback": fallback})
    if answer is None:
        return "solver_failure", None, log
    return "selected", directory / f"candidate_{answer}", log


# ---------------------------------------------------------------- one-shot, matched budget

def link_tree(source, target):
    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)
    shutil.copytree(source, target, copy_function=link)


def latest_attempt(source, job_id):
    attempts = sorted((source / job_id).glob("attempt_*/result.json"))
    if not attempts:
        raise ValueError(f"No finished archived trial {job_id} in {source}")
    return attempts[-1].parent


def one_shot_matched(task, directory, budget, target, archive):
    samples = json.loads((archive / "one_shot_samples.json").read_text())
    calls = [c for c in json.loads((archive / "api_usage.json").read_text()) if c["stage"] == "one_shot"]
    if [c.get("total_tokens") for c in calls] != samples["sample_tokens"]:
        raise ValueError("Archived one-shot token records are inconsistent")
    succeeded = set(samples["succeeded"])
    groups, best, used = [], None, 0
    paths = {}
    for index, spent in enumerate(samples["sample_tokens"], 1):
        used += spent
        name = f"sample_{index:02}"
        if name in succeeded:
            paths[name] = archive / name / "solver_output.npz"
            groups = runner.identical_groups(budget.problem_id, task, paths) if len(paths) > runner.POOL else [[n] for n in paths]
        need = used + (selector_estimate(len(groups)) if groups else 0)
        if need <= target:
            best = (index, used, list(paths), len(groups))
        if used > target:
            break
    if best is None:
        raise ValueError("Budget does not cover one sample")
    count, generation, names, distinct = best
    budget.calls = [dict(c, reused_from_archive=True) for c in calls[:count]]
    budget.used = generation
    runner.save_json(directory / "api_usage.json", budget.calls)
    runner.save_json(directory / "matched_prefix.json", {"target": target, "archive": str(archive), "samples": count,
                     "generation_tokens": generation, "succeeded": names, "distinct": distinct})
    executed, ready, public = [], {}, []
    for index in range(1, count + 1):
        name = f"sample_{index:02}"
        if not (archive / name / "execution.json").is_file():
            continue
        link_tree(archive / name, directory / name)
        status = json.loads((directory / name / "execution.json").read_text())
        executed.append({**status, "sample": name})
        if name in names:
            request = json.loads((directory / name / "request.json").read_text())
            ready[name] = directory / name
            public.append({"blind_candidate_id": name, "plan": request["plan"], "_spec": request["spec"],
                           "execution_metadata": {"status": status["status"], "solver_seconds": status["runtime_seconds"],
                                                  "output_shape": status["output_metadata"]["u_shape"]}})
    if (archive / "verification").is_dir():
        link_tree(archive / "verification", directory / "verification")
    if not ready:
        return "solver_failure", None, executed
    return runner.blind_select(task, directory, budget, public, ready, executed)


# ---------------------------------------------------------------- jobs

def dispatch(task, directory, budget, condition):
    target = budget.args.targets[budget.problem_id]
    if condition == "single_agent_matched":
        return single_agent_matched(task, directory, budget, target)
    if condition == "one_shot_matched":
        trial = int(directory.parent.name.rsplit("__", 1)[1])
        archive = latest_attempt(budget.args.source, f"main__{budget.problem_id}__one_shot_bok__{trial:02}")
        return one_shot_matched(task, directory, budget, target, archive)
    raise ValueError(condition)


_execute = runner.execute


def execute(directory, source, spec, plan, timeout, target):
    """A timed-out rerun leaves a directory without execution.json. Repeating the same code must report the timeout
    again instead of failing on the existing directory."""
    if directory.exists():
        return {"status": "timeout", "error": "Solver worker timeout", "runtime_seconds": timeout}
    return _execute(directory, source, spec, plan, timeout, target)


runner.execute = execute
runner.multi_agent = dispatch  # run_job sends every condition it does not know to multi_agent


def load_targets():
    return json.loads(TARGETS.read_text())["median_total_tokens"]


def write_targets(per_trial):
    by = collections.defaultdict(list)
    for r in csv.DictReader(per_trial.open()):
        if r["phase"] == "main" and r["condition"] == "multi_full":
            by[r["problem_id"]].append(int(r["token_total"]))
    if len(by) != 12 or any(len(v) != 10 for v in by.values()):
        raise SystemExit("Expected 12 problems with 10 multi-agent trials")
    runner.save_json(TARGETS, {"definition": "median total tokens of the 10 multi_full main trials per problem",
                     "source_sha256": hashlib.sha256(per_trial.read_bytes()).hexdigest(),
                     "median_total_tokens": {p: round(statistics.median(v)) for p, v in sorted(by.items())}})
    print(TARGETS.read_text())


def jobs(condition, targets, problems=None, trials=None):
    return [{"job_id": f"matched__{p}__{condition}__{t:02}", "phase": "matched", "problem_id": p,
             "condition": condition, "trial": t}
            for t in range(1, (trials or TRIALS[condition]) + 1) for p in targets if not problems or p in problems]


def runner_args(output, targets, source, **changes):
    values = dict(output=output, targets=targets, source=source, model="gpt-4.1-2025-04-14", tokens=250000,
                  temperature=.2, max_steps=80, solver_timeout=120, selection_reserve=12000, one_shot_estimate=6000,
                  retry_infrastructure=False)
    values.update(changes)
    return argparse.Namespace(**values)


def run(options):
    targets = load_targets()
    if options.problem and set(options.problem) - set(targets):
        raise SystemExit(f"Unknown problem; choose from {sorted(targets)}")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Configure OPENAI_API_KEY first")
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    args = runner_args(output, targets, options.source.resolve(), retry_infrastructure=options.retry_infrastructure)
    rows = jobs(options.condition, targets, options.problem, options.trials)
    if options.condition == "one_shot_matched":
        for row in rows:
            latest_attempt(args.source, f"main__{row['problem_id']}__one_shot_bok__{row['trial']:02}")
    lock = output / ".runner.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise SystemExit(f"Another process is using {output}; check {lock / 'pid'}")
    try:
        (lock / "pid").write_text(str(os.getpid()))
        config = {k: v for k, v in vars(args).items() if k not in ("output", "source", "retry_infrastructure")}
        config.update(python=platform.python_version(), platform=platform.platform(),
                      code_sha256={n: hashlib.sha256((WORK / n).read_bytes()).hexdigest() for n in (
                          "matched_budget.py", "revision_runner.py", "selection_evidence.py", "public_checks.py",
                          "case_protocol.py", "solver_worker.py")})
        frozen = output / "run_config.json"
        if frozen.exists() and json.loads(frozen.read_text()) != config:
            raise SystemExit("Results directory belongs to a different configuration; use another --output")
        runner.save_json(frozen, config)
        with ThreadPoolExecutor(options.workers) as pool:
            for future in as_completed([pool.submit(runner.run_job, row, args) for row in rows]):
                print(*future.result(), flush=True)
    finally:
        (lock / "pid").unlink(missing_ok=True)
        lock.rmdir()


def bootstrap(a, b, rng, n=10000):
    draws, point = np.zeros(n), 0.0
    for p in a:
        for values, sign in ((a[p], 1), (b[p], -1)):
            v = np.array(values, float)
            point += sign * v.mean() / len(a)
            draws += sign * rng.choice(v, (n, len(v))).mean(1) / len(a)
    return float(point), [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def summary(options):
    rows = []
    for path in sorted(options.output.glob("matched__*")):
        attempts = sorted(path.glob("attempt_*/result.json"))
        if attempts:
            r = json.loads(attempts[-1].read_text())
            rows.append({k: r.get(k) for k in ("job_id", "problem_id", "condition", "trial", "status", "token_total",
                         "api_calls", "solver_attempts", "estimated_cost_usd", "wall_seconds", "error")} |
                        {"relative_l2": (r.get("private_evaluation") or {}).get("relative_l2")})
    if not rows:
        raise SystemExit("No finished trials")
    out = options.output / "tables"
    out.mkdir(exist_ok=True)
    with (out / "per_trial.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    targets, report = load_targets(), {}
    main = [r for r in csv.DictReader(options.per_trial.open()) if r["phase"] == "main"]
    rng = np.random.default_rng(1)
    for condition in sorted({r["condition"] for r in rows}):
        mine = [r for r in rows if r["condition"] == condition]
        a = collections.defaultdict(list)
        for r in mine:
            a[r["problem_id"]].append(r["status"] == "pass")
        ratio = [r["token_total"] / targets[r["problem_id"]] for r in mine]
        entry = {"trials": len(mine), "expected": 12 * TRIALS[condition],
                 "status": dict(collections.Counter(r["status"] for r in mine)),
                 "pass_rate": float(np.mean([r["status"] == "pass" for r in mine])),
                 "median_tokens": float(np.median([r["token_total"] for r in mine])),
                 "tokens_over_target_10_50_90": [round(float(x), 3) for x in np.percentile(ratio, [10, 50, 90])],
                 "passes_by_problem": {p: f"{sum(v)}/{len(v)}" for p, v in sorted(a.items())}}
        if len(mine) == 12 * TRIALS[condition]:
            for other in ("multi_full", "single_agent", "one_shot_bok"):
                b = collections.defaultdict(list)
                for r in main:
                    if r["condition"] == other:
                        b[r["problem_id"]].append(r["status"] == "pass")
                diff, ci = bootstrap(b, a, rng)
                entry[f"{other}_minus_this"] = {"diff": round(diff, 4), "ci95": [round(x, 4) for x in ci]}
        report[condition] = entry
    runner.save_json(out / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("targets", "run", "summary"))
    parser.add_argument("--condition", choices=tuple(TRIALS))
    parser.add_argument("--output", type=Path, default=WORK / "runs/matched_budget")
    parser.add_argument("--source", type=Path, default=WORK / "runs/realtime", help="Archived main runs (one-shot samples)")
    parser.add_argument("--per-trial", type=Path, default=WORK / "tables/realtime/per_trial.csv")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--problem", action="append")
    parser.add_argument("--trials", type=int, help="Only the first N trials per problem")
    parser.add_argument("--retry-infrastructure", action="store_true")
    options = parser.parse_args()
    if options.command == "targets":
        write_targets(options.per_trial)
    elif options.command == "summary":
        summary(options)
    elif not options.condition:
        parser.error("run needs --condition")
    else:
        run(options)


if __name__ == "__main__":
    main()
