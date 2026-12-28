"""Reselect from the 24 frozen main-benchmark pools with the generic numerical diagnostics (layers A and B).

The candidate programs, plans, order, aliases and archived selector payloads are those of the original study. In the
archived payloads the field `numerical_diagnostics` is empty; this script reruns the frozen programs, computes the
generic diagnostics and fills that field. Nothing else in the payload changes. The per-problem checks (layer C) of the
controlled study are not used, because they do not exist for these problems. References are read only by `score`.

  python reselect_original24.py evidence [--workers N] [--problem ID]   # local, no API calls
  python reselect_original24.py test                                    # offline, scripted selector
  python reselect_original24.py run --workers N                         # 48 selector calls: with and without diagnostics
  python reselect_original24.py score                                   # after selection is locked
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np

import selection_evidence as se
from matched_budget import runner
from blind_evaluator.agent_blind_evaluator import _parse_json_response, _validate_agent_result, load_system_prompt
from blind_evaluator.sanitize_inputs import assert_no_oracle_leakage
from grid_study import ARCHIVE, RELEASE, _replay, read_json

WORK = Path(__file__).resolve().parent
OUT = WORK / "tables/original24"
FROZEN = RELEASE / "results/paper_result_0711/blind_evaluator"
MODEL = "gpt-4.1-2025-04-14"
BASE_TIMEOUT, RERUN_CAP, MAX_POINTS = 900, 120, 10_000_000
heavy = threading.Semaphore(2)  # at most two programs with more than a million unknowns at a time


# ------------------------------------------------------------------ frozen inputs

def requests():
    rows = {}
    for line in (FROZEN / "batch_provenance/requests.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows[row["custom_id"].removeprefix("main__")] = json.loads(row["body"]["messages"][1]["content"])
    return rows


def aliases(problem):
    return read_json(FROZEN / f"private_alias_maps/main/alias_maps/{problem}.json")["alias_to_original_candidate_id"]


def program(problem, plan_id):
    """Final target-resolution program of one candidate with the spec and plan it was run with, or None."""
    folder = ARCHIVE / problem / "code" / f"plan_{plan_id}"
    saved = sorted(folder.glob("saved_solver_Dense_R*_run.py"))
    if saved:
        prefix = saved[-1].name.removesuffix("_run.py")
        return saved[-1], read_json(folder / f"{prefix}_pde_spec.json"), read_json(folder / f"{prefix}_plan.json")
    final = sorted(folder.glob("code_Dense_R*_final.py"))
    item = next(i for i in read_json(ARCHIVE / problem / "evaluated_plans.json") if i["plan_id"] == plan_id)
    if not final or "plan" not in item:
        return None
    return final[-1], read_json(ARCHIVE / problem / "pde_spec.json"), item["plan"]


# ------------------------------------------------------------------ outputs on a common footing

def fields_of(path):
    """Field stack (fields first), axes. Complex fields become real and imaginary parts."""
    with np.load(path, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    names = sorted(k for k in arrays if k.startswith("coord__") and arrays[k].ndim == 1 and arrays[k].size > 1)
    axes = [np.asarray(arrays[k], float) for k in names]
    if not axes:
        raise ValueError("no one-dimensional coordinate arrays")
    shape = tuple(len(a) for a in axes)
    u = arrays["u"]
    if u.shape == shape:
        u = u[None]
        if arrays.get("v") is not None and arrays["v"].shape == shape:
            u = np.concatenate([u, arrays["v"][None]])
    elif u.ndim == len(shape) + 1 and u.shape[1:] == shape:
        pass
    elif u.ndim == len(shape) + 1 and u.shape[:-1] == shape:
        u = np.moveaxis(u, -1, 0)
    else:
        raise ValueError(f"field shape {u.shape} does not match axes {shape}")
    if np.iscomplexobj(u):
        u = np.concatenate([u.real, u.imag])
    u = np.asarray(u, float)
    if not np.all(np.isfinite(u)):
        raise ValueError("Field contains NaN or Inf")
    for i, axis in enumerate(axes):
        order = np.argsort(axis)
        if np.min(np.diff(axis[order])) <= 0:
            raise ValueError("coordinate values are not distinct")
        axes[i], u = axis[order], np.take(u, order, axis=i + 1)
    return u, axes


def _load(task, path):
    values, axes = fields_of(path)
    count = len(task["field_order"])
    return (values[0] if count == 1 else values[:count]), axes, None


def _pairwise(problem_id, task, outputs):
    """Same measure as in the controlled study, on the common part of the candidates' domains."""
    loaded = {}
    for name, path in outputs.items():
        try:
            loaded[name] = fields_of(path)
        except (ValueError, KeyError, OSError):
            continue
    if len(loaded) < 2:
        return {}
    dimension = len(next(iter(loaded.values()))[1])
    count = min(v.shape[0] for v, _ in loaded.values())
    points = {1: 129, 2: 65, 3: 25}.get(dimension, 9)
    target = [np.linspace(max(a[i][0] for _, a in loaded.values()), min(a[i][-1] for _, a in loaded.values()), points)
              for i in range(dimension)]
    grids = {n: se._on_grid(v[:count] if count > 1 else v[0], a, target, count) for n, (v, a) in loaded.items()}
    everywhere = np.ones((points,) * dimension, bool)
    names, distance = sorted(grids), {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            scale = max(se._rms(grids[a], everywhere), se._rms(grids[b], everywhere), 1e-300)
            distance[a, b] = distance[b, a] = se._rms(grids[a] - grids[b], everywhere) / scale
    return distance


se._load, se._pairwise = _load, _pairwise


def run_program(code, spec, plan, timeout, path, big):
    def go():
        return _replay(code, spec, plan, timeout_s=timeout, capture_fields=())
    if big:
        with heavy:
            status, arrays = go()
    else:
        status, arrays = go()
    if status["status"] != "success":
        return {"status": status["status"], "error": str(status.get("error") or status.get("stderr") or "")[-300:]}
    np.savez(path, **arrays)
    return {"status": "succeeded", "seconds": status["solver_execution_seconds"], "error": ""}


def candidate(problem, alias, plan_id, folder):
    found = program(problem, plan_id)
    if found is None:
        return {"base": "no completed target-resolution program"}, None
    code, spec, plan = found
    directory = folder / alias
    directory.mkdir()
    base = run_program(code, spec, plan, BASE_TIMEOUT, directory / "solver_output.npz", problem.startswith("helmholtz_5d"))
    record = {"plan_id": plan_id, "code": str(code.relative_to(RELEASE)), "base": base["status"],
              "code_sha256": hashlib.sha256(code.read_bytes()).hexdigest(), "base_seconds": base.get("seconds")}
    if base["status"] != "succeeded":
        return {**record, "error": base["error"]}, None
    try:
        values, axes = fields_of(directory / "solver_output.npz")
    except (ValueError, KeyError) as error:
        return {**record, "base": "invalid output", "error": str(error)[:200]}, None
    size, dimension = values[0].size, len(axes)
    task = {"axes": [str(i) for i in range(dimension)], "field_order": list(range(values.shape[0]))}
    time_dependent = bool(spec.get("time_dependent"))

    def rerun(label, new_plan, factor=1.0, **_):
        points = size * factor ** dimension
        if points > MAX_POINTS:
            return {"status": "failed", "error": f"refined grid of {points:.1e} points was not run"}, None
        cost = max(1.0, factor) ** (dimension + (2 if time_dependent else 0))
        cap = max(RERUN_CAP, 1.5 * base["seconds"])
        path = directory / f"{label.replace('/', '_')}.npz"
        return run_program(code, spec, new_plan, min(cap, max(15.0, 3 * base["seconds"] * cost + 10)), path,
                           points > 1_000_000), path
    evidence = {"output_sanity": se.output_sanity(values),
                "self_convergence": se.self_convergence(problem, task, directory, plan, rerun)}
    return {**record, "available": evidence}, directory / "solver_output.npz"


def evidence(problems, workers):
    (OUT / "evidence").mkdir(parents=True, exist_ok=True)
    todo = [p for p in problems if not (OUT / f"evidence/{p}.json").is_file()]
    print(len(todo), "problems to compute", flush=True)
    with ThreadPoolExecutor(workers) as pool, tempfile.TemporaryDirectory(prefix="original24_") as temporary:
        def submit(problem):
            folder = Path(temporary) / problem
            folder.mkdir()
            return folder, {a: pool.submit(candidate, problem, a, p, folder) for a, p in aliases(problem).items()}
        jobs = {p: submit(p) for p in todo}
        for problem, (folder, futures) in jobs.items():
            results = {alias: future.result() for alias, future in futures.items()}
            records = {alias: record for alias, (record, _) in results.items()}
            pairwise = se.agreement(problem, None, {a: path for a, (_, path) in results.items() if path})
            for alias, record in records.items():
                available = record.get("available", {})
                if alias in pairwise:
                    available["cross_candidate_agreement"] = pairwise[alias]
                missing = [n for n in ("output_sanity", "self_convergence", "cross_candidate_agreement")
                           if n not in available or available[n].get("status") not in (None, "computed")]
                record["numerical_diagnostics"] = {"available": available, "missing": missing}
                record.pop("available", None)
            runner.save_json(OUT / f"evidence/{problem}.json", records)
            print(problem, {a: (r["base"], r["numerical_diagnostics"]["missing"]) for a, r in records.items()}, flush=True)


# ------------------------------------------------------------------ selection

def payload(problem, archived, with_diagnostics):
    body = json.loads(json.dumps(archived))
    if with_diagnostics:
        records = read_json(OUT / f"evidence/{problem}.json")
        for item in body["candidates"]:
            item["numerical_diagnostics"] = records[item["blind_candidate_id"]]["numerical_diagnostics"]
    assert_no_oracle_leakage(body, label=problem)
    return body


def select(problem, archived, with_diagnostics, provider, output):
    path = output / f"{'with' if with_diagnostics else 'without'}__{problem}.json"
    if path.is_file():
        return path.stem, "existing"
    body = payload(problem, archived, with_diagnostics)
    names = {item["blind_candidate_id"] for item in body["candidates"]}
    messages = [{"role": "system", "content": load_system_prompt()}, {"role": "user", "content": json.dumps(body, ensure_ascii=False)}]
    calls, errors = [], []
    for _ in range(2):
        data, _request = provider({"model": MODEL, "temperature": 0.0, "max_tokens": 1500 + 1200 * len(names),
                                   "response_format": {"type": "json_object"}, "messages": messages})
        calls.append(data["usage"])
        try:
            reply = _validate_agent_result(_parse_json_response(data["choices"][0]["message"]["content"]), names)
            break
        except (ValueError, KeyError) as error:
            errors.append(str(error)[:300])
            messages = messages[:2] + [{"role": "user", "content": f"Your previous reply was invalid: {error}. Use exactly the "
                                        f"candidate aliases {sorted(names)}, rank each exactly once, and follow required_response."}]
    else:
        reply = {"selected_candidate_id": None, "abstain": None}
    runner.save_json(path, {"problem_id": problem, "with_diagnostics": with_diagnostics, "model": data.get("model"),
                     "payload_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
                     "usage": calls, "invalid_replies": errors, "selection": reply})
    return path.stem, reply["selected_candidate_id"]


def run(workers, provider, output):
    output.mkdir(parents=True, exist_ok=True)
    frozen = requests()
    absent = [p for p in frozen if not (OUT / f"evidence/{p}.json").is_file()]
    if len(frozen) != 24 or absent:
        raise SystemExit(f"Diagnostics are missing for {absent}; run `evidence` first")
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(select, p, body, flag, provider, output) for flag in (True, False) for p, body in frozen.items()]
        for future in futures:
            print(*future.result(), flush=True)


def test():
    import smoke_test
    seen = []

    def provider(request):
        body = json.loads(request["messages"][1]["content"])
        seen.append(body)
        token = runner.active_budget.set(argparse.Namespace(stage="blind_selection"))
        try:
            return smoke_test.mock_provider(request)
        finally:
            runner.active_budget.reset(token)
    with tempfile.TemporaryDirectory() as temporary:
        run(4, provider, Path(temporary))
        assert len(list(Path(temporary).glob("*.json"))) == 48
    frozen = requests()
    blank = lambda body: {**body, "candidates": [{**c, "numerical_diagnostics": None} for c in body["candidates"]]}
    assert len(seen) == 48 and all(blank(b) == blank(frozen[b["problem_id"]]) for b in seen), "payload changed elsewhere"
    assert sum(b == frozen[b["problem_id"]] for b in seen) == 24
    print("Offline test passed: 24 payloads identical to the archive, 24 differing only in numerical_diagnostics.")


# ------------------------------------------------------------------ private scoring, after selection

def frozen_errors():
    """Value of the frozen problem-appropriate metric for every candidate (None: no valid value)."""
    values = {}
    with (FROZEN / "comparisons/oracle_selection/per_problem_comparison.csv").open() as file:
        table = {r["problem_id"]: r for r in csv.DictReader(file)}
    for problem, row in table.items():
        metric = row["oracle_best_metric_name"]
        errors = {}
        for item in read_json(ARCHIVE / problem / "evaluated_plans.json"):
            errors[item["plan_id"]] = (item.get("metrics") or {}).get(metric)
        if metric == "term_balanced_relative_residual":
            errors = residuals(problem)
        values[problem] = errors
        assert abs(errors[row["oracle_best_plan_id"]] - float(row["oracle_best_metric_value"])) <= 1e-6 * abs(float(row["oracle_best_metric_value"])) + 1e-30, problem
    return values, table


def residuals(problem):
    found = {}
    for path in (RELEASE / "results/paper_result_0711/residual_evaluation/evaluations").rglob("*.json"):
        if "original24_main" not in str(path) or problem not in str(path):
            continue
        text = read_json(path)
        for item in (text if isinstance(text, list) else [text]):
            if isinstance(item, dict) and item.get("plan_id"):
                found[item["plan_id"]] = (item.get("metrics") or item).get("term_balanced_relative_residual")
    return found


def score(output):
    values, table = frozen_errors()
    ok = lambda v: v is not None and v <= 1e-2
    rows = []
    for problem, errors in values.items():
        names = aliases(problem)
        row = {"problem": problem, "pool_has_pass": any(ok(errors.get(p)) for p in names.values()),
               "passing": sum(ok(errors.get(p)) for p in names.values()), "original": ok(float(table[problem]["blind_selected_metric_value"]))}
        for arm in ("with", "without"):
            path = output / f"{arm}__{problem}.json"
            if path.is_file():
                chosen = read_json(path)["selection"]["selected_candidate_id"]
                row[f"{arm}_plan"] = names.get(chosen)
                row[f"{arm}_error"] = errors.get(names.get(chosen))
                row[arm] = ok(row[f"{arm}_error"])
        rows.append(row)
    print("pools with a passing candidate", sum(r["pool_has_pass"] for r in rows), "original selection", sum(r["original"] for r in rows),
          {arm: sum(bool(r.get(arm)) for r in rows) for arm in ("with", "without") if any(arm in r for r in rows)},
          "expected for a random pick", round(sum(r["passing"] / 5 for r in rows), 1))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "selection_scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("evidence", "test", "run", "score"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--problem", action="append")
    parser.add_argument("--output", type=Path, default=WORK / "runs/original24_reselection")
    options = parser.parse_args()
    if options.command == "evidence":
        evidence(options.problem or list(requests()), options.workers)
    elif options.command == "test":
        test()
    elif options.command == "score":
        score(options.output)
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("Configure OPENAI_API_KEY first")
        run(options.workers, runner.request_provider, options.output)


if __name__ == "__main__":
    main()
