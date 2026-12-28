"""Budget-matched real-time pilot and experiment runner for the revision panel."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from case_protocol import checked_output, public_task, score
from selection_evidence import agreement, candidate_evidence, identical_groups, make_coarse_plan


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
V1 = ROOT / "AutoNumerics_V1/release/implementation"
V2 = ROOT / "AutoNumerics_V2/src"
sys.path[:0] = [str(V1 / name) for name in ("main_pipeline", "ablations", "blind_evaluator")] + [str(V2)]

import coder_agent_v3_robust as coder
import critic_agent_v2 as critic
import formulator_v3 as formulator
import llm_utils
import plan_selector_v2 as selector
import plan_selector_ablation as selector_ablation
import planner_agent_v2 as planner
import planner_agent_ablation as planner_ablation
from blind_evaluator.agent_blind_evaluator import evaluate_bundle
from blind_evaluator.sanitize_inputs import assert_no_oracle_leakage
from plan_evaluator import evaluate_plans
from pde_spec_sanitizer import strip_evaluator_only_solution_data
from autonumerics_v2.compat_v1_runtime.execution import extract_python_source


def expansion_diagnostics(problem_id, directory):
    from autonumerics_v2.ir import ProvenanceRecord, ProvenanceSource
    from autonumerics_v2.single_problem_integration.adapters import (
        build_problem_ir, infer_problem_semantics, sanitize_formulated_spec,
    )
    from autonumerics_v2.single_problem_integration.evidence import build_candidate_graph, build_graph_contract
    from autonumerics_v2.single_problem_integration.oracle_free_diagnostics import evaluate_public_diagnostics
    from autonumerics_v2.verification import EvidenceContext

    request = json.loads((directory / "request.json").read_text())
    try:
        spec = sanitize_formulated_spec(request["spec"], problem_id=problem_id)
        problem = build_problem_ir(spec, problem_id=problem_id)
        semantics = infer_problem_semantics(problem, spec)
        graph, discretization = build_candidate_graph(problem, request["plan"], public_spec=spec,
                                                     source=(directory / "solver.py").read_text())
        contract = build_graph_contract(graph, discretization)
        context = EvidenceContext(graph_id=graph.graph_id, candidate_id=directory.name,
                                  node_ids=(discretization.node_id,),
                                  obligation_ids=tuple(item.obligation_id for item in contract.obligations),
                                  probe_id="expansion_selected_output", source_artifact_ids=("solver_output",),
                                  provenance=(ProvenanceRecord(source=ProvenanceSource.EXECUTION,
                                      created_by="revision_runner", source_ref="solver_output.npz"),))
        result = evaluate_public_diagnostics(context=context, problem=problem, semantics=semantics,
                                             public_spec=spec, output_npz=str(directory/"solver_output.npz"))
        save_json(directory / "independent_diagnostics.json", {"status": dict(result.status),
                  "records": [item.to_dict() for item in result.records]})
        return {"covered": bool(result.records), "status": dict(result.status)}
    except (ValueError, KeyError, TypeError, IndexError) as error:
        return {"covered": False, "status": "unsupported", "reason": str(error)[:300]}


class BudgetExhausted(Exception):
    pass


class InfrastructureError(Exception):
    pass


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def request_provider(payload):
    url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"}
    for variable, header in (("OPENAI_PROJECT", "OpenAI-Project"), ("OPENAI_ORG_ID", "OpenAI-Organization")):
        if os.environ.get(variable):
            headers[header] = os.environ[variable]
    request = Request(f"{url}/chat/completions", json.dumps(payload).encode(), headers)
    with urlopen(request, timeout=150) as response:
        return json.load(response), response.headers.get("x-request-id")


class Budget:
    def __init__(self, args, directory, provider=request_provider):
        self.args = args
        self.directory = directory
        self.provider = provider
        self.used = 0
        self.calls = []
        self.stage = "unassigned"
        self.stop = None
        self.task = None
        self.problem_id = None
        self.evidence_seconds = 0.0
        self.reused_reruns = 0

    def record(self, **fields):
        self.calls.append({"stage": self.stage, **fields})
        save_json(self.directory / "api_usage.json", self.calls)

    def call(self, messages, *, response_format=None, max_tokens=5500, temperature=None):
        if self.stop is not None:
            raise self.stop
        # Half the UTF-8 byte count plus chat overhead: above the token count of English, code and JSON
        # (about 2.5-4 bytes per token) without a model tokenizer; the provider-reported usage is what is billed.
        estimated = sum(len(item["content"].encode()) // 2 + 16 for item in messages) + 128
        available = min(max_tokens, self.args.tokens - self.used - estimated)
        if available < 128:
            self.stop = BudgetExhausted("Insufficient budget for next complete request")
            raise self.stop
        payload = {"model": self.args.model, "messages": messages}
        if llm_utils._is_openai_reasoning_model(self.args.model):
            payload["max_completion_tokens"] = available
        else:
            payload.update(temperature=self.args.temperature if temperature is None else temperature,
                           max_tokens=available)
        if response_format:
            payload["response_format"] = response_format
        start = time.monotonic()
        try:
            data, request_id = self.provider(payload)
        except HTTPError as error:
            self.record(status=f"http_{error.code}", seconds=time.monotonic()-start,
                        retry_after_seconds=error.headers.get("Retry-After"))
            self.stop = InfrastructureError(f"API HTTP {error.code}")
            raise self.stop from error
        except (OSError, URLError, ValueError) as error:
            self.record(status="transport_or_invalid_response", seconds=time.monotonic()-start)
            self.stop = InfrastructureError(type(error).__name__)
            raise self.stop from error
        usage = data.get("usage") or {}
        if not all(name in usage for name in ("prompt_tokens", "completion_tokens", "total_tokens")):
            self.record(status="usage_missing", request_id=request_id, seconds=time.monotonic()-start)
            self.stop = InfrastructureError("Provider response lacked token usage")
            raise self.stop
        self.used += int(usage["total_tokens"])
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        cost, tariff = llm_utils._estimate_cost_usd(
            "openai", self.args.model, usage["prompt_tokens"], usage["completion_tokens"],
            cached_input_tokens=cached)
        self.record(status="ok", request_id=request_id, seconds=time.monotonic()-start,
                    input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                    cached_input_tokens=cached, total_tokens=usage["total_tokens"],
                    estimated_cost_usd=cost, pricing_key=tariff, returned_model=data.get("model"))
        if self.used > self.args.tokens:
            self.stop = BudgetExhausted("Provider-reported token count exceeded the cap")
            raise self.stop
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise InfrastructureError("Provider response lacked assistant content") from error
        with (self.directory / "api_responses.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"call": len(self.calls), "stage": self.stage, "request_id": request_id,
                                     "finish_reason": data["choices"][0].get("finish_reason"),
                                     "content": content}, ensure_ascii=False) + "\n")
        return content


active_budget = ContextVar("active_budget")


def stage_call(system_prompt, user_prompt, model, *, response_format=None, max_tokens=5500, **_kwargs):
    budget = active_budget.get()
    if budget.stage in {"coder", "critic"} and budget.task:
        user_prompt += f"\n{OUTPUT_CONTRACT}\nPublic output conventions: {json.dumps(budget.task, ensure_ascii=False)}"
    return budget.call([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                       response_format=response_format, max_tokens=max_tokens)


for module in (llm_utils, formulator, planner, planner_ablation, selector, selector_ablation, coder, critic):
    module.call_llm = stage_call


def execute(directory, source, spec, plan, timeout, target):
    directory.mkdir()
    source = extract_python_source(source)
    (directory / "solver.py").write_text(source)
    save_json(directory / "request.json", {"spec": spec, "plan": plan, "timeout": timeout, "target_time": target})
    env = {name: os.environ[name] for name in ("PATH", "TMPDIR", "LD_LIBRARY_PATH") if name in os.environ}
    env.update(PYTHONPATH=str(V2), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    try:
        finished = subprocess.run([sys.executable, str(WORK / "solver_worker.py")], cwd=directory,
                                  env=env, capture_output=True, text=True, timeout=timeout+15)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": "Solver worker timeout", "runtime_seconds": timeout}
    if not (directory / "execution.json").exists():
        raise InfrastructureError(f"Solver worker failed: {finished.stderr[-600:]}")
    status = json.loads((directory / "execution.json").read_text())
    task = active_budget.get().task
    if status["status"] == "succeeded" and task:
        try:
            checked_output(task, directory / "solver_output.npz")
        except (ValueError, KeyError, TypeError) as error:
            status.update(status="failed", error=f"Public output format check failed: {error}")
            save_json(directory / "execution.json", status)
    return status


def run_key(source, spec, plan, target):
    """Content key of one solver execution: identical code, inputs and target time give identical output."""
    text = json.dumps([source, spec, plan, target], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def known_runs(attempt):
    """Map content key -> run directory for every succeeded execution already in this attempt."""
    found = {}
    for request in list(attempt.glob("*/request.json")) + list(attempt.glob("verification/*/request.json")):
        directory = request.parent
        execution = directory / "execution.json"
        if not execution.is_file() or not (directory / "solver.py").is_file():
            continue
        saved = json.loads(request.read_text())
        key = run_key((directory / "solver.py").read_text(), saved["spec"], saved["plan"], saved["target_time"])
        found.setdefault(key, directory)
    return found


def verification_rerun(run_dir, spec, budget, target):
    """Rerun the same code with a rescaled plan for self-convergence, reusing any identical earlier run.

    Reruns live under verification/ so they are not counted as solver attempts.
    """
    attempt = run_dir.parent
    root = attempt / "verification"
    root.mkdir(exist_ok=True)
    base = json.loads((run_dir / "execution.json").read_text()).get("runtime_seconds") or 0
    source = extract_python_source((run_dir / "solver.py").read_text())

    def rerun(label, plan, spec=spec, target=target, factor=1.0):
        key = run_key(source, spec, plan, target)
        existing = known_runs(attempt).get(key)
        if existing is not None:
            budget.reused_reruns += 1
            return json.loads((existing / "execution.json").read_text()), existing / "solver_output.npz"
        time_dependent = budget.task.get("target_time") is not None
        cost = max(1.0, factor) ** (len(budget.task["axes"]) + (2 if time_dependent else 0))
        timeout = min(budget.args.solver_timeout, max(15.0, 3*base*cost + 10))
        directory = root / key[:20]
        status = execute(directory, source, spec, plan, timeout, target)
        save_json(directory / "verification_of.json", {"candidate": run_dir.name, "level": label})
        return status, directory / "solver_output.npz"
    return rerun


def pool_evidence(task, budget, entries):
    """Evidence layers A+B+C for every candidate in a pool, then pairwise agreement."""
    started = time.monotonic()
    evidence = {}
    for entry in entries:
        rerun = verification_rerun(entry["run"], entry["spec"], budget, task["target_time"])
        evidence[entry["id"]] = candidate_evidence(budget.problem_id, task, entry["run"], entry["plan"], rerun)
    pairwise = agreement(budget.problem_id, task, {entry["id"]: entry["run"] / "solver_output.npz"
                                                   for entry in entries})
    for name, item in evidence.items():
        diagnostics = item["numerical_diagnostics"]
        if name in pairwise:
            diagnostics["available"]["cross_candidate_agreement"] = pairwise[name]
        else:
            diagnostics["missing"].append("cross_candidate_agreement")
    budget.evidence_seconds += time.monotonic() - started
    return evidence


OUTPUT_CONTRACT = (
    "Use NumPy for numerical code. Submit a numerical solve_pde(pde_spec, plan) function. "
    "Return dict u, coords, and for time-dependent tasks t with the exact target time as its last value. "
    "Format: coords is a dict mapping each listed axis name to a 1-D NumPy array, e.g. "
    "{'u': U, 'coords': {'x': x, 'y': y}} with U.shape == (len(x), len(y)) (ij indexing) for one field. "
    "Return the final physical field, ordered by the listed Cartesian axes. For multiple fields, stack "
    "fields on axis zero in the listed order. Each axis must cover the physical domain. Do not use a "
    "closed-form answer, a file, an external service, or a solver-reported residual as verification. "
    "Allowed imports: numpy, math, scipy.sparse, scipy.sparse.linalg, scipy.special. The sandbox rejects eval, exec, compile, "
    "open, __import__, and os/sys/subprocess/pathlib/pickle; "
    "write every coefficient, source term and boundary or initial formula directly as NumPy code. "
    "The plan must contain the integer grid sizes (e.g. Nx, Ny) and, for time-dependent tasks, Nt or dt, and "
    "solve_pde must read them from plan, and read the final time from pde_spec, so the harness can rerun the same "
    "code at other resolutions and times for reference-free verification."
)


def solver_spec(task):
    """pde_spec handed to solve_pde in the single-agent and one-shot arms: the task the model saw, plus aliases."""
    spec = {**task, "domain": {"bounds": task["bounds"]}, "final_time": task["target_time"]}
    if task["target_time"] is not None:
        spec["t_span"] = [task["initial_time"], task["target_time"]]
    return spec


def normalize_proposal(proposed, allowed):
    """Accept common spellings of the JSON reply; reject only replies that cannot be executed."""
    if not isinstance(proposed, dict):
        raise ValueError("Reply must be a JSON object with keys action, code and plan")
    action = str(proposed.get("action", "submit" if "submit" in allowed else "")).strip().lower()
    action = {"run": "test", "execute": "test", "final": "submit", "finish": "submit"}.get(action, action)
    if action not in allowed:
        raise ValueError(f"action must be one of {sorted(allowed)}")
    plan = proposed.get("plan")
    if not isinstance(plan, dict):
        plan = {"description": plan if isinstance(plan, str) else json.dumps(plan, default=str)}
    code = proposed.get("code")
    if action != "abstain" and (not isinstance(code, str) or "solve_pde" not in code):
        raise ValueError("code must be a string containing the full solve_pde function")
    return action, code, plan


def single_agent(task, directory, budget):
    spec = solver_spec(task)
    messages = [{"role": "system", "content": OUTPUT_CONTRACT +
                 " You are one numerical coding agent. You can get execution feedback and revise your method. "
                 "Reply as a JSON object with action (test, submit or abstain), code (a string with the full "
                 "solver), and plan (a JSON object describing the method). Test and submit execute "
                 "solve_pde(pde_spec, plan); pde_spec is the task JSON below with the same keys. When "
                 "submitting, return the full solver and plan."},
                {"role": "user", "content": json.dumps(task, ensure_ascii=False)}]
    execution_log, successful = [], []
    for index in range(1, budget.args.max_steps+1):
        budget.stage = "single_agent"
        response = budget.call(messages, response_format={"type": "json_object"})
        messages.append({"role": "assistant", "content": response})
        try:
            action, code, plan = normalize_proposal(json.loads(response), {"test", "submit", "abstain"})
            if action == "abstain":
                return "abstain", None, execution_log
            run = directory / f"candidate_{index}"
            status = execute(run, code, spec, plan, budget.args.solver_timeout, task["target_time"])
        except (KeyError, TypeError, ValueError) as error:
            status = {"status": "failed", "error": str(error), "runtime_seconds": 0}
            action = "test"
        execution_log.append(status)
        if action == "submit" and status["status"] == "succeeded":
            return "selected", run, execution_log
        feedback = {key: status.get(key) for key in ("status", "runtime_seconds", "output_metadata")}
        feedback["error"] = (status.get("error") or "")[-1400:]
        if status["status"] == "succeeded":
            successful.append({"id": run.name, "run": run, "plan": plan, "spec": spec})
            evidence = pool_evidence(task, budget, [successful[-1]])[run.name]
            if len(successful) > 1:
                compared = agreement(budget.problem_id, task, {e["id"]: e["run"]/"solver_output.npz" for e in successful})
                evidence["numerical_diagnostics"]["available"]["agreement_with_your_earlier_candidates"] = compared[run.name]
            feedback["public_numerical_diagnostics"] = evidence["numerical_diagnostics"]
        messages.append({"role": "user", "content": f"Numerical sandbox feedback: {json.dumps(feedback)}. "
                         "Diagnostics are reference-free (self-convergence reruns, public boundary/conservation checks). "
                         "You may revise or submit. No private evaluation has been run."})
    return "solver_failure", None, execution_log


_INSTABILITY = ("numerical instability", "overflow", "underflow", "invalid value", "divide by zero", "nan", "infinit")
_SHAPE = ("could not broadcast input array", "operands could not be broadcast", "broadcast together",
          "shape mismatch", "too many indices for array", "index out of bounds", "boolean index did not match")


def v1_error_message(status, timeout):
    """V1 run_with_critic 'smart error messages' given to the critic."""
    error = status.get("error") or ""
    text = error.lower()
    if status.get("status") == "timeout" or "exceeded" in text:
        return f"TimeoutError: Execution exceeded {timeout:g}s. Optimize loops."
    if "scalar" in text and "valueerror" in text:
        return f"Output Error: {error[-1200:]}\nPlease reshape 'u' to be an array."
    if any(token in text for token in _INSTABILITY):
        return f"Stability Error: {error[-1200:]}\nHint: Reduce time step (dt) or check CFL."
    if any(token in text for token in _SHAPE):
        return (f"Shape/Index Error: {error[-1200:]}\n"
                "Hint: Rebuild coarse-grid array sizes and boundary indexing carefully.")
    return error[-1400:]


def coarse_to_fine(candidate_id, plan, spec, task, directory, budget, executed):
    """V1 coarse-to-fine code generation: per restart round, fresh code -> coarse pre-check with critic
    repairs -> target-grid run with critic repairs (V1 defaults: 2 rounds, 4 coarse and 2 dense retries)."""
    args, model, target = budget.args, budget.args.model, task["target_time"]
    coarse_plan = make_coarse_plan(plan)
    for round_index in range(1, args.restarts + 1):
        budget.stage = "coder"
        source = coder.generate_solver_code(spec, plan, model=model)
        phases = (("coarse", coarse_plan, args.coarse_retries), ("dense", plan, args.dense_retries))
        passed = True
        for phase, phase_plan, retries in phases:
            passed = False
            for attempt in range(retries + 1):
                run = directory / f"{candidate_id}_r{round_index}_{phase}_{attempt}"
                status = execute(run, source, spec, phase_plan, args.solver_timeout, target)
                source = (run / "solver.py").read_text() if (run / "solver.py").is_file() else source
                executed.append({**status, "plan_id": candidate_id, "round": round_index, "phase": phase,
                                 "attempt": attempt})
                if status["status"] == "succeeded":
                    passed = True
                    break
                if attempt < retries:
                    budget.stage = "critic"
                    source = critic.debug_code(source, v1_error_message(status, args.solver_timeout),
                                               spec, phase_plan, model=model)
            if not passed:
                break
        if passed:
            return run, source
    return None, None


def deduplicate_plans(plans):
    """Same plan signature as V1 runner_single_prob.deduplicate_plans (scheme/order/time method)."""
    kept, dropped, seen = [], [], {}
    for plan in plans:
        spatial = plan.get("spatial_discretization") or {}
        timing = plan.get("time_stepping") or {}
        spatial = spatial if isinstance(spatial, dict) else {}
        timing = timing if isinstance(timing, dict) else {}
        signature = json.dumps([spatial.get("scheme"), spatial.get("order"), timing.get("method"),
                                timing.get("explicit_or_implicit"), timing.get("order")], default=str)
        if signature in seen:
            dropped.append({"plan_id": plan["plan_id"], "duplicate_of": seen[signature]})
            continue
        seen[signature] = plan["plan_id"]
        kept.append(plan)
    return kept, dropped


def one_shot_bok(task, directory, budget):
    """Budget-matched one-shot baseline: independent one-shot samples, no execution feedback, same blind selector."""
    spec = solver_spec(task)
    messages = [{"role": "system", "content": OUTPUT_CONTRACT +
                 " Write one complete numerical solver in a single attempt. You will not receive feedback. "
                 "Reply as a JSON object with code (a string with the full solver) and plan (a JSON object "
                 "describing the method). solve_pde(pde_spec, plan) receives the task JSON below as pde_spec."},
                {"role": "user", "content": json.dumps(task, ensure_ascii=False)}]
    executed, ready, public_candidates, sample_tokens, distinct = [], {}, [], [], []
    for index in range(1, budget.args.max_steps + 1):
        # Stop sampling while the shared cap still covers one more sample plus the final blind selection.
        next_sample = max(sample_tokens) if sample_tokens else budget.args.one_shot_estimate
        # Reserve the blind-selection tournament for one more distinct output: numerically identical outputs
        # are merged before the knockout (blind_select), so only distinct ones cost selector calls.
        reserve = budget.args.selection_reserve * tournament_calls(len(distinct) + 1)
        if budget.args.tokens - budget.used < next_sample + reserve:
            break
        budget.stage = "one_shot"
        before = budget.used
        response = budget.call(messages, response_format={"type": "json_object"})
        sample_tokens.append(budget.used - before)
        candidate_id = f"sample_{index:02}"
        run = directory / candidate_id
        try:
            _, code, plan = normalize_proposal(json.loads(response), {"submit"})
            status = execute(run, code, spec, plan, budget.args.solver_timeout, task["target_time"])
        except (KeyError, TypeError, ValueError) as error:
            plan, status = {}, {"status": "failed", "error": str(error), "runtime_seconds": 0}
        executed.append({**status, "sample": candidate_id})
        if status["status"] == "succeeded":
            ready[candidate_id] = run
            outputs = {cid: ready[cid] / "solver_output.npz" for cid in distinct + [candidate_id]}
            if all(candidate_id not in group or len(group) == 1
                   for group in identical_groups(budget.problem_id, task, outputs)):
                distinct.append(candidate_id)
            public_candidates.append({"blind_candidate_id": candidate_id, "plan": plan, "_spec": spec,
                                      "execution_metadata": {"status": status["status"],
                                      "solver_seconds": status["runtime_seconds"],
                                      "output_shape": status["output_metadata"]["u_shape"]}})
    save_json(directory / "one_shot_samples.json", {"samples": len(sample_tokens), "sample_tokens": sample_tokens,
              "succeeded": list(ready), "distinct_outputs": distinct})
    if not ready:
        return "solver_failure", None, executed
    return blind_select(task, directory, budget, public_candidates, ready, executed)


POOL = 5  # The multi-agent selector compares at most top-5 candidates; every selector call uses the same limit.


def tournament_calls(count):
    calls, remaining = 0, count
    while remaining > POOL:
        remaining = -(-remaining // POOL)
        calls += remaining
    return calls + 1


def select_once(task, budget, items, evidence, label):
    """One blind-evaluator call over at most POOL candidates. Returns (winner id or None, record)."""
    aliases = {f"candidate_{chr(65 + index)}": item["blind_candidate_id"] for index, item in enumerate(items)}
    reverse = {internal: alias for alias, internal in aliases.items()}
    bundle = {"problem_id": "public_case", "problem_specification": task,
              "candidates": [{**{k: v for k, v in item.items() if k != "_spec"},
                              **evidence[item["blind_candidate_id"]],
                              "blind_candidate_id": reverse[item["blind_candidate_id"]]} for item in items]}
    correction = []
    output_cap = 1500 + 1200 * len(items)  # about 1k output tokens of scores and evidence per candidate

    def request_blind(system_prompt, user_payload, temperature=0.0, **_):
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)}] + correction
        return budget.call(messages, response_format={"type": "json_object"}, temperature=temperature,
                           max_tokens=output_cap)

    errors = []
    budget.stage = "blind_selection"
    for _attempt in range(2):
        try:
            selection = evaluate_bundle(bundle, model=budget.args.model, requester=request_blind)
            break
        except (ValueError, RuntimeError) as error:
            errors.append(str(error)[:300])
            correction = [{"role": "user", "content": f"Your previous reply was invalid: {error}. Use exactly the "
                           f"candidate aliases {sorted(aliases)}, rank each exactly once, and follow required_response."}]
    else:
        return "failure", {"label": label, "aliases": aliases, "errors": errors}
    record = {**selection, "label": label, "aliases": aliases, "invalid_replies": errors}
    if selection["abstain"]:
        return None, record
    return aliases[selection["selected_candidate_id"]], record


def blind_select(task, directory, budget, public_candidates, ready, executed):
    """Blind selection with A+B+C evidence. Pools larger than POOL (one-shot sampling) are first reduced to
    one representative per group of numerically identical outputs, then selected in a knockout of groups of
    at most POOL candidates using the same selector, prompt and evidence."""
    evidence = pool_evidence(task, budget, [{"id": item["blind_candidate_id"], "run": ready[item["blind_candidate_id"]],
                                             "plan": item["plan"], "spec": item["_spec"]} for item in public_candidates])
    by_id = {item["blind_candidate_id"]: item for item in public_candidates}
    groups = identical_groups(budget.problem_id, task,
                              {cid: ready[cid] / "solver_output.npz" for cid in by_id}) if len(by_id) > POOL else \
        [[cid] for cid in by_id]
    for group in groups:
        if len(group) > 1:
            evidence[group[0]]["numerical_diagnostics"]["available"]["other_candidates_with_identical_output"] = (
                len(group) - 1)
    save_json(directory / "selection_evidence.json", {"evidence": evidence, "identical_output_groups": groups})
    contenders = [by_id[group[0]] for group in groups]
    rounds = []
    round_index = 0
    while True:
        round_index += 1
        chunks = [contenders[i:i+POOL] for i in range(0, len(contenders), POOL)]
        winners = []
        for index, chunk in enumerate(chunks, 1):
            if len(chunks) == 1 or len(chunk) > 1:
                winner, record = select_once(task, budget, chunk, evidence, f"round{round_index}_group{index}")
                rounds.append(record)
                if winner == "failure":
                    save_json(directory / "blind_selection.json", {"rounds": rounds, "groups": groups})
                    return "selection_failure", None, executed
            else:
                winner = chunk[0]["blind_candidate_id"]  # a lone candidate advances without a call
            if winner is not None:
                winners.append(by_id[winner])
        if len(chunks) == 1:
            final = winners[0]["blind_candidate_id"] if winners else None
            break
        if not winners:
            final = None
            break
        contenders = winners
    save_json(directory / "blind_selection.json", {"rounds": rounds, "identical_output_groups": groups,
                                                   "selected": final, "selector_calls": len(rounds)})
    if final is None:
        return "abstain", None, executed
    return "selected", ready[final], executed


def multi_agent(task, directory, budget, condition):
    model = budget.args.model
    use_gate = condition != "no_deterministic_gate"
    guidance = condition != "no_selector_guidance"
    budget.stage = "formulator"
    spec = strip_evaluator_only_solution_data(formulator.formulate_problem(task["description"], model=model))
    spec.update(description=task["description"], final_time=task["target_time"])
    if task["target_time"] is not None:
        spec["t_span"] = [task["initial_time"], task["target_time"]]
    spec = strip_evaluator_only_solution_data(spec)
    budget.stage = "planner"
    plans = planner_ablation.generate_plans_ablation(
        spec, num_plans=budget.args.plans, model=model, auto_retrieve_context=True,
        include_stability_spec=condition != "no_planner_guidance", max_retries=1)
    plans = [strip_evaluator_only_solution_data(plan) for plan in plans if isinstance(plan, dict)]
    if not plans:
        return "solver_failure", None, []
    for index, plan in enumerate(plans, 1):
        plan["plan_id"] = f"plan_{index:02}"
        if task["target_time"] is not None and isinstance(plan.get("time_stepping"), dict):
            plan["time_stepping"]["t_final"] = task["target_time"]
    raw_plan_count = len(plans)
    plans, dedup_dropped = deduplicate_plans(plans)
    evaluations = evaluate_plans(spec, plans)
    gate = {item["plan_id"]: item["verdict"] for item in evaluations}
    budget.stage = "plan_scorer"
    scorer_prompt = selector_ablation._build_scorer_system(include_stability_awareness=guidance)
    scores = selector._loads_selector_json(stage_call(scorer_prompt, json.dumps({
        "pde_spec": spec, "plans": plans, "plan_evaluations": evaluations,
    }), model), expected="list")
    rank = {item["plan_id"]: float(item["score"]) for item in scores if isinstance(item, dict)}
    ordered = sorted(plans, key=lambda item: rank.get(item["plan_id"], -1), reverse=True)
    allowed = [plan for plan in ordered if gate[plan["plan_id"]] != "reject"]
    dispatched = (allowed or ordered) if use_gate else ordered
    selected_plans = dispatched[:budget.args.candidates]
    save_json(directory / "plans.json", {"raw_plan_count": raw_plan_count, "dedup_dropped": dedup_dropped,
              "plans": plans, "plan_evaluations": evaluations, "scorer_guidance": guidance,
              "gate_enabled": use_gate, "all_rejected_fallback": use_gate and not allowed,
              "dispatched": [item["plan_id"] for item in selected_plans]})
    executed = []
    ready = {}
    public_candidates = []
    for plan in selected_plans:
        candidate_id = plan["plan_id"]
        run, source = coarse_to_fine(candidate_id, plan, spec, task, directory, budget, executed)
        if run is not None:
            ready[candidate_id] = run
            status = json.loads((run / "execution.json").read_text())
            public_candidates.append({"blind_candidate_id": candidate_id, "plan": plan, "_spec": spec,
                                      "execution_metadata": {"status": status["status"],
                                      "solver_seconds": status["runtime_seconds"],
                                      "output_shape": status["output_metadata"]["u_shape"]}})
    if not ready:
        return "solver_failure", None, executed
    return blind_select(task, directory, budget, public_candidates, ready, executed)


def run_job(row, args, provider=request_provider):
    parent = args.output / row["job_id"]
    parent.mkdir(exist_ok=True)
    previous = sorted(parent.glob("attempt_*/result.json"))
    if previous:
        old = json.loads(previous[-1].read_text())
        if old["status"] != "infrastructure_error" or not args.retry_infrastructure:
            return row["job_id"], old["status"], "existing"
    attempt = parent / f"attempt_{len(list(parent.glob('attempt_*')))+1:03}"
    attempt.mkdir()
    started = time.monotonic()
    ended = None
    budget = Budget(args, attempt, provider)
    token = active_budget.set(budget)
    executed = []
    result = {**row, "model": args.model, "token_cap": args.tokens, "temperature": args.temperature,
              "replicate_id": int(row["trial"]), "provider_seed_supported": False}
    try:
        expansion = row["phase"] == "expansion"
        if expansion:
            review = args.expansion_tasks[row["problem_id"]]
            if review["state"] == "unsupported":
                result.update(status="unsupported_problem_spec", error=review["reason"],
                              token_total=0, api_calls=0, execution_success=False)
                save_json(attempt / "result.json", result)
                return row["job_id"], result["status"], "new"
            task = {k: v for k, v in review.items() if k not in {"state", "reason"}}
        else:
            task = public_task(row["problem_id"])
        budget.task = task
        budget.problem_id = row["problem_id"]
        public_string = json.dumps(task, ensure_ascii=False, sort_keys=True)
        result["public_task_sha256"] = hashlib.sha256(public_string.encode()).hexdigest()
        save_json(attempt / "public_task.json", task)
        condition = row["condition"]
        if condition == "single_agent":
            status, selected, executed = single_agent(task, attempt, budget)
        elif condition == "one_shot_bok":
            status, selected, executed = one_shot_bok(task, attempt, budget)
        else:
            status, selected, executed = multi_agent(task, attempt, budget, condition)
        ended = time.monotonic()
        result["status"] = status
        result["execution_success"] = any(item["status"] == "succeeded" for item in executed)
        if selected is not None:
            code = selected / "solver.py"
            result["selected_solver"] = str(code.relative_to(attempt))
            result["selected_code_sha256"] = hashlib.sha256(code.read_bytes()).hexdigest()
            save_json(attempt / "selection_lock.json", {"solver": result["selected_solver"],
                      "code_sha256": result["selected_code_sha256"], "token_total": budget.used})
            if expansion:
                result["status"] = "selected_reference_unavailable"
                result["public_diagnostics"] = expansion_diagnostics(row["problem_id"], selected)
            else:
                try:
                    evaluation = score(row["problem_id"], selected / "solver_output.npz")
                except (ValueError, KeyError) as error:
                    evaluation = {"passed": False, "invalid_output": str(error)}
                result["private_evaluation_seconds"] = time.monotonic()-ended
                result["private_evaluation"] = evaluation
                result["status"] = "pass" if evaluation["passed"] else "quality_fail"
    except BudgetExhausted as error:
        result.update(status="budget_exhausted", error=str(error))
    except InfrastructureError as error:
        result.update(status="infrastructure_error", error=str(error))
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        result.update(status="pipeline_failure", error=str(error)[:700])
    finally:
        active_budget.reset(token)
    if isinstance(budget.stop, BudgetExhausted):
        result.update(status="budget_exhausted", error=str(budget.stop))
    elif isinstance(budget.stop, InfrastructureError):
        result.update(status="infrastructure_error", error=str(budget.stop))
    costs = [call.get("estimated_cost_usd") for call in budget.calls if call["status"] == "ok"]
    recorded_executions = [json.loads(path.read_text()) for path in attempt.glob("*/execution.json")]
    plans_path = attempt / "plans.json"
    if plans_path.is_file():
        screening = json.loads(plans_path.read_text())
        result.update(raw_plans=screening.get("raw_plan_count"), planned_candidates=len(screening["plans"]), dispatched_candidates=len(screening["dispatched"]),
                      rule_rejected_candidates=sum(item["verdict"] == "reject" for item in screening["plan_evaluations"]),
                      all_rejected_fallback=screening["all_rejected_fallback"])
    result.update(token_total=budget.used, input_tokens=sum(call.get("input_tokens", 0) for call in budget.calls),
                  output_tokens=sum(call.get("output_tokens", 0) for call in budget.calls), api_calls=len(budget.calls),
                  estimated_cost_usd=sum(costs) if costs and None not in costs else None,
                  wall_seconds=(ended or time.monotonic())-started,
                  solver_seconds=sum(item.get("runtime_seconds", 0) for item in recorded_executions),
                  execution_success=any(item["status"] == "succeeded" for item in recorded_executions),
                  solver_attempts=len(recorded_executions),
                  solver_attempt_successes=sum(item["status"] == "succeeded" for item in recorded_executions),
                  candidate_executions=executed or recorded_executions,
                  api_seconds=sum(call["seconds"] for call in budget.calls),
                  selection_evidence_seconds=budget.evidence_seconds,
                  verification_reruns=len(list(attempt.glob("verification/*/execution.json"))),
                  verification_reruns_reused=budget.reused_reruns)
    save_json(attempt / "result.json", result)
    return row["job_id"], result["status"], "new"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=WORK / "config/jobs.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "main", "ablation", "expansion"), required=True)
    parser.add_argument("--expansion-review", type=Path, default=WORK/"config/expansion_review.json")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4.1-2025-04-14"))
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--plans", type=int, default=10, help="Raw planner plans (V1 submission: 10)")
    parser.add_argument("--candidates", type=int, default=5, help="Dispatched candidates (V1 submission: top 5)")
    parser.add_argument("--restarts", type=int, default=2, help="Fresh code-generation rounds per plan (V1: 2)")
    parser.add_argument("--coarse-retries", type=int, default=4, help="Critic repairs on the coarse pre-check (V1: 4)")
    parser.add_argument("--dense-retries", type=int, default=2, help="Critic repairs on the target grid (V1: 2)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Solver-execution cap for single_agent and one_shot_bok; default equals the multi-agent "
                             "maximum candidates x restarts x (coarse_retries + dense_retries + 2)")
    parser.add_argument("--selection-reserve", type=int, default=12000,
                        help="Tokens one_shot_bok reserves per blind-selector call (pilot 2026-12-20: max 8.7k "
                             "per 5-candidate call over 15 calls)")
    parser.add_argument("--one-shot-estimate", type=int, default=6000,
                        help="Token estimate for the first one-shot sample before any is observed")
    parser.add_argument("--solver-timeout", type=float, default=120, help="Seconds per solver execution (V1: 120)")
    parser.add_argument("--problem", action="append")
    parser.add_argument("--retry-infrastructure", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    with args.manifest.open() as file:
        rows = [row for row in csv.DictReader(file) if row["phase"] == args.phase
                and (not args.problem or row["problem_id"] in args.problem)]
    if not rows or args.workers < 1 or args.tokens < 1:
        parser.error("A nonempty phase and positive worker and token limits are required")
    execution_cap = args.candidates * args.restarts * (args.coarse_retries + args.dense_retries + 2)
    if args.max_steps is None:
        args.max_steps = execution_cap
    if args.max_steps != execution_cap:
        parser.error("Set max-steps to candidates x restarts x (coarse_retries + dense_retries + 2) so all arms "
                     "share the solver-execution cap")
    if args.list:
        print(f"{len(rows)} {args.phase} tasks")
        return
    if args.phase == "expansion":
        args.expansion_tasks = json.loads(args.expansion_review.read_text())
        for row in rows:
            item = args.expansion_tasks.get(row["problem_id"], {})
            state = item.get("state")
            if state == "unsupported" and item.get("reason"):
                continue
            if state != "approved" or not all(item.get(name) for name in ("description", "axes", "bounds", "field_order")):
                parser.error(f"Complete the expansion protocol review for {row['problem_id']}")
            try:
                assert_no_oracle_leakage(item, label=row["problem_id"])
            except ValueError as error:
                parser.error(str(error))
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Configure OPENAI_API_KEY on the server before using the realtime runner")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / ".runner.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        parser.error(f"Another process is using {args.output}. Check {lock / 'pid'} before restarting")
    try:
        (lock / "pid").write_text(str(os.getpid()))
        config = {name: getattr(args, name) for name in (
            "model", "tokens", "temperature", "plans", "candidates", "restarts", "coarse_retries", "dense_retries",
            "max_steps", "solver_timeout",
            "selection_reserve", "one_shot_estimate")}
        config.update(python=platform.python_version(), platform=platform.platform(),
                      manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
        frozen = args.output / "run_config.json"
        if frozen.exists() and json.loads(frozen.read_text()) != config:
            parser.error("Results directory already belongs to a different frozen configuration")
        save_json(frozen, config)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, row, args) for row in rows]
            for future in as_completed(futures):
                print(*future.result(), flush=True)
    finally:
        (lock / "pid").unlink(missing_ok=True)
        lock.rmdir()


if __name__ == "__main__":
    main()
