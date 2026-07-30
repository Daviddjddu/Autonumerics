# plan_selector.py

import os
import re
import json
from typing import Any, Dict, List
from llm_utils import call_llm, get_model_for_stage
from pde_spec_sanitizer import strip_evaluator_only_solution_data

PLAN_SCORER_SYSTEM = r'''
You are an expert in numerical PDEs and scientific computing.

Context:
The scoring criteria below reflect standard, well-established numerical
analysis principles (stability, consistency, efficiency), not empirical tuning.

Task:
Given (1) a PDE specification pde_spec, (2) a list of candidate solver plans,
and optionally (3) LLM-generated problem/plan features,
and optionally (4) retrieved numerical-method context,
and optionally (5) structured pre-execution plan_evaluations,
assign a numeric score to EACH plan, reflecting your expectation of:
- stability/robustness for the PDE type and BC/IC,
- accuracy (order + resolution),
- efficiency (computational cost),
- overall suitability.

Return EXACTLY a JSON list of objects:
[
  {"plan_id": "...", "score": <number 0..100>, "rationale": "<1-3 sentences>"},
  ...
]

Rules:
- Higher score = better.
- If the PDE seems stiff or diffusion-dominated, prefer stable implicit/Crank–Nicolson-type approaches.
- If the PDE is advection-dominated, prefer upwind/WENO/TVD-type spatial schemes.
- Penalize extremely expensive plans unless accuracy gain is justified.
- You may use the provided feature_info if available.
- If plan_evaluations are provided, treat them as the primary pre-execution technical assessment. Prefer accept/accept_with_modification plans over rejected plans unless there is a compelling reason.
- If retrieved_context is provided, use it to make the scoring more literature-grounded, especially for stability and method suitability.
- Do NOT output any extra text.
'''

PLAN_SELECTOR_SYSTEM = r'''
You are an expert in numerical PDEs and scientific computing.

Task:
Given
(1) a structured PDE problem description and
(2) a list of evaluated solver plans with error metrics and runtime,
and optionally (3) retrieved numerical-method context,

select the most appropriate solver plan by balancing accuracy and efficiency.

Evaluation principles:
- If any plan that violates basic stability/accuracy principles (e.g., explicit method with very large dt for a diffusion problem), discard it regardless of other metrics.
- If any plan contains inappropriate boundary conditions, domain or discretization, for the PDE type, discard it.
- Rule out plans that are obviously inconsistent or violate numerical sanity (e.g., time step must not exceed theoretical stability limits).
- When an analytic solution is available, prioritize smaller relative L2 error.
- When no analytic solution is available, prioritize smaller residual errors
  (both absolute residual error and relative residual error).
- Prefer faster runtime when accuracy is comparable.
- A moderately slower method is acceptable if it is significantly more accurate.
- Compare only metrics that are present for a given plan.
- If retrieved_context is provided, use it to support stability-aware and method-aware judgment.

Output JSON ONLY in the following format:

{
  "best_plan_id": "...",
  "reasoning": "...",
  "ranking": [
    {"plan_id": "...", "rank": 1},
    {"plan_id": "...", "rank": 2}
  ]
}

Rules:
- rank = 1 must correspond to best_plan_id.
- Do not hallucinate plans or metrics.
- Do not output any extra text.
'''


def _normalize_selector_decision(decision: Dict[str, Any], valid_plan_ids: List[str]) -> Dict[str, Any]:
    if not isinstance(decision, dict):
        raise ValueError("Selector response is not a JSON object.")

    valid_ids = [pid for pid in valid_plan_ids if pid is not None]
    if not valid_ids:
        raise ValueError("No valid plan IDs supplied to selector normalization.")

    best_plan_id = decision.get("best_plan_id")
    if best_plan_id not in valid_ids:
        best_plan_id = valid_ids[0]

    raw_ranking = decision.get("ranking", [])
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []

    if isinstance(raw_ranking, list):
        for item in raw_ranking:
            if not isinstance(item, dict):
                continue
            plan_id = item.get("plan_id")
            if plan_id in valid_ids and plan_id not in seen:
                seen.add(plan_id)
                normalized.append({"plan_id": plan_id, "rank": len(normalized) + 1})

    if best_plan_id in valid_ids:
        normalized = [{"plan_id": best_plan_id, "rank": 1}] + [
            {"plan_id": item["plan_id"], "rank": idx + 1}
            for idx, item in enumerate(normalized)
            if item["plan_id"] != best_plan_id
        ]
        seen = {item["plan_id"] for item in normalized}

    for plan_id in valid_ids:
        if plan_id not in seen:
            normalized.append({"plan_id": plan_id, "rank": len(normalized) + 1})

    decision["best_plan_id"] = best_plan_id
    decision["reasoning"] = str(decision.get("reasoning", "")).strip()
    decision["ranking"] = normalized
    return decision


def _json_object_response_format(model: str) -> dict[str, str] | None:
    if model.lower().startswith(("gpt", "o1", "o3", "o4")):
        return {"type": "json_object"}
    return None


def _write_debug_response(debug_dir: str | None, filename: str, text: str) -> None:
    if not debug_dir:
        return
    try:
        os.makedirs(debug_dir, exist_ok=True)
        with open(os.path.join(debug_dir, filename), "w", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        pass


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    if "```" in text:
        text = re.sub(r"```[a-zA-Z0-9_-]*", "", text).replace("```", "")
    return text.strip()


def _extract_json_payload(text: str, *, expected: str) -> str:
    text = _strip_json_fences(text)
    if expected == "list":
        start, end = text.find("["), text.rfind("]")
    elif expected == "object":
        start, end = text.find("{"), text.rfind("}")
    else:
        start_candidates = [idx for idx in (text.find("["), text.find("{")) if idx >= 0]
        start = min(start_candidates) if start_candidates else -1
        end = max(text.rfind("]"), text.rfind("}"))
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Model response does not contain a JSON {expected}.")
    return text[start:end + 1]


def _escape_invalid_json_backslashes(text: str) -> str:
    # LLMs sometimes emit LaTeX-style text such as "\Omega" or set-minus
    # notation "\ " inside JSON strings. JSON only allows a small set of
    # backslash escapes, so preserve the literal backslash by doubling it.
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)


def _loads_selector_json(resp_str: str, *, expected: str) -> Any:
    json_text = _extract_json_payload(resp_str, expected=expected)
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        return json.loads(_escape_invalid_json_backslashes(json_text))


def _repair_selector_json_response(
    *,
    invalid_json: str,
    parse_error: Exception,
    expected: str,
    model: str,
) -> Any:
    if expected == "list":
        target = 'a valid JSON object with one key "scores", whose value is the repaired list'
    else:
        target = "a valid JSON object"
    repair_system = (
        "You repair malformed JSON from a numerical PDE plan selector. "
        f"Return only {target}. Do not change technical content except as needed to make JSON syntactically valid."
    )
    repair_prompt = (
        f"The response failed JSON parsing with error:\n{parse_error}\n\n"
        f"Expected JSON kind: {expected}\n\nMalformed response:\n{invalid_json}"
    )
    repaired = call_llm(
        repair_system,
        repair_prompt,
        model=model,
        response_format=_json_object_response_format(model),
    )
    repaired_payload = _loads_selector_json(repaired, expected="object")
    if expected == "list":
        if isinstance(repaired_payload, dict) and isinstance(repaired_payload.get("scores"), list):
            return repaired_payload["scores"]
        if isinstance(repaired_payload, dict) and isinstance(repaired_payload.get("plans"), list):
            return repaired_payload["plans"]
    return repaired_payload


def _parse_selector_json_response(
    resp_str: str,
    *,
    expected: str,
    model: str,
    debug_dir: str | None = None,
    debug_prefix: str = "selector",
) -> Any:
    _write_debug_response(debug_dir, f"{debug_prefix}_raw_response.txt", resp_str)
    try:
        return _loads_selector_json(resp_str, expected=expected)
    except Exception as first_error:
        _write_debug_response(debug_dir, f"{debug_prefix}_parse_error.txt", str(first_error))
        repaired = _repair_selector_json_response(
            invalid_json=resp_str,
            parse_error=first_error,
            expected=expected,
            model=model,
        )
        _write_debug_response(debug_dir, f"{debug_prefix}_repaired_response.json", json.dumps(repaired, indent=2))
        return repaired


def _compact_pde_spec_for_selector(pde_spec: Dict[str, Any]) -> Dict[str, Any]:
    source_data = {}
    for key in ("source_terms", "source_term", "forcing", "forcing_term", "rhs"):
        value = pde_spec.get(key)
        if value is None:
            continue
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                if subkey not in source_data:
                    source_data[subkey] = subvalue
                else:
                    source_data[f"{key}_{subkey}"] = subvalue
        else:
            source_data[key] = value
    return strip_evaluator_only_solution_data({
        "id": pde_spec.get("id"),
        "description": pde_spec.get("description"),
        "family": pde_spec.get("family"),
        "equation_type": pde_spec.get("equation_type"),
        "governing_equation": pde_spec.get("governing_equation"),
        "dimension": pde_spec.get("dimension", pde_spec.get("spatial_dimension")),
        "time_dependent": pde_spec.get("time_dependent"),
        "linear": pde_spec.get("linear"),
        "stiff": pde_spec.get("stiff"),
        "order": pde_spec.get("order"),
        "boundary_conditions": pde_spec.get("boundary_conditions"),
        "initial_condition": pde_spec.get("initial_condition"),
        "domain": pde_spec.get("domain"),
        "parameters": pde_spec.get("parameters"),
        "t_span": pde_spec.get("t_span", pde_spec.get("time_span")),
        "final_time": pde_spec.get("final_time"),
        "pdebench_source": pde_spec.get("pdebench_source"),
        "source_terms": source_data or None,
        "problem_features": pde_spec.get("problem_features"),
    })


def _compact_feature_info(feature_info: Dict[str, Any] | None, pde_spec: Dict[str, Any]) -> Dict[str, Any] | None:
    if not feature_info:
        return None
    compact = {
        "problem_features": feature_info.get("problem_features"),
        "plan_features": feature_info.get("plan_features"),
    }
    if compact.get("problem_features") == pde_spec.get("problem_features"):
        compact["problem_features"] = []
    if not compact.get("problem_features") and not compact.get("plan_features"):
        return None
    return strip_evaluator_only_solution_data(compact)


def _compact_plans_for_scoring(plans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "plan_id": plan.get("plan_id"),
            "description": plan.get("description"),
            "literature_reference": plan.get("literature_reference"),
            "spatial_discretization": plan.get("spatial_discretization"),
            "time_stepping": plan.get("time_stepping"),
        }
        for plan in plans
    ]


def _compact_plan_evaluations(plan_evaluations: List[Dict[str, Any]] | None) -> List[Dict[str, Any]] | None:
    if not plan_evaluations:
        return None
    compacted: list[dict[str, Any]] = []
    for item in plan_evaluations:
        if not isinstance(item, dict):
            continue
        compacted.append(
            {
                "plan_id": item.get("plan_id"),
                "verdict": item.get("verdict"),
                "total_score": item.get("total_score"),
                "stability_score": item.get("stability_score"),
                "geometry_score": item.get("geometry_score"),
                "resolution_score": item.get("resolution_score"),
                "cost_score": item.get("cost_score"),
                "red_flags": item.get("red_flags"),
                "recommended_changes": item.get("recommended_changes"),
                "reasoning_summary": item.get("reasoning_summary"),
            }
        )
    return compacted


def _compact_evaluated_plans(evaluated_plans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    selector_metric_fields = {
        "runtime_s",
        "l2_error",
        "max_error",
        "residual_l2",
        "relative_residual",
        "term_balanced_relative_residual",
        "residual_metric_name",
        "residual_metric_status",
        "num_attempts",
        "restarts_used",
        "restart_round",
        "quality_metric_valid",
    }
    compacted: list[dict[str, Any]] = []
    for item in evaluated_plans:
        if not isinstance(item, dict):
            continue
        metrics = item.get("metrics") or {}
        compacted.append(
            {
                "plan_id": item.get("plan_id"),
                "error": item.get("error"),
                "metrics": {
                    key: value
                    for key, value in metrics.items()
                    if key in selector_metric_fields
                },
                "plan": {
                    "plan_id": (item.get("plan") or {}).get("plan_id"),
                    "description": (item.get("plan") or {}).get("description"),
                    "literature_reference": (item.get("plan") or {}).get("literature_reference"),
                    "spatial_discretization": (item.get("plan") or {}).get("spatial_discretization"),
                    "time_stepping": (item.get("plan") or {}).get("time_stepping"),
                } if item.get("plan") else None,
            }
        )
    return compacted

def score_plans_with_llm(
    pde_spec: Dict[str, Any],
    plans: List[Dict[str, Any]],
    feature_info: Dict[str, Any] | None = None,
    retrieved_context: str | None = None,
    plan_evaluations: List[Dict[str, Any]] | None = None,
    model: str | None = None,
    debug_dir: str | None = None,
) -> List[Dict[str, Any]]:
    chosen_model = model or get_model_for_stage("selector", "gpt-4.1")
    payload = {
        "pde_spec": _compact_pde_spec_for_selector(pde_spec),
        "plans": _compact_plans_for_scoring(plans),
        "plan_evaluations": _compact_plan_evaluations(plan_evaluations),
        "feature_info": _compact_feature_info(feature_info, pde_spec),
        "retrieved_context": retrieved_context,
    }
    user_prompt = (
        "Here is the PDE specification, candidate plans, optional pre-execution plan evaluations, optional features, and optional retrieved method context.\n\n"
        + json.dumps(payload, indent=2)
        + "\n\nPlease score every plan."
    )
    resp_str = call_llm(PLAN_SCORER_SYSTEM, user_prompt, model=chosen_model)
    parsed = _parse_selector_json_response(
        resp_str,
        expected="list",
        model=chosen_model,
        debug_dir=debug_dir,
        debug_prefix="plan_scorer",
    )
    if not isinstance(parsed, list):
        raise TypeError("Plan scorer response must be a JSON list.")
    return parsed


def choose_best_plan_with_llm(
    pde_spec: Dict[str, Any],
    evaluated_plans: List[Dict[str, Any]],
    retrieved_context: str | None = None,
    model: str | None = None,
    debug_dir: str | None = None,
) -> Dict[str, Any]:
    chosen_model = model or get_model_for_stage("selector", "gpt-4.1")
    valid_plan_ids = [item.get("plan_id") for item in evaluated_plans if isinstance(item, dict) and item.get("plan_id") is not None]
    payload = {
        "pde_spec": _compact_pde_spec_for_selector(pde_spec),
        "evaluated_plans": _compact_evaluated_plans(evaluated_plans),
        "retrieved_context": retrieved_context,
    }

    user_prompt = (
        "Here is the PDE specification, the list of evaluated solver plans, and optional retrieved method context.\n\n"
        + json.dumps(payload, indent=2)
        + "\n\nPlease choose the best plan according to the instructions."
    )

    resp_str = call_llm(PLAN_SELECTOR_SYSTEM, user_prompt, model=chosen_model)
    parsed = _parse_selector_json_response(
        resp_str,
        expected="object",
        model=chosen_model,
        debug_dir=debug_dir,
        debug_prefix="plan_selector",
    )
    return _normalize_selector_decision(parsed, valid_plan_ids)
