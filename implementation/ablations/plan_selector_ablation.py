import json
import re
from typing import Any, Dict, List

from llm_utils import call_llm, get_model_for_stage
from plan_selector_v2 import (
    PLAN_SCORER_SYSTEM,
    PLAN_SELECTOR_SYSTEM,
    _compact_evaluated_plans,
    _compact_feature_info,
    _compact_plan_evaluations,
    _compact_pde_spec_for_selector,
    _compact_plans_for_scoring,
    _parse_selector_json_response,
    _normalize_selector_decision,
)
from planner_agent_ablation import prepare_retrieved_context_for_ablation


_SCORER_STABILITY_TEXT = """- Higher score = better.
- If the PDE seems stiff or diffusion-dominated, prefer stable implicit/Crank–Nicolson-type approaches.
- If the PDE is advection-dominated, prefer upwind/WENO/TVD-type spatial schemes.
- Penalize extremely expensive plans unless accuracy gain is justified.
- You may use the provided feature_info if available.
- If plan_evaluations are provided, treat them as the primary pre-execution technical assessment. Prefer accept/accept_with_modification plans over rejected plans unless there is a compelling reason.
- If retrieved_context is provided, use it to make the scoring more literature-grounded, especially for stability and method suitability.
- Do NOT output any extra text."""


_SELECTOR_STABILITY_TEXT = """Evaluation principles:
- If any plan that violates basic stability/accuracy principles (e.g., explicit method with very large dt for a diffusion problem), discard it regardless of other metrics.
- If any plan contains inappropriate boundary conditions, domain or discretization, for the PDE type, discard it.
- Rule out plans that are obviously inconsistent or violate numerical sanity (e.g., time step must not exceed theoretical stability limits).
- When an analytic solution is available, prioritize smaller relative L2 error.
- When no analytic solution is available, prioritize smaller residual errors
  (both absolute residual error and relative residual error).
- Prefer faster runtime when accuracy is comparable.
- A moderately slower method is acceptable if it is significantly more accurate.
- Compare only metrics that are present for a given plan.
- If retrieved_context is provided, use it to support stability-aware and method-aware judgment."""


_NO_STABILITY_SCORER_SYSTEM = r'''
You are an expert in numerical PDEs and scientific computing.

Task:
Given (1) a PDE specification pde_spec, (2) a list of candidate solver plans,
and optionally (3) LLM-generated problem/plan features,
assign a numeric score to EACH plan, reflecting your expectation of:
- accuracy,
- computational cost,
- implementation clarity,
- overall suitability.

Return EXACTLY a JSON list of objects:
[
  {"plan_id": "...", "score": <number 0..100>, "rationale": "<1-3 sentences>"},
  ...
]

Rules:
- Higher score = better.
- Prefer plans that appear accurate, diverse, and computationally reasonable for the PDE.
- You may use the provided feature_info if available.
- Do NOT output any extra text.
'''


_NO_STABILITY_SELECTOR_SYSTEM = r'''
You are an expert in numerical PDEs and scientific computing.

Task:
Given
(1) a structured PDE problem description and
(2) a list of evaluated solver plans with error metrics and runtime,

select the most appropriate solver plan by balancing accuracy and efficiency.

Evaluation principles:
- Prioritize plans with stronger observed numerical results and reasonable computational cost.
- When an analytic solution is available, prioritize smaller relative L2 error.
- When no analytic solution is available, prioritize smaller residual errors
  (both absolute residual error and relative residual error).
- Prefer faster runtime when accuracy is comparable.
- A moderately slower method is acceptable if it is significantly more accurate.
- Compare only metrics that are present for a given plan.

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


_STABILITY_TEXT_RE = re.compile(
    r"[^.!?\n]*(?:stability|stable|unstable|instability|cfl|stiff|robust|tvd|ssp)[^.!?\n]*[.!?\n]?",
    re.IGNORECASE,
)
_STABILITY_KEY_RE = re.compile(r"stability|stable|unstable|instability|cfl|stiff|robust", re.IGNORECASE)


def _build_scorer_system(*, include_stability_awareness: bool) -> str:
    if not include_stability_awareness:
        return _NO_STABILITY_SCORER_SYSTEM
    return PLAN_SCORER_SYSTEM.replace(
        _SCORER_STABILITY_TEXT,
        _SCORER_STABILITY_TEXT,
    )


def _build_selector_system(*, include_stability_awareness: bool) -> str:
    if not include_stability_awareness:
        return _NO_STABILITY_SELECTOR_SYSTEM
    return PLAN_SELECTOR_SYSTEM.replace(
        _SELECTOR_STABILITY_TEXT,
        _SELECTOR_STABILITY_TEXT,
    )


def _strip_stability_text(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if isinstance(key, str) and _STABILITY_KEY_RE.search(key):
                continue
            cleaned[key] = _strip_stability_text(item)
        return cleaned
    if isinstance(value, list):
        return [_strip_stability_text(item) for item in value]
    if isinstance(value, str):
        return _STABILITY_TEXT_RE.sub("", value).strip()
    return value


def _compact_pde_spec_for_ablation_selector(
    pde_spec: Dict[str, Any],
    *,
    include_stability_awareness: bool,
) -> Dict[str, Any]:
    compact = _compact_pde_spec_for_selector(pde_spec)
    if include_stability_awareness:
        return compact
    compact.pop("stiff", None)
    compact.pop("problem_features", None)
    return _strip_stability_text(compact)


def _compact_feature_info_for_ablation(
    feature_info: Dict[str, Any] | None,
    pde_spec: Dict[str, Any],
    *,
    include_stability_awareness: bool,
) -> Dict[str, Any] | None:
    if not include_stability_awareness:
        return None
    return _compact_feature_info(feature_info, pde_spec)


def _compact_plans_for_ablation_scoring(
    plans: List[Dict[str, Any]],
    *,
    include_stability_awareness: bool,
) -> List[Dict[str, Any]]:
    compact = _compact_plans_for_scoring(plans)
    if include_stability_awareness:
        return compact
    return _strip_stability_text(compact)


def _compact_evaluated_plans_for_ablation(
    evaluated_plans: List[Dict[str, Any]],
    *,
    include_stability_awareness: bool,
) -> List[Dict[str, Any]]:
    compact = _compact_evaluated_plans(evaluated_plans)
    if include_stability_awareness:
        return compact
    cleaned = _strip_stability_text(compact)
    for item in cleaned:
        if isinstance(item, dict) and item.get("error"):
            item["error"] = "execution_failed"
    return cleaned


def score_plans_with_llm_ablation(
    pde_spec: Dict[str, Any],
    plans: List[Dict[str, Any]],
    *,
    feature_info: Dict[str, Any] | None = None,
    retrieved_context: str | None = None,
    plan_evaluations: List[Dict[str, Any]] | None = None,
    include_stability_awareness: bool = True,
    model: str | None = None,
    debug_dir: str | None = None,
) -> List[Dict[str, Any]]:
    chosen_model = model or get_model_for_stage("selector", "gpt-4.1")
    selector_context = prepare_retrieved_context_for_ablation(
        pde_spec,
        include_stability_spec=include_stability_awareness,
        retrieved_context=retrieved_context,
        auto_retrieve_context=False,
    )
    payload = {
        "pde_spec": _compact_pde_spec_for_ablation_selector(
            pde_spec,
            include_stability_awareness=include_stability_awareness,
        ),
        "plans": _compact_plans_for_ablation_scoring(
            plans,
            include_stability_awareness=include_stability_awareness,
        ),
        "feature_info": _compact_feature_info_for_ablation(
            feature_info,
            pde_spec,
            include_stability_awareness=include_stability_awareness,
        ),
        "retrieved_context": selector_context,
    }
    if include_stability_awareness:
        payload["ablation_flags"] = {"include_stability_awareness": True}
    if include_stability_awareness:
        payload["plan_evaluations"] = _compact_plan_evaluations(plan_evaluations)
    user_prompt = (
        "Here is the PDE specification, candidate plans, optional features, and optional retrieved method context.\n\n"
        + json.dumps(payload, indent=2)
        + "\n\nPlease score every plan."
    )
    resp_str = call_llm(_build_scorer_system(include_stability_awareness=include_stability_awareness), user_prompt, model=chosen_model)
    parsed = _parse_selector_json_response(
        resp_str,
        expected="list",
        model=chosen_model,
        debug_dir=debug_dir,
        debug_prefix="plan_scorer_ablation",
    )
    if not isinstance(parsed, list):
        raise TypeError("Plan scorer response must be a JSON list.")
    return parsed


def choose_best_plan_with_llm_ablation(
    pde_spec: Dict[str, Any],
    evaluated_plans: List[Dict[str, Any]],
    *,
    retrieved_context: str | None = None,
    include_stability_awareness: bool = True,
    model: str | None = None,
    debug_dir: str | None = None,
) -> Dict[str, Any]:
    chosen_model = model or get_model_for_stage("selector", "gpt-4.1")
    valid_plan_ids = [item.get("plan_id") for item in evaluated_plans if isinstance(item, dict) and item.get("plan_id") is not None]
    selector_context = prepare_retrieved_context_for_ablation(
        pde_spec,
        include_stability_spec=include_stability_awareness,
        retrieved_context=retrieved_context,
        auto_retrieve_context=False,
    )
    payload = {
        "pde_spec": _compact_pde_spec_for_ablation_selector(
            pde_spec,
            include_stability_awareness=include_stability_awareness,
        ),
        "evaluated_plans": _compact_evaluated_plans_for_ablation(
            evaluated_plans,
            include_stability_awareness=include_stability_awareness,
        ),
        "retrieved_context": selector_context,
    }
    if include_stability_awareness:
        payload["ablation_flags"] = {"include_stability_awareness": True}
    user_prompt = (
        "Here is the PDE specification, the list of evaluated solver plans, and optional retrieved method context.\n\n"
        + json.dumps(payload, indent=2)
        + "\n\nPlease choose the best plan according to the instructions."
    )
    resp_str = call_llm(_build_selector_system(include_stability_awareness=include_stability_awareness), user_prompt, model=chosen_model)
    parsed = _parse_selector_json_response(
        resp_str,
        expected="object",
        model=chosen_model,
        debug_dir=debug_dir,
        debug_prefix="plan_selector_ablation",
    )
    return _normalize_selector_decision(parsed, valid_plan_ids)
