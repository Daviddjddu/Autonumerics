import json
from typing import Any

from llm_utils import call_llm, get_model_for_stage
from planner_agent_v2 import (
    PLANNER_SYSTEM,
    _extract_json_list,
    _parse_plan_response,
    _repair_plan_json_response,
    _normalize_plan_count,
    _compact_pde_spec_for_planner,
    infer_solver_method_candidates,
    retrieve_textbook_context,
)

_NO_STABILITY_PLANNER_SYSTEM = r'''
You are an expert in numerical PDEs.

You are provided with a PDE specification (`pde_spec`).

Your task is to propose a diverse set of plausible numerical solver plans.

========================================
CORE REQUIREMENTS
========================================

You MUST output a JSON LIST of exactly `num_plans` plan objects.

Each plan MUST follow this schema:

{
  "plan_id": <string>,
  "description": <string>,
  "literature_reference": <string or null>,
  "spatial_discretization": {
    "scheme": <string>,
    "Nx": <int>,
    "Ny": <int or null>,
    "Nz": <int or null>,
    "order": <int or null>,
    "extra_parameters": { ... }
  },
  "time_stepping": {
    "method": <string or null>,
    "dt": <float or null>,
    "Nt": <int or null>,
    "t_final": <float or null>,
    "explicit_or_implicit": <string or null>,
    "order": <int or null>,
    "extra_parameters": { ... }
  }
}

========================================
PLANNING GUIDANCE
========================================

- Match the discretization family to the PDE type, domain, boundary conditions, and available problem data.
- Include a mix of resolutions, discretization families, and time-integration choices where applicable.
- Prefer clear, implementable plans over vague descriptions.
- Avoid near-duplicates that differ only by tiny changes in Nx, dt, or wording.
- For time-dependent PDEs, provide a concrete time-stepping method and either dt, Nt, or both.
- If the problem statement, `description`, governing equation, `t_span`,
  `time_span`, `final_time`, or dataset metadata explicitly specifies a time
  interval such as t in [0, 0.5] or t∈[0,2], every time-dependent plan MUST set
  `time_stepping.t_final` to that exact final time.
- Do not replace an explicitly stated final time with a default such as 1.0,
  a full period such as 2*pi, or a shorter debugging horizon.
- For steady-state PDEs, set time-stepping fields to null.
- Do not rely on external method-candidate hints; infer reasonable alternatives directly from the PDE specification.

========================================
OUTPUT REQUIREMENTS
========================================

- Output MUST be valid JSON parseable by `json.loads()`.
- The first character of your response MUST be `[` and the last character MUST be `]`.
- Return a top-level JSON array only. Do NOT wrap the list in an object such as `{"plans": [...]}`.
- Use double quotes only.
- No trailing commas.
- Return ONLY the JSON list.
- Do NOT include markdown fences.
- Do NOT include explanatory text outside JSON.
'''


def build_planner_system(*, include_stability_spec: bool) -> str:
    if include_stability_spec:
        return PLANNER_SYSTEM
    return _NO_STABILITY_PLANNER_SYSTEM


def _planner_pde_spec_for_ablation(pde_spec: dict[str, Any], *, include_stability_spec: bool) -> dict[str, Any]:
    compact = _compact_pde_spec_for_planner(pde_spec)
    if include_stability_spec:
        return compact
    compact.pop("stiff", None)
    compact.pop("problem_features", None)
    return compact


def prepare_retrieved_context_for_ablation(
    pde_spec: dict[str, Any],
    *,
    include_stability_spec: bool,
    retrieved_context: str | None,
    auto_retrieve_context: bool,
) -> str:
    context = retrieved_context
    if context is None or not context.strip():
        context = retrieve_textbook_context(pde_spec) if auto_retrieve_context else ""
    if include_stability_spec:
        return context
    return ""


def generate_plans_ablation(
    pde_spec: dict[str, Any],
    *,
    num_plans: int = 5,
    model: str | None = None,
    retrieved_context: str | None = None,
    auto_retrieve_context: bool = True,
    include_stability_spec: bool = True,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    retrieved_context = prepare_retrieved_context_for_ablation(
        pde_spec,
        include_stability_spec=include_stability_spec,
        retrieved_context=retrieved_context,
        auto_retrieve_context=auto_retrieve_context,
    )
    chosen_model = model or get_model_for_stage("planner", "gpt-4.1-mini")

    planner_system = build_planner_system(include_stability_spec=include_stability_spec)
    planning_preferences = {
        "emphasize_diversity": True,
        "avoid_near_duplicates": True,
        "prefer_distinct_solver_families": True,
    }
    ablation_flags = {}
    if include_stability_spec:
        method_candidates = infer_solver_method_candidates(_compact_pde_spec_for_planner(pde_spec))
        planning_preferences["method_candidates"] = method_candidates
        ablation_flags["include_stability_spec"] = True
        ablation_flags["method_candidates"] = method_candidates
    user_payload = {
        "pde_spec": _planner_pde_spec_for_ablation(
            pde_spec,
            include_stability_spec=include_stability_spec,
        ),
        "num_plans": num_plans,
        "retrieved_context": retrieved_context,
        "planning_preferences": planning_preferences,
    }
    if ablation_flags:
        user_payload["ablation_flags"] = ablation_flags
    user_prompt = json.dumps(user_payload, indent=2)

    repair_prompt = user_prompt
    last_count = None
    last_error = None

    for attempt in range(max_retries + 1):
        resp = call_llm(planner_system, repair_prompt, model=chosen_model)
        try:
            plans = _parse_plan_response(resp)
        except Exception as e:
            last_error = e
            try:
                plans = _repair_plan_json_response(
                    invalid_json=resp,
                    parse_error=e,
                    num_plans=num_plans,
                    model=chosen_model,
                )
            except Exception as repair_error:
                last_error = repair_error
                if attempt >= max_retries:
                    break
                repair_prompt = (
                    f"The previous response was not valid JSON and could not be parsed. Error: {e}\n"
                    f"Return a complete replacement JSON list with exactly {num_plans} plan objects.\n"
                    "The first character must be '[' and the last character must be ']'. "
                    "Do not include explanations or markdown.\n\n"
                    f"{user_prompt}"
                )
                continue

        if not isinstance(plans, list):
            raise TypeError("Parsed response is not a list.")

        if len(plans) == num_plans:
            return plans

        if len(plans) > num_plans:
            return _normalize_plan_count(plans, num_plans)

        last_count = len(plans)
        if attempt >= max_retries:
            break

        repair_prompt = (
            f"The previous response returned {len(plans)} plans, but exactly {num_plans} are required.\n"
            "Return a complete replacement JSON list with exactly the requested number of plan objects.\n"
            "Do not include explanations or markdown.\n\n"
            f"{user_prompt}"
        )

    if last_error is not None:
        raise ValueError(f"Planner failed to produce valid JSON plans. Last error: {last_error}") from last_error
    raise ValueError(f"Expected {num_plans} plans, but got {last_count}.")
