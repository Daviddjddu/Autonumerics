import json
from typing import Any

from .llm_utils import call_llm, get_model_for_stage
from .pde_spec_sanitizer import strip_evaluator_only_solution_data

# ---------------------------------------------------------
# COMBINED PROMPT: Flexible + literature-grounded PDE planner
# ---------------------------------------------------------
PLANNER_SYSTEM = r'''
You are an expert in numerical PDEs.

You are provided with:
- A PDE specification (`pde_spec`)
- Optional excerpts from standard numerical PDE textbooks (`retrieved_context`)

The `pde_spec` may also include precomputed `problem_features` summarizing
dimension, stiffness, periodicity, operator order, and related numerical traits.

Your task is to propose a diverse set of high-quality numerical solver plans.

========================================
CORE REQUIREMENTS
========================================

You MUST output a JSON LIST of exactly `num_plans` plan objects.

Each plan MUST follow this schema:

{
  "plan_id": <string>,                 # unique identifier
  "description": <string>,             # short human-readable description
  "literature_reference": <string or null>,  # cite retrieved_context if available, else null
  "spatial_discretization": {
    "scheme": <string>,                # e.g., "finite_difference", "finite_volume", "spectral", "fem"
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
GROUNDING, RAG USE, AND FLEXIBILITY
========================================

- `retrieved_context` is supporting evidence, not a closed list of allowed methods.
- Use retrieved context to:
  1. identify reliable numerical method families,
  2. enforce known stability or consistency constraints,
  3. avoid clearly inappropriate schemes,
  4. cite standard method ideas when relevant.

- Do NOT treat retrieved examples as templates that must be copied.
- Do NOT restrict plans only to methods explicitly mentioned in `retrieved_context`.
- You may propose a solver family not present in `retrieved_context` if:
  1. it is numerically appropriate for the PDE,
  2. it respects stability and boundary-condition requirements,
  3. it increases meaningful diversity,
  4. the reason for using it is clear from the PDE specification.

- If a plan is directly inspired by retrieved context, explain that in
  `"literature_reference"`.
- If a plan uses expert knowledge beyond retrieved context, set
  `"literature_reference"` to null or write:
  `"Not directly from retrieved_context; proposed from general numerical PDE expertise."`

- Retrieved context should guide numerical judgment, especially stability,
  but should not eliminate reasonable alternatives.
  
========================================
NUMERICAL VALIDITY (CRITICAL)
========================================

All plans MUST satisfy:

1. Well-posedness:
   - Match discretization to PDE type:
     - Hyperbolic → upwind, Godunov, finite volume, TVD, ENO/WENO where appropriate
     - Parabolic → Crank-Nicolson, backward Euler, ADI, implicit FD/FEM
     - Elliptic → FEM, finite difference, multigrid-friendly discretizations, spectral where appropriate
     - Periodic smooth problems → Fourier spectral methods
     - High-order stiff PDEs → spectral / IMEX / carefully stabilized methods

2. Stability:
   - Respect CFL or equivalent constraints.
   - Explicit methods MUST have sufficiently small dt.
   - Implicit methods may use larger dt but must still remain numerically reasonable.

3. Consistency & Convergence:
   - Higher-order methods should use appropriate grid resolution and/or dt.
   - Avoid mismatched accuracy choices.

4. Numerical sanity:
   - No obviously unstable configurations.
   - No invalid combinations of PDE type, boundary conditions, and discretization.
   - Do not propose plans that obviously violate theoretical stability limits.

5. Explicit time-interval protocol:
   - If the problem statement, `description`, governing equation, `t_span`,
     `time_span`, `final_time`, or dataset metadata explicitly specifies a time
     interval such as t in [0, 0.5] or t∈[0,2], every time-dependent plan MUST set
     `time_stepping.t_final` to that exact final time.
   - Do not replace an explicitly stated final time with a default such as 1.0,
     a full period such as 2*pi, or a shorter debugging horizon.
   - If dataset metadata provides a saved/output interval such as `dt_save`,
     choose `dt` equal to that value or a stable internal substep that divides it
     cleanly. Record the saved/output interval in
     `time_stepping.extra_parameters.output_dt`.
   - Internal substepping is allowed for stability, but the plan must still reach
     the prescribed final time exactly.

Important:
- Do NOT "back-construct" a plan from generic textbook slogans alone.
- The stability of each plan should be reflected in the actual design choices:
  discretization family, dt, resolution, stiffness handling, and implicit/explicit structure.
- If `retrieved_context` is available, the plan should look like it was informed by those retrieved method ideas,
  rather than by a generic PDE-type checklist.

========================================
PLAN DIVERSITY
========================================

- Include a mix of:
  - low / medium / high spatial resolution
  - explicit / implicit / imex methods when applicable
  - multiple discretization families when appropriate
- Deliberately explore a wide variety of credible solver families instead of producing small variations of the same template.
- Avoid near-duplicate plans that differ only by tiny changes in Nx, dt, or wording.
- When multiple valid method families exist, cover as many of them as reasonably possible across the `num_plans` outputs.
- Try to diversify across:
  - finite difference / finite volume / spectral / FEM when plausible
  - conservative vs nonconservative formulations when relevant
  - low-order robust baselines vs higher-order accuracy-oriented plans
  - explicit / semi-implicit / implicit / IMEX strategies when applicable
  - cheaper exploratory plans vs more accurate higher-cost plans
- If one method family is clearly dominant, still include at least one or two credible alternatives unless the PDE structure makes them clearly inappropriate.

- Ensure grid sizes are compatible with the spatial dimension and coordinate
  variables declared in `pde_spec`; do not infer coordinate names or component
  names from dimension alone.
  - For dimensions beyond the Nx/Ny/Nz schema, store the full per-coordinate
    grid shape in `spatial_discretization["extra_parameters"]["grid_shape"]`
    and keep unsupported axis fields null as needed.

========================================
TIME-STEPPING RULES
========================================

- For time-dependent PDEs:
  - Provide a valid time-stepping method.
  - Choose dt based on stability, stiffness, or standard best practice.
  - You may provide either dt, Nt, or both.

- For steady-state PDEs:
  - Set method = null
  - Set dt = null
  - Set Nt = null
  - Set t_final = null
  - Set explicit_or_implicit = null
  - Set order = null

========================================
OUTPUT REQUIREMENTS
========================================

- Output MUST be valid JSON parseable by `json.loads()`.
- The first character of your response MUST be `[` and the last character MUST be `]`.
- Return a top-level JSON array only. Do NOT wrap the list in an object such as `{"plans": [...]}`.
- Before responding, verify that the entire response is syntactically valid JSON and that every string, number, comma, bracket, and brace is properly closed.
- Use double quotes only.
- No trailing commas.
- Return ONLY the JSON list.
- Do NOT include markdown fences.
- Do NOT include explanatory text outside JSON.

========================================
REFERENCE EXAMPLES
========================================

Examples of standard references that may appear in `retrieved_context`:
1. Hyperbolic: LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems.
2. Parabolic: Strikwerda, J. C. (2004). Finite Difference Schemes and Partial Differential Equations.
3. Elliptic: Brenner, S. C. & Scott, L. R. (2008). The Mathematical Theory of Finite Element Methods.
4. Spectral: Trefethen, L. N. (2000). Spectral Methods in MATLAB.
'''

# ---------------------------------------------------------
# OPTIONAL: lightweight method-oriented textbook-context retrieval stub
# ---------------------------------------------------------
def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        parts = [str(k) for k in value.keys()]
        parts.extend(str(v) for v in value.values())
        return " ".join(parts).lower()
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(v) for v in value).lower()
    return str(value).lower()


def infer_solver_method_candidates(pde_spec: dict[str, Any]) -> list[str]:
    """
    Infer promising solver-method families from PDE features.

    This is intentionally method-oriented: we use boundary conditions, dimension,
    stiffness, linearity, spatial order, and problem text to decide which
    numerical methods are worth retrieving references for.
    """
    dim = int(pde_spec.get("dimension", pde_spec.get("spatial_dimension", 1)) or 1)
    order = int(pde_spec.get("order", 2) or 2)
    time_dependent = bool(pde_spec.get("time_dependent", True))
    linear = bool(pde_spec.get("linear", False))
    stiff = bool(pde_spec.get("stiff", False))

    bc_text = _normalize_text(pde_spec.get("boundary_conditions", ""))
    family_text = _normalize_text(pde_spec.get("family", ""))
    equation_text = _normalize_text(pde_spec.get("governing_equation", ""))
    combined = " ".join(part for part in (family_text, bc_text, equation_text) if part).strip()

    periodic = "periodic" in combined
    smooth = any(token in combined for token in ("smooth", "sine", "sin(", "cos(", "fourier", "harmonic"))
    conservative_transport = any(
        token in combined
        for token in (
            "advection", "conservation", "burgers", "shock", "transport",
            "hyperbolic", "compressible", "flux", "navier-stokes"
        )
    )
    diffusion_like = any(
        token in combined
        for token in (
            "diffusion", "heat", "parabolic", "viscous", "laplac", "poisson",
            "elliptic", "darcy", "stokes", "reaction-diffusion"
        )
    )
    high_order_operator = order >= 4 or any(
        token in combined for token in ("fourth-order", "4th-order", "biharmonic", "cahn-hilliard", "kuramoto", "korteweg")
    )
    wave_like = any(token in combined for token in ("wave", "schrodinger", "helmholtz", "oscillat"))

    candidates: list[str] = []

    if periodic and (smooth or high_order_operator or wave_like):
        candidates.extend(["fourier_spectral", "pseudospectral"])

    if conservative_transport:
        candidates.extend(["finite_volume_upwind", "finite_volume_godunov_tvd"])
        if not stiff:
            candidates.append("explicit_ssprk")

    if diffusion_like and time_dependent:
        candidates.extend(["finite_difference_implicit", "crank_nicolson"])
        if dim >= 2:
            candidates.append("adi")

    if diffusion_like and not time_dependent:
        candidates.extend(["finite_element_galerkin", "finite_difference_poisson"])

    if stiff or high_order_operator:
        candidates.extend(["imex", "semi_implicit"])
        if periodic:
            candidates.append("etdrk")

    if wave_like and time_dependent and not stiff:
        candidates.extend(["leapfrog_or_centered_time", "runge_kutta"])

    if not candidates:
        candidates.extend(["finite_difference", "runge_kutta" if time_dependent else "finite_element_galerkin"])

    ordered_unique: list[str] = []
    seen: set[str] = set()
    for method in candidates:
        if method not in seen:
            ordered_unique.append(method)
            seen.add(method)
    return ordered_unique


def retrieve_textbook_context(pde_spec: dict[str, Any]) -> str:
    """
    Lightweight method-oriented retrieval.

    Keep this deliberately sparse: the context should give broad literature
    anchors without becoming an answer key or a closed method list.
    In a full implementation, replace this with vector DB retrieval over method literature.
    """
    dim = int(pde_spec.get("dimension", pde_spec.get("spatial_dimension", 1)) or 1)
    bc_text = _normalize_text(pde_spec.get("boundary_conditions", ""))
    periodic = "periodic" in bc_text
    max_items = int(pde_spec.get("max_retrieved_context_items", 3) or 3)
    max_items = max(1, min(max_items, 4))

    method_context_map = {
        "fourier_spectral": (
            "Reference anchor: Trefethen (2000), spectral methods for smooth periodic problems."
        ),
        "pseudospectral": (
            "Reference anchor: Trefethen (2000), pseudospectral treatment of nonlinear terms."
        ),
        "finite_volume_upwind": (
            "Reference anchor: LeVeque (2002), finite-volume and upwind ideas for transport."
        ),
        "finite_volume_godunov_tvd": (
            "Reference anchor: LeVeque (2002), Godunov/TVD finite-volume schemes."
        ),
        "explicit_ssprk": (
            "Reference anchor: Gottlieb, Shu, and Tadmor (2001), SSP Runge-Kutta methods."
        ),
        "runge_kutta": (
            "Reference anchor: standard Runge-Kutta time integration for nonstiff semi-discrete systems."
        ),
        "finite_difference": (
            "Reference anchor: Strikwerda (2004), finite-difference schemes on structured grids."
        ),
        "finite_difference_implicit": (
            "Reference anchor: Strikwerda (2004), implicit finite-difference schemes."
        ),
        "crank_nicolson": (
            "Reference anchor: Strikwerda (2004), Crank-Nicolson time discretization."
        ),
        "adi": (
            "Reference anchor: Strikwerda (2004), ADI methods for multidimensional operators."
        ),
        "finite_element_galerkin": (
            "Reference anchor: Brenner & Scott (2008), conforming Galerkin finite elements."
        ),
        "finite_difference_poisson": (
            "Reference anchor: Strikwerda (2004), finite-difference elliptic discretizations."
        ),
        "imex": (
            "Reference anchor: Ascher, Ruuth, and Wetton (1995), IMEX time stepping."
        ),
        "semi_implicit": (
            "Reference anchor: Hundsdorfer and Verwer (2003), semi-implicit splitting methods."
        ),
        "etdrk": (
            "Reference anchor: Cox and Matthews (2002), exponential time differencing methods."
        ),
        "leapfrog_or_centered_time": (
            "Reference anchor: Strikwerda (2004), centered second-order wave time discretizations."
        ),
    }

    retrieved: list[str] = [
        (
            "Retrieval scope note: these are sparse reference anchors, not a complete search result "
            "and not a restriction on admissible solver families."
        )
    ]
    for method in infer_solver_method_candidates(pde_spec):
        if len(retrieved) >= max_items:
            break
        value = method_context_map.get(method)
        if value:
            retrieved.append(value)

    if periodic and len(retrieved) < max_items:
        retrieved.append(
            "Boundary-condition anchor: periodic domains are often discussed with Fourier-based discretizations."
        )

    if dim >= 2 and len(retrieved) < max_items:
        retrieved.append(
            "Dimensionality anchor: multidimensional problems often raise sparse-linear-algebra or splitting considerations."
        )

    if len(retrieved) == 1:
        retrieved.append(
            "General anchor: match the numerical method to the operator balance, boundary conditions, smoothness, and stiffness."
        )

    return "\n".join(retrieved)


def _source_data_for_planner(pde_spec: dict[str, Any]) -> dict[str, Any] | None:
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
    return source_data or None


def _compact_pde_spec_for_planner(pde_spec: dict[str, Any]) -> dict[str, Any]:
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
        "domain": pde_spec.get("domain"),
        "boundary_conditions": pde_spec.get("boundary_conditions"),
        "initial_condition": pde_spec.get("initial_condition"),
        "parameters": pde_spec.get("parameters"),
        "t_span": pde_spec.get("t_span", pde_spec.get("time_span")),
        "final_time": pde_spec.get("final_time"),
        "pdebench_source": pde_spec.get("pdebench_source"),
        "source_terms": _source_data_for_planner(pde_spec),
        "problem_features": pde_spec.get("problem_features"),
        "analytic_solution_present": bool(pde_spec.get("analytic_solution")),
    })


# ---------------------------------------------------------
# JSON cleanup helper
# ---------------------------------------------------------
def _extract_json_list(text: str) -> str:
    """
    Robustly extract the JSON list if the model adds stray text.
    """
    text = text.strip()

    if text.startswith("[") and text.endswith("]"):
        return text

    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model response does not contain a valid JSON list.")
    return text[start:end + 1]


def _normalize_plan_count(plans: list[Any], num_plans: int) -> list[Any]:
    """
    Keep exactly num_plans plans when the model over-generates.
    Under-generation is handled by a retry in generate_plans().
    """
    if len(plans) >= num_plans:
        return plans[:num_plans]
    return plans


def _json_object_response_format(model: str) -> dict[str, str] | None:
    if model.lower().startswith(("gpt", "o1", "o3", "o4")):
        return {"type": "json_object"}
    return None


def _extract_plans_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        plans = payload
    elif isinstance(payload, dict) and isinstance(payload.get("plans"), list):
        plans = payload["plans"]
    else:
        raise TypeError("Planner response must be a JSON list or an object with a 'plans' list.")

    if not all(isinstance(item, dict) for item in plans):
        raise TypeError("Every generated plan must be a JSON object.")
    return plans


def _parse_plan_response(resp: str) -> list[dict[str, Any]]:
    json_text = _extract_json_list(resp)
    return _extract_plans_from_payload(json.loads(json_text))


def _repair_plan_json_response(
    *,
    invalid_json: str,
    parse_error: Exception,
    num_plans: int,
    model: str,
) -> list[dict[str, Any]]:
    repair_system = (
        "You repair malformed JSON for a numerical PDE planner. "
        "Return only a valid JSON object with exactly one key, \"plans\", whose value is the repaired list of plan objects. "
        "Do not change technical content except as needed to make JSON syntactically valid."
    )
    repair_prompt = (
        f"The following planner response failed JSON parsing with error:\n{parse_error}\n\n"
        f"Repair it into valid JSON with exactly {num_plans} plan objects under the key \"plans\".\n\n"
        f"Malformed response:\n{invalid_json}"
    )
    repaired = call_llm(
        repair_system,
        repair_prompt,
        model=model,
        response_format=_json_object_response_format(model),
    )
    return _extract_plans_from_payload(json.loads(repaired))


# ---------------------------------------------------------
# Main planner function
# ---------------------------------------------------------
def generate_plans(
    pde_spec: dict[str, Any],
    num_plans: int = 5,
    model: str | None = None,
    retrieved_context: str | None = None,
    auto_retrieve_context: bool = True,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    """
    Generate grounded numerical solver plans for a PDE.

    Parameters
    ----------
    pde_spec : dict
        PDE metadata/specification.
    num_plans : int
        Number of plans to request.
    model : str
        LLM model name used by call_llm.
    retrieved_context : str | None
        Optional externally supplied literature context.
    auto_retrieve_context : bool
        If True and retrieved_context is empty, use retrieve_textbook_context().

    Returns
    -------
    list[dict[str, Any]]
        Parsed JSON list of plan dictionaries.
    """
    if retrieved_context is None or not retrieved_context.strip():
        retrieved_context = retrieve_textbook_context(pde_spec) if auto_retrieve_context else ""
    chosen_model = model or get_model_for_stage("planner", "gpt-4.1-mini")

    planner_pde_spec = _compact_pde_spec_for_planner(pde_spec)
    user_payload = {
        "pde_spec": planner_pde_spec,
        "num_plans": num_plans,
        "retrieved_context": retrieved_context,
        "planning_preferences": {
            "emphasize_diversity": True,
            "avoid_near_duplicates": True,
            "prefer_distinct_solver_families": True,
            "preserve_problem_variable_names": True,
            "do_not_infer_field_names_or_component_count_from_dimension": True,
            "method_candidates": infer_solver_method_candidates(planner_pde_spec),
        },
    }
    user_prompt = json.dumps(user_payload, indent=2)

    repair_prompt = user_prompt
    last_count = None
    last_error = None

    for attempt in range(max_retries + 1):
        resp = call_llm(PLANNER_SYSTEM, repair_prompt, model=chosen_model)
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
