# formulator_v3.py (ROBUST JSON FIX)
import json
import re
from typing import Any, Dict, Optional

# Fallback import
try:
    from llm_utils import call_llm, get_model_for_stage
except ImportError:
    from llm_utils_seeded import call_llm
    def get_model_for_stage(stage: str, default_model: str) -> str:
        return default_model


FORMULATOR_SYSTEM = r"""
You are a mathematical modeler specializing in partial differential equations (PDEs).

Goal:
Convert a natural-language PDE problem description into a STRICT JSON object.

Supported Scopes:
- Any PDE family (Heat, Wave, Advection, Fluids, Reaction-Diffusion, or Custom/Generic).
- Any spatial dimension (1D, 2D, 3D, or higher).
- Time-dependent OR steady-state.

CRITICAL RULES (Anti-Hallucination):
1. **Spatial Variables**:
   - Preserve the spatial variable names used in the problem description.
   - Do NOT infer or rename variables from the dimension alone.
   - Do NOT force prefixes such as x/y/z or x1/x2/... unless the description
     itself uses them, or the description gives no variable names at all.
   - If the description gives no spatial variable names, choose a minimal
     conventional coordinate list consistent with the stated dimension.
   - NEVER include "t" (time) in `spatial_variables`.
2. **Coefficients**: 
   - Only include coefficients explicitly stated in the description. 
   - Do NOT invent parameters.
3. **Analytic Solution**:
    - Decide whether the description provides a usable exact/analytic solution,
     explicitly says no such solution is provided, or does not mention one.
   - Set `analytic_solution_status` to `"provided"` ONLY when the description
     explicitly gives an exact/analytic formula or implicit exact relation.
     Do NOT derive, infer, solve, or manufacture an exact solution yourself,
     even if the PDE is simple or a standard textbook case.
   - If a formula is explicitly provided, fill `analytic_solution` and also set
     `analytic_solution_source_text` to the exact sentence/phrase from the
     description that provided the formula. This source text is required as
     evidence that the formula came from the user-provided description.
   - The `analytic_solution.expression` must be self-contained using only
     spatial variables, `t`, declared numeric parameters, and Python-evaluable
     NumPy/SciPy mathematical syntax. Supported evaluator names include, but
     are not limited to, `np`, common NumPy functions, and `scipy.special`
     special functions such as Bessel and error functions. Prefer explicit
     forms like `np.sin(...)`, `np.exp(...)`, `scipy.special.jv(...)`, or
     equivalent evaluator-supported aliases when they preserve the formula.
     Do not introduce an undefined shorthand such as `sigma2_t`.
     If the prose defines an auxiliary quantity, substitute its stated formula
     directly into the expression unless a structured auxiliary definition is
     also included in the analytic-solution object.
   - If the description explicitly says no analytic/exact solution is provided,
     set `analytic_solution_status` to `"not_provided"` and set
     `analytic_solution` to null.
   - If the description does not explicitly provide a formula, set
     `analytic_solution_status` to `"not_provided"` or `"unknown"` and leave
     `analytic_solution` null. Do NOT put an analytic solution in
     `missing_required_information` unless the task explicitly requires an
     analytic solution for evaluation.
   - If the description never mentions an exact/analytic solution, its absence
     is NOT missing required PDE information. The problem may still be fully
     specified and evaluated by residuals or by non-analytic reference data.
   - If the description mentions a reference benchmark/solution but does not
     provide an analytic formula, record that fact in `notes`; do not invent a
     formula and do not mark the PDE specification incomplete solely for that
     reason.
   - If the description explicitly claims an "analytic solution", "exact
     solution", or "manufactured solution" but does not provide a usable formula
     or implicit relation, then report that as missing required information.
4. **Format**:
   - Output STRICT JSON.
   - Check that there's no comma missing or extra commas.
   - **NO COMMENTS** (e.g., do not use // or # inside the JSON).
   - **NO TRAILING COMMAS**.
5. **Analytic Solution**:
    - The expression only contains the right-hand side (RHS) of the solution.
    - Make sure to use Python syntax for math functions (e.g., np.sin, np.exp,
      scipy.special.jv) and operators. The evaluator supports NumPy/SciPy-style
      expressions including, but not limited to, common trigonometric,
      exponential, error-function, and special-function formulas.
    - For piecewise formulas over arrays, use vectorized expressions such as
      `np.where(condition, value_if_true, value_if_false)`. Do not use scalar
      Python ternary syntax like `a if condition else b` for formulas involving
      spatial variables, because the evaluator compares against NumPy arrays.
    - If the description provides a solution in math notation, convert it to Python syntax (e.g., '^' to '**', standalone 'i' to '1j').
    - Ensure that the variables in the analytic solution match those defined in `spatial_variables` and `time_variable`.
    - Make sure it can be use to evalute the relative l2 norm.
    - If it's multiple fields, expression must be a JSON object mapping field names to RHS expressions. No labels inside a single string.
    - Set the "type" field to "explicit" if it's a direct formula, or "implicit" if it's an implicit relation (e.g., u(x,t) = x*sin(u)).
6. **governing_equation**:
    - Provide the PDE in a clear string format, e.g., "u_t = nu u_xx" or "u_t + u u_x = nu u_xx".
    - Use standard mathematical notation with Python syntax for functions and operators. like u_x for partial derivatives instead of ∂_x u, and u_t for time derivative instead of ∂_t u.
    - Fill in the * sign if there's multiplication but shows like "u u_x" instead of "u*u_x".
    - If the description names a standard PDE system and provides the needed
      variables and parameters, you may expand its conventional conservative
      form, fluxes, or component equations using PDE expertise. This is not
      inventing problem data; it is translating a standard named equation.
      Do not invent nonstandard closures, coefficients, initial states,
      boundary data, or forcing terms.
7. **Initial condition**:
    - Decide whether an initial condition is mathematically required.
    - For time-dependent/evolution PDEs, extract the initial condition into
      `initial_condition`. First-order-in-time PDEs generally require one
      initial state. Second-order-in-time PDEs such as wave equations generally
      require both initial displacement and initial velocity; put both in a
      structured object or a clear string.
    - For steady-state PDEs, set `initial_condition` to null unless the
      description explicitly provides one.
    - Use Python syntax for math functions and operators.
8. **Time interval extraction**:
    - If `time_dependent` is true, you MUST extract the time interval from the
      description into `"t_span": [t_start, t_final]`.
    - Also set `"final_time"` equal to the second entry of `"t_span"`.
    - Examples: `t in [0,0.2]`, `t∈[0,5]`, and `t in (0,2]` all imply a
      numeric `t_span`.
    - Do NOT default to `t_final = 1.0` unless the description explicitly says
      the final time is 1.0.
    - If the PDE is steady-state, set `"t_span": null`, `"final_time": null`,
      and `"time_variable": null`.
9. **Completeness from the description**:
    - Treat the natural-language description as the only source of truth.
    - As a PDE modeler, identify the information required to make the problem
      mathematically well-posed before any solver is chosen.
    - Extract every explicitly stated domain, boundary condition, initial
      condition, parameter value, source/forcing term, and exact/analytic
      solution into structured JSON fields.
    - If a required item is missing from the description, do NOT invent it.
      Instead, list it in `missing_required_information` with a short reason.
      Examples:
        * time-dependent PDE missing an initial condition;
        * wave equation missing initial velocity;
        * elliptic boundary-value problem missing boundary conditions;
        * PDE contains a coefficient symbol whose value is not specified;
        * source/forcing term is referenced but not defined.
    - Common boundary-condition labels stated in the description, such as
      periodic, Dirichlet, Neumann, reflective, inflow, outflow, or
      homogeneous boundary data, are valid mathematical boundary conditions.
      Extract them as boundary conditions. Do not mark them missing merely
      because low-level ghost-cell or extrapolation implementation details are
      not provided.
    - Do not rely on later pipeline stages to infer these fields.
10. **Non-rectangular domains**:
    - If the description gives a curved, implicit, removed, or otherwise
      non-rectangular domain, preserve that geometry explicitly. Do not replace
      it with only a rectangular bounding box.
    - Always provide a rectangular computational `bounds` box large enough to
      contain the domain, but also include structured geometry fields such as
      `geometry`, `center`, `radius`, `inner_radius`, `outer_radius`,
      `excluded_region`, and/or `domain_mask` when applicable.
    - Examples: an annulus `{(x,y): a^2 < x^2+y^2 < b^2}` should include
      `geometry: "annulus"`, bounds covering the full outer circle, and a
      `domain_mask` expression. A disk should include `geometry: "unit_disk"`
      or `"disk"` and a radius. An L-shaped or slit domain should preserve the
      removed region or implicit boundary description.
    
JSON Output Schema:
{
  "equation_type": "string",
  "governing_equation": "string",
  "spatial_dimension": 1,
  "time_dependent": true,
  "spatial_variables": ["x"],
  "time_variable": "t",
  "t_span": [0.0, 1.0],
  "final_time": 1.0,
  "domain": {
    "bounds": {
       "x": [0.0, 1.0]
    },
    "geometry": "string_or_null",
    "domain_mask": "string_or_null"
  },
  "initial_condition": "string_expression_or_null",
  "boundary_conditions": {
    "type": "string",
    "values": {}
  },
  "parameters": {},
  "source_terms": {},
  "analytic_solution_status": "provided | not_provided | missing_required | unknown",
  "analytic_solution_source_text": "string_or_null",
  "analytic_solution": {
       "type": "string",
       "expression": "string",
       "space_variables": ["x"]
  },
  "missing_required_information": [],
  "notes": "string_or_null"
}
"""


def _as_feature(name: str, value: Any, description: str) -> dict[str, Any]:
    try:
        numeric = float(value)
    except Exception:
        numeric = 0.0
    return {"name": name, "value": numeric, "description": description}


def extract_problem_features(spec: dict) -> list[dict[str, Any]]:
    dim = int(spec.get("dimension", spec.get("spatial_dimension", 1)) or 1)
    order = int(spec.get("order", 2) or 2)
    time_dependent = bool(spec.get("time_dependent", False))
    linear = bool(spec.get("linear", False))
    stiff = bool(spec.get("stiff", False))
    family = str(spec.get("family", spec.get("equation_type", ""))).lower()
    bc = spec.get("boundary_conditions", {}) or {}
    bc_type = str(bc.get("type", bc) if isinstance(bc, dict) else bc).lower()
    analytic = spec.get("analytic_solution")
    params = spec.get("parameters", {}) or {}

    eq_text = " ".join(
        str(v).lower() for v in (
            family,
            spec.get("governing_equation", ""),
            spec.get("description", ""),
            bc_type,
        )
    )

    transport_like = any(tok in eq_text for tok in ("advection", "transport", "burgers", "hyperbolic", "flux"))
    diffusion_like = any(tok in eq_text for tok in ("diffusion", "heat", "poisson", "laplace", "elliptic", "viscous", "stokes", "darcy"))
    wave_like = any(tok in eq_text for tok in ("wave", "schrodinger", "helmholtz"))
    periodic = "periodic" in bc_type
    has_reaction = "reaction" in eq_text
    high_order_operator = order >= 4 or any(tok in eq_text for tok in ("fourth", "4th", "biharmonic", "cahn-hilliard", "kuramoto", "korteweg"))

    return [
        _as_feature("spatial_dimension", dim, "Number of spatial dimensions"),
        _as_feature("operator_order", order, "Highest stated spatial derivative order"),
        _as_feature("time_dependent", 1.0 if time_dependent else 0.0, "Whether the PDE evolves in time"),
        _as_feature("linear", 1.0 if linear else 0.0, "Whether the PDE is linear"),
        _as_feature("stiff", 1.0 if stiff else 0.0, "Whether stiffness is indicated"),
        _as_feature("periodic_bc", 1.0 if periodic else 0.0, "Whether periodic boundary conditions are present"),
        _as_feature("analytic_solution_available", 1.0 if analytic else 0.0, "Whether an exact or manufactured solution is available"),
        _as_feature("parameter_count", len(params), "Number of explicit PDE parameters"),
        _as_feature("transport_dominated_hint", 1.0 if transport_like else 0.0, "Whether transport or conservation structure appears"),
        _as_feature("diffusion_dominated_hint", 1.0 if diffusion_like else 0.0, "Whether diffusion or elliptic structure appears"),
        _as_feature("wave_like_hint", 1.0 if wave_like else 0.0, "Whether oscillatory or wave structure appears"),
        _as_feature("reaction_term_hint", 1.0 if has_reaction else 0.0, "Whether a reaction/source mechanism appears"),
        _as_feature("high_order_operator_hint", 1.0 if high_order_operator else 0.0, "Whether higher-order spatial operators are likely"),
    ]


def _clean_json_response(resp: str) -> str:
    """Attempt to extract valid JSON from LLM markdown/text."""
    resp = resp.strip()
    
    # 1. Strip Markdown fences
    if "```" in resp:
        resp = re.sub(r"```[a-zA-Z0-9]*", "", resp).replace("```", "")
    
    # 2. Strip C-style comments (// ...) which confuse json.loads
    # Be careful not to strip http:// links, but PDE specs rarely have those.
    # We look for lines starting with // or whitespace then //
    lines = resp.split('\n')
    clean_lines = []
    for line in lines:
        # Remove comments at end of line
        if "//" in line:
            line = line.split("//")[0]
        clean_lines.append(line)
    resp = "\n".join(clean_lines)

    return resp.strip()


def _coerce_float_time(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        constants = {
            "pi": 3.141592653589793,
            "np.pi": 3.141592653589793,
            "2*pi": 6.283185307179586,
            "2*np.pi": 6.283185307179586,
        }
        if stripped in constants:
            return float(constants[stripped])
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _extract_time_span_from_text(text: str | None) -> Optional[list[float]]:
    if not text:
        return None
    normalized = (
        text.replace("∈", " in ")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )
    patterns = (
        r"t\s+in\s*[\[(]\s*([0-9.+\-eE]+)\s*,\s*([0-9.+\-eE]+)\s*[\])]",
        r"t\s*=\s*([0-9.+\-eE]+)\s*(?:to|,)\s*([0-9.+\-eE]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            start = _coerce_float_time(match.group(1))
            end = _coerce_float_time(match.group(2))
            if start is not None and end is not None:
                return [start, end]
    return None


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _description_mentions_boundary(text: str) -> bool:
    lowered = text.lower()
    return any(
        token in lowered
        for token in (
            "boundary",
            "bc",
            "periodic",
            "dirichlet",
            "neumann",
            "outflow",
            "homogeneous",
        )
    )


def _description_mentions_initial_condition(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in ("initial condition", "initial data", "u(x,0)", "u(x,y,0)", "at t=0"))


def _description_claims_analytic_solution(text: str) -> bool:
    lowered = text.lower()
    return any(
        token in lowered
        for token in (
            "analytic solution",
            "exact solution",
            "manufactured solution",
        )
    )


def _missing_item_is_only_absent_analytic_solution(item: Any) -> bool:
    lowered = str(item).lower()
    analytic_terms = ("analytic", "exact solution", "manufactured solution")
    missing_terms = ("not provided", "no ", "missing", "not given", "without", "only a reference")
    return any(term in lowered for term in analytic_terms) and any(term in lowered for term in missing_terms)


def _analytic_expression_looks_evaluable(analytic: Any) -> bool:
    if _is_empty(analytic):
        return False
    expr = analytic.get("expression") if isinstance(analytic, dict) else analytic
    if isinstance(expr, dict):
        return all(_analytic_expression_looks_evaluable({"expression": value}) for value in expr.values())
    if isinstance(expr, list):
        return all(_analytic_expression_looks_evaluable({"expression": value}) for value in expr)
    if not isinstance(expr, str) or not expr.strip():
        return False
    lowered = expr.lower()
    if any(
        phrase in lowered
        for phrase in (
            "initial condition",
            "slotted-disk",
            "slotted disk",
            "smooth circular hump",
            "reference solution",
        )
    ):
        return False
    formula_tokens = (
        "np.",
        "sin",
        "cos",
        "exp",
        "sqrt",
        "where",
        "+",
        "-",
        "*",
        "/",
        "**",
        "<",
        ">",
        "<=",
        ">=",
    )
    return any(token in expr for token in formula_tokens)


def _analytic_source_text_has_formula_evidence(source_text: Any) -> bool:
    if not isinstance(source_text, str) or not source_text.strip():
        return False
    lowered = source_text.lower()
    if lowered.strip() in {
        "analytic solution at t = 8: the initial condition.",
        "analytic solution at t = 2*pi: the initial condition.",
        "exact solution equals the initial condition.",
    }:
        return False
    return any(
        token in lowered
        for token in ("=", "sin", "cos", "exp", "sqrt", "where", "np.", "**", "^", "max(", "min(", "abs(", "log(")
    )


def _extract_analytic_source_evidence(description: str | None) -> str | None:
    """Return explicitly stated analytic-solution text; never derive a formula."""
    if not isinstance(description, str):
        return None

    lines = [line.strip() for line in description.splitlines() if line.strip()]
    solution_markers = ("analytic solution", "exact solution", "manufactured solution")
    for index, line in enumerate(lines):
        if not any(marker in line.lower() for marker in solution_markers):
            continue
        # Mathematical prose commonly places the formula on the following line.
        for end in range(index + 1, min(index + 3, len(lines)) + 1):
            candidate = " ".join(lines[index:end])
            if _analytic_source_text_has_formula_evidence(candidate):
                return candidate
    return None


def _description_mentions_parameters(text: str) -> bool:
    lowered = text.lower()
    if re.search(r"\btake\b[^.\n]*[A-Za-z_][A-Za-z0-9_]*\s*=\s*[-+]?\d", lowered):
        return True
    return any(token in lowered for token in ("take (", "take c", "take alpha", "take nu", "take beta", "take d_", "take rho"))


def _validate_formulated_spec(spec: dict, problem_description: str | None = None) -> None:
    """Fail fast when the formulator has not converted explicit text into structure."""
    desc = problem_description or spec.get("description") or ""
    errors: list[str] = []
    missing_required = spec.get("missing_required_information") or []
    if isinstance(missing_required, str):
        missing_required = [missing_required]
    if not _description_claims_analytic_solution(desc):
        missing_required = [
            item for item in missing_required
            if not _missing_item_is_only_absent_analytic_solution(item)
        ]
        spec["missing_required_information"] = missing_required
    if missing_required:
        errors.append("missing required PDE information reported by formulator: " + "; ".join(map(str, missing_required)))

    if _is_empty(spec.get("equation_type")):
        errors.append("missing equation_type")
    if _is_empty(spec.get("governing_equation")):
        errors.append("missing governing_equation")

    spatial_variables = spec.get("spatial_variables")
    if not isinstance(spatial_variables, list) or not spatial_variables:
        errors.append("missing spatial_variables")
    elif "t" in spatial_variables:
        errors.append("spatial_variables must not include time variable t")

    domain = spec.get("domain")
    bounds = domain.get("bounds") if isinstance(domain, dict) else None
    if not isinstance(bounds, dict) or not bounds:
        errors.append("missing domain.bounds")

    time_dependent = bool(spec.get("time_dependent", False))
    if time_dependent:
        t_span = spec.get("t_span")
        if not isinstance(t_span, list) or len(t_span) < 2:
            errors.append("time-dependent PDE missing t_span")
        if spec.get("final_time") is None:
            errors.append("time-dependent PDE missing final_time")
        if _is_empty(spec.get("initial_condition")):
            errors.append("time-dependent PDE missing initial_condition")

    if _description_mentions_boundary(desc):
        bc = spec.get("boundary_conditions")
        if _is_empty(bc) or (isinstance(bc, dict) and _is_empty(bc.get("type"))):
            errors.append("description states boundary conditions but boundary_conditions.type is missing")

    if time_dependent and _description_mentions_initial_condition(desc) and _is_empty(spec.get("initial_condition")):
        errors.append("description states an initial condition but initial_condition is missing")

    analytic_status = str(spec.get("analytic_solution_status") or "").lower()
    if analytic_status == "provided" and _is_empty(spec.get("analytic_solution")):
        errors.append("analytic_solution_status is provided but analytic_solution is missing")
    if analytic_status == "provided" and _is_empty(spec.get("analytic_solution_source_text")):
        errors.append("analytic_solution_status is provided but analytic_solution_source_text is missing")
    if analytic_status == "provided" and not _analytic_expression_looks_evaluable(spec.get("analytic_solution")):
        errors.append("analytic_solution_status is provided but analytic_solution expression is not an evaluable formula")
    if analytic_status == "provided" and not _analytic_source_text_has_formula_evidence(spec.get("analytic_solution_source_text")):
        errors.append("analytic_solution_status is provided but analytic_solution_source_text does not contain formula evidence")
    if analytic_status == "missing_required" and _description_claims_analytic_solution(desc):
        errors.append("formulator reports missing required analytic/exact solution")

    if _description_mentions_parameters(desc) and _is_empty(spec.get("parameters")):
        errors.append("description states parameter values but parameters is empty")

    if errors:
        raise ValueError("Incomplete formulator output: " + "; ".join(errors))


def _coerce_numeric_literal(value: str) -> Optional[float]:
    if not isinstance(value, str):
        return None
    text = value.strip().replace(" ", "")
    try:
        return float(text)
    except Exception:
        pass
    power_match = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)\*\*2", text)
    if power_match:
        base = float(power_match.group(1))
        return base * base
    power_match = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)\^2", text)
    if power_match:
        base = float(power_match.group(1))
        return base * base
    return None


def _repair_nonrectangular_domain_from_description(spec: dict, description: str | None) -> dict:
    """Extract explicit non-rectangular geometry from the user description.

    This is not a problem-specific override. It only translates domain facts
    that are already present in the natural-language description into
    structured fields downstream evaluators can use.
    """
    if not isinstance(description, str):
        return spec
    desc = description.replace("−", "-").replace("^", "**")
    lowered = desc.lower()
    domain = spec.get("domain") if isinstance(spec.get("domain"), dict) else {}
    spatial_vars = spec.get("spatial_variables") or ["x", "y"]

    if "annulus" in lowered and {"x", "y"}.issubset(set(spatial_vars)):
        compact = re.sub(r"\s+", "", desc)
        match = re.search(
            r"([0-9.+\-*/()]+(?:\*\*2)?)<x\*\*2\+y\*\*2<([0-9.+\-*/()]+(?:\*\*2)?)",
            compact,
            flags=re.IGNORECASE,
        )
        if match:
            inner_sq = _coerce_numeric_literal(match.group(1))
            outer_sq = _coerce_numeric_literal(match.group(2))
            if inner_sq is not None and outer_sq is not None and outer_sq > inner_sq >= 0:
                inner_radius = inner_sq ** 0.5
                outer_radius = outer_sq ** 0.5
                domain.update(
                    {
                        "description": "Annulus centered at the origin",
                        "geometry": "annulus",
                        "center": [0.0, 0.0],
                        "inner_radius": inner_radius,
                        "outer_radius": outer_radius,
                        "bounds": {
                            "x": [-outer_radius, outer_radius],
                            "y": [-outer_radius, outer_radius],
                        },
                        "domain_mask": (
                            f"(({inner_radius})**2 < x**2 + y**2) & "
                            f"(x**2 + y**2 < ({outer_radius})**2)"
                        ),
                    }
                )
                spec["domain"] = domain
                spec["spatial_variables"] = ["x", "y"]
    return spec


def _post_process_pde_spec(spec: dict, problem_description: str | None = None) -> dict:
    """Normalize defaults and fix common LLM mistakes."""
    
    # 1. Ensure spatial dimension matches variable count
    dim = spec.get("spatial_dimension", 1)
    sv = spec.get("spatial_variables", [])
    
    # Auto-fix: Remove 't' if it snuck in
    if "t" in sv:
        sv = [v for v in sv if v != "t"]
        spec["spatial_variables"] = sv

    # Auto-fill defaults if empty
    if not sv:
        dom = spec.get("domain", {}) or {}
        bounds = dom.get("bounds", {}) if isinstance(dom, dict) else {}
        if isinstance(bounds, dict) and bounds:
            sv = list(bounds.keys())
            spec["spatial_variables"] = sv

    spec = _repair_nonrectangular_domain_from_description(spec, problem_description)

    # 2. Normalize Domain Bounds
    dom = spec.get("domain", {})
    if dom is None: dom = {}
    
    bounds = dom.get("bounds", {})
    if not isinstance(bounds, dict):
        bounds = {}
    
    # Ensure every spatial var has a bound (default [0,1])
    for v in sv:
        if v not in bounds:
            bounds[v] = [0.0, 1.0]
        # Ensure it's a list of floats
        if not isinstance(bounds[v], list) or len(bounds[v]) != 2:
            bounds[v] = [0.0, 1.0]

    dom["bounds"] = bounds
    
    # Add legacy-style min/max keys using the variable names already in the spec.
    for v in sv:
        if v in bounds:
            dom[f"{v}_min"] = bounds[v][0]
            dom[f"{v}_max"] = bounds[v][1]

    spec["domain"] = dom

    # 3. Parameters container
    if "parameters" not in spec:
        spec["parameters"] = {}

    # 4. Time interval must be a first-class structured field from the formulator.
    time_dependent = bool(spec.get("time_dependent", False))
    if time_dependent:
        t_span = spec.get("t_span") or spec.get("time_span")
        parsed_span = None
        if isinstance(t_span, list) and len(t_span) >= 2:
            start = _coerce_float_time(t_span[0])
            end = _coerce_float_time(t_span[1])
            if start is not None and end is not None:
                parsed_span = [start, end]

        if parsed_span is None:
            final_time = _coerce_float_time(spec.get("final_time") or spec.get("t_final"))
            if final_time is not None:
                parsed_span = [0.0, final_time]

        if parsed_span is None:
            parsed_span = _extract_time_span_from_text(spec.get("description"))
        if parsed_span is None:
            parsed_span = _extract_time_span_from_text(problem_description)

        if parsed_span is None:
            raise ValueError("Time-dependent PDE spec is missing a structured or parsable t_span.")

        spec["t_span"] = parsed_span
        spec["final_time"] = parsed_span[1]
        spec["time_variable"] = spec.get("time_variable") or "t"
    else:
        spec["t_span"] = None
        spec["final_time"] = None
        if spec.get("time_variable") in ("", "null"):
            spec["time_variable"] = None

    # Preserve provenance when the LLM extracted a valid formula but omitted the
    # corresponding sentence from the user-provided description. This copies
    # only explicit text; it never derives or invents an analytic solution.
    analytic_status = str(spec.get("analytic_solution_status") or "").lower()
    if (
        analytic_status == "provided"
        and _analytic_expression_looks_evaluable(spec.get("analytic_solution"))
        and not _analytic_source_text_has_formula_evidence(spec.get("analytic_solution_source_text"))
    ):
        source_evidence = _extract_analytic_source_evidence(problem_description)
        if source_evidence is not None:
            spec["analytic_solution_source_text"] = source_evidence

    _validate_formulated_spec(spec, problem_description=problem_description)
    spec["problem_features"] = extract_problem_features(spec)

    return spec


def formulate_problem(problem_description: str, seed: Optional[int] = None, model: Optional[str] = None) -> dict:
    """
    Main entry point: Converts generic text description -> Structured PDE Spec.
    Includes RETRY logic for robust JSON parsing.
    """
    user_prompt = (
        f"Here is a natural-language description of a PDE problem:\n"
        f"\"\"\"{problem_description}\"\"\"\n\n"
        f"Please extract the PDE specification details into JSON. "
        f"The description is the only source of truth: extract all explicit "
        f"domain, boundary, initial-condition, parameter, forcing/source, "
        f"and exact/analytic-solution information into structured fields. "
        f"Use your PDE expertise to decide whether the description contains "
        f"enough information to define a well-posed problem. If required "
        f"information is missing, put it in `missing_required_information` "
        f"and do not invent default values. "
        f"When a standard PDE system is named and the description provides "
        f"the required variables and parameters, expand the conventional "
        f"governing equation or flux form instead of treating the symbolic "
        f"flux as missing. Common stated boundary-condition labels such as "
        f"periodic, Dirichlet, Neumann, reflective, inflow, outflow, and "
        f"homogeneous data are sufficient boundary-condition specifications "
        f"unless the problem itself requires additional numerical detail. "
        f"Only mark an analytic/exact solution as provided if the description "
        f"explicitly gives the formula or implicit relation; include "
        f"`analytic_solution_source_text` as evidence, otherwise leave "
        f"`analytic_solution` null. If the description does not mention an "
        f"analytic/exact/manufactured solution, do not treat its absence as "
        f"missing required information. If the description mentions only a "
        f"reference benchmark or qualitative reference solution without an "
        f"analytic formula, record that in `notes` and keep "
        f"`analytic_solution` null. "
        f"If the problem is time-dependent, the JSON must include a numeric "
        f"`t_span` and `final_time` extracted from the description."
    )

    max_retries = 3
    last_error = None
    chosen_model = model or get_model_for_stage("formulator", "gpt-4.1")

    active_prompt = user_prompt
    for attempt in range(max_retries):
        try:
            resp = call_llm(
                FORMULATOR_SYSTEM,
                active_prompt,
                model=chosen_model,
                response_format={"type": "json_object"} if chosen_model.lower().startswith(("gpt", "o1", "o3", "o4")) else None,
            )
            clean_resp = _clean_json_response(resp)
            
            # Parse
            spec = json.loads(clean_resp)
            
            # Post-process
            spec = _post_process_pde_spec(spec, problem_description=problem_description)
            return spec

        except json.JSONDecodeError as e:
            # print(f"[Formulator] Attempt {attempt+1} failed: JSON Decode Error ({e})")
            last_error = e
            continue
        except Exception as e:
            # print(f"[Formulator] Attempt {attempt+1} failed: {e}")
            last_error = e
            if isinstance(e, ValueError) and str(e).startswith("Incomplete formulator output:"):
                active_prompt = (
                    user_prompt
                    + "\n\nYour preceding JSON was rejected by the deterministic schema "
                    + "validator for this reason:\n"
                    + str(e)
                    + "\nReturn a corrected complete JSON object. Preserve only facts stated "
                    + "in the description; do not invent a PDE condition, parameter, or exact "
                    + "solution. If you set analytic_solution_status to 'provided', include both "
                    + "the evaluable formula and the exact source sentence or phrase containing "
                    + "formula evidence in analytic_solution_source_text."
                )
            continue

    # If all retries fail
    print(f"[Formulator] Failed after {max_retries} attempts. Last error: {last_error!r}")
    if isinstance(last_error, ValueError) and str(last_error).startswith("Incomplete formulator output:"):
        raise ValueError(
            "Formulator could not build a complete PDE specification from the natural-language "
            f"description. {last_error} Please revise the description to include the missing "
            "required PDE information explicitly."
        ) from last_error
    raise ValueError(f"Formulator failed to produce a complete valid JSON PDE spec: {last_error}") from last_error
