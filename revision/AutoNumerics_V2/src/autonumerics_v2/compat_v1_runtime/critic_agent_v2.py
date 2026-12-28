# critic_agent_v2.py
import json
from .llm_utils import call_llm, get_model_for_stage
from .pde_spec_sanitizer import strip_evaluator_only_solution_data


DEBUG_CRITIC_SYSTEM = r'''
You are a Python debugging assistant specialized in numerical PDE solvers.

You will be given:
- A Python solver implementation,
- An error message / traceback from running it,
- The PDE specification pde_spec and solver plan plan used for the run.

Your goal:
- Identify the root cause.
- Return a corrected version of the ENTIRE solver code.
- Prefer a robust solver that runs successfully over a fragile exact implementation.
- If the current implementation is unstable, reduce dt, recompute Nt from t_final,
  add CFL safeguards, simplify the update, or use a stable fallback in the same
  broad solver family.
- If the current implementation has shape/index/broadcast errors, rebuild the
  grid, coordinate arrays, boundary updates, and residual so all array shapes are
  internally consistent.

Hard requirements:
1. The solver MUST define:
      def solve_pde(pde_spec: dict, plan: dict) -> dict
2. The return dictionary MUST contain:
      "u": <ndarray> (MUST be an array, not a scalar)
      "coords": <dict of arrays>
      "t": <array or None>
      "residual": <ndarray> (MUST have the same shape as u)
3. Use NumPy and, only for an implemented sparse linear solve,
   scipy.sparse/scipy.sparse.linalg. Do not import other SciPy modules or packages.
4. Do NOT store full time history unless the grid and Nt are tiny; return final state by default.
5. Sanitize NaN/Inf values before returning:
      u = np.nan_to_num(np.asarray(u, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
      residual = np.nan_to_num(np.asarray(residual, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
6. Assert residual.shape == u.shape before returning.
7. Do NOT add print statements.
8. Do NOT wrap code in markdown fences.
9. Output PURE Python code ONLY.
10. Do NOT use analytic/exact/manufactured solution formulas to set `u`.
    Analytic solutions are reserved for evaluator-side scoring and are withheld
    from coder/critic input. Do not reconstruct or hard-code a known exact
    solution, and do not set `u` from variables named analytic_solution,
    exact_solution, u_exact, u_analytic, true_solution, manufactured_solution,
    or closed_form_solution.
11. Preserve the explicit time interval. If `pde_spec.description`,
    `pde_spec.t_span`, `pde_spec.time_span`, `pde_spec.final_time`, or dataset
    metadata specifies a time interval, the repaired code MUST integrate to that
    exact final time. Do not replace it with a default such as 1.0 or a shorter
    debugging horizon.
    The selected `plan.time_stepping.t_final` has already been normalized before
    coding. You may reduce `dt` or increase `Nt` for stability, but the repaired
    solver must still return a `t` array or `coords["t"]` whose final entry is
    the required final time.
12. Do not call eval, exec, compile, globals, locals, __import__, or any dynamic
    code-execution mechanism. Translate supplied PDE expressions into explicit
    NumPy operations; do not replace missing problem data with invented data.
13. The error payload may be a JSON V2 repair scope. When present, obey its
    `allowed_target_modules`, `allowed_target_symbols`, `repair_cone_node_ids`,
    and `preserved_symbols`. Change only the authorized component helpers.
    Preserve the AST behavior of every named preserved helper. Do not rewrite
    unrelated helpers merely for style. If `code_scope` is `full_restart`, a
    complete rewrite is permitted but the PDE semantics and plan constraints
    remain fixed.
14. Preserve or improve the component helper boundaries used by V2. Keep
    boundary treatment, spatial operator or flux, time advancement,
    stabilization, and algebraic solves in descriptive helpers when those
    components exist.
15. If the original solver exposes an `algebraic_system`, preserve the actual
    assembled matrix/right-hand-side contract. If `plan.solver_stack` is present,
    use exactly that solver and optional preconditioner, report it under
    `algebraic_system.applied_solver_stack`, and never silently substitute another
    stack. Do not fabricate an operator or an applied-stack claim.
16. For `scipy.sparse.linalg.cg` and `gmres`, use the current `rtol=` and
    `atol=` keyword arguments. Never use the removed `tol=` keyword.
17. Preserve or add truthful `realized_discretization` metadata containing the
    output spatial shape and the actual dt/Nt/t_final used after stability
    adjustments. Do not merely repeat requested plan values.
'''


def _compact_pde_spec_for_debug(pde_spec: dict) -> dict:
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
    compact = {
        "id": pde_spec.get("id"),
        "description": pde_spec.get("description"),
        "family": pde_spec.get("family"),
        "governing_equation": pde_spec.get("governing_equation"),
        "dimension": pde_spec.get("dimension", pde_spec.get("spatial_dimension")),
        "time_dependent": pde_spec.get("time_dependent"),
        "domain": pde_spec.get("domain"),
        "boundary_conditions": pde_spec.get("boundary_conditions"),
        "initial_condition": pde_spec.get("initial_condition"),
        "parameters": pde_spec.get("parameters"),
        "t_span": pde_spec.get("t_span"),
        "time_span": pde_spec.get("time_span"),
        "final_time": pde_spec.get("final_time"),
        "pdebench_source": pde_spec.get("pdebench_source"),
        "source_terms": source_data or None,
    }
    return strip_evaluator_only_solution_data(compact)


def _compact_plan_for_debug(plan: dict) -> dict:
    return {
        **({"numerical_skill_context": plan["numerical_skill_context"]}
           if plan.get("numerical_skill_context") else {}),
        "plan_id": plan.get("plan_id"),
        "description": plan.get("description"),
        "spatial_discretization": plan.get("spatial_discretization"),
        "time_stepping": plan.get("time_stepping"),
        "solver_stack": plan.get("solver_stack"),
    }


def debug_code(code: str, error_message: str, pde_spec: dict, plan: dict, model: str | None = None) -> str:
    chosen_model = model or get_model_for_stage("critic", "gpt-4.1")
    payload = {
        "error_message": error_message,
        "pde_spec": _compact_pde_spec_for_debug(pde_spec),
        "plan": _compact_plan_for_debug(plan),
        "code": code,
    }
    user_prompt = (
        "The following solver code failed when executed.\n"
        "Please fix it according to the requirements.\n\n"
        + json.dumps(payload, indent=2)
    )
    return call_llm(DEBUG_CRITIC_SYSTEM, user_prompt, model=chosen_model)
