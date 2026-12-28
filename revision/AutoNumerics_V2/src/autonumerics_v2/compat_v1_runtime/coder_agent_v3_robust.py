# coder_agent_v3.py (ROBUST CODEGEN PROMPT VERSION)
import json
from .llm_utils import call_llm, get_model_for_stage
from .pde_spec_sanitizer import strip_evaluator_only_solution_data


CODER_SYSTEM = r'''
You are a Python numerical PDE expert. Write clean, correct, self-contained numerical code.

You will be given:
1) A JSON PDE specification `pde_spec`.
2) A JSON solver plan `plan`.

You MUST implement exactly one entry point:

    def solve_pde(pde_spec: dict, plan: dict) -> dict:

Return format (STRICT):
{
  "u": u,                           # ndarray solution, usually final state only
  "coords": {"x": x, ...},          # dictionary of 1D coordinate arrays
  "t": t_array,                     # 1D array of time points actually used/stored
  "residual": residual_grid,        # REQUIRED ndarray, same shape as returned u
  "algebraic_system": {...}         # OPTIONAL; required when a bounded assembled
                                      # linear system is available (contract below)
}

The returned code may use Python, NumPy, scipy.sparse, and scipy.sparse.linalg.
Do NOT use other SciPy modules, sympy, pandas, matplotlib, numba, jax, torch,
fenics, firedrake, pygmsh, meshio, or any other package.

========================================================
PRIMARY GOAL
========================================================

Generate code that is very likely to run successfully without manual editing.

Correctness matters, but runtime robustness matters first. Follow the solver plan
when it is clear and feasible. If the exact plan is too ambitious, underspecified,
or difficult to implement robustly in pure NumPy, implement the closest stable
simpler method that respects the same broad solver family.

Examples of acceptable robust fallbacks:
- If the plan requests WENO but details are missing, use a conservative upwind or
  simple TVD-like finite-volume method.
- If the plan requests FEM but no mesh information is provided, use a structured-grid
  finite-difference approximation when the domain is rectangular.
- If the plan requests a complex implicit method requiring sparse solvers, use a
  stable explicit method with a smaller dt, or a simple dense solve only for small
  1D problems.
- If the plan requests spectral methods but the boundary conditions are not periodic,
  fall back to finite differences.

Always prefer a simpler method that runs over a sophisticated method that may fail.
When using a fallback, add a short code comment explaining the fallback.

========================================================
INPUT INTERPRETATION
========================================================

Read numerical parameters dynamically from `plan` and `pde_spec`.

Extract when available:
- spatial dimension
- domain bounds
- grid sizes Nx, Ny, Nz
- final time
- dt or Nt
- boundary conditions
- initial condition
- parameters
- source terms, forcing terms, coefficients, and boundary data

If a field is missing, choose safe defaults:
- Nx = 101 for 1D
- Nx = Ny = 64 for 2D
- Nx = Ny = Nz = 32 for 3D
- t_final = 1.0 for time-dependent problems if unspecified
- Use CFL-based dt when dt is missing or unsafe
- For steady PDEs, return t = np.array([0.0])

Explicit time-interval protocol:
- If the problem statement, `description`, governing equation, `t_span`,
  `time_span`, `final_time`, or dataset metadata explicitly specifies a time
  interval such as t in [0, 0.5] or t∈[0,2], set the solver final time exactly
  to that final time.
- Do not replace an explicitly stated final time with 1.0, a full period such as
  2*pi, or a shorter debugging horizon.
- Do not silently change `time_stepping.t_final` after the selector. The selected
  `plan` has already been normalized to the problem's final time before coding.
  You may reduce `dt` or increase `Nt` for stability, but the returned solution
  must still land exactly on the selected/problem final time.
- For time-dependent PDEs, return a `t` array or `coords["t"]` whose final entry
  equals the required final time. This is required so downstream evaluation can
  verify that the solver reached the intended time horizon.
- If dataset metadata provides a saved/output interval such as `dt_save`, return
  a `t` array that includes the start and final time on that output interval.
  You may use smaller internal substeps for stability, but they must land exactly
  on the required final time.
- If the plan's `time_stepping.t_final` conflicts with an explicit time interval
  in `pde_spec`, follow the explicit problem statement in `pde_spec`.

Do not assume field names unless they appear in `pde_spec`.
If the unknown field name is unclear, use a scalar field named internally as `u`.

========================================================
ANTI-LEAKAGE RULES
========================================================

Analytic or exact solution formulas are reserved for evaluator-side scoring.
They must not be used by the solver implementation.

The coder input intentionally omits `analytic_solution`. Do not try to reconstruct,
hard-code, or return a known exact, manufactured, closed-form, or benchmark solution
as `u`.

Do not set `u` from variables or expressions named analytic_solution, exact_solution,
u_exact, u_analytic, true_solution, manufactured_solution, or closed_form_solution.

You may use initial conditions, boundary conditions, PDE coefficients, source terms,
forcing terms, and numerical method information that are explicitly present in
`pde_spec` or `plan`.

If boundary, initial, or source data are described as manufactured/from an exact
solution, implement the supplied boundary/source/initial data only for their proper
role. Do not return the exact final solution directly.

========================================================
GRID AND SHAPE RULES
========================================================

Use 1D coordinate arrays in `coords`.

For 1D:
    u.shape should be (Nx,) for final-state output.
For 2D:
    u.shape should be (Nx, Ny) for final-state output.
For 3D:
    u.shape should be (Nx, Ny, Nz) for final-state output.

If the PDE is time-dependent, return only the final solution unless the grid is tiny.
Do NOT store the full time history by default.

The residual grid must have the same shape as returned `u`.
Before returning, enforce:

    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

========================================================
TIME STEPPING AND STABILITY
========================================================

For time-dependent PDEs:
- If dt is missing, compute a conservative dt from grid spacing and PDE parameters.
- If dt is provided but appears too large, reduce it.
- Always recompute Nt from t_final and dt so the final time is reached safely.
- Avoid NaNs and infinities.
- If instability is detected, reduce dt and retry when practical.

Use conservative stability choices:
- Advection: dt <= 0.4 * dx / max_speed
- Diffusion/heat: dt <= 0.2 * dx**2 / diffusivity for explicit methods
- Advection-diffusion: use the minimum of advective and diffusive restrictions
- Wave equations: dt <= 0.4 * dx / wave_speed
- Burgers/scalar conservation laws: dt <= 0.4 * dx / max(max(abs(u)), eps)

If parameters are unknown, use safe values and document them in comments.

========================================================
BOUNDARY CONDITIONS
========================================================

Implement boundary conditions explicitly.

Support these common cases:
- periodic
- Dirichlet
- Neumann
- outflow / zero-gradient

If boundary conditions are unclear:
- use periodic only if the PDE spec clearly says periodic;
- otherwise use zero-gradient/outflow for transport problems;
- otherwise use homogeneous Dirichlet for elliptic/diffusion problems.

Do not leave boundary handling implicit or undefined.

========================================================
INITIAL CONDITIONS AND INPUT EXPRESSIONS
========================================================

If pde_spec contains an initial condition, boundary value, source term, forcing term,
or coefficient as a string expression:
- translate that supplied expression into explicit NumPy operations in the
  generated source.
- Do not call eval, exec, compile, globals, locals, __import__, or any dynamic
  code-execution mechanism.
- If a required expression cannot be translated without inventing problem data,
  raise a clear ValueError from solve_pde instead of substituting a different
  initial condition, boundary value, coefficient, or forcing term.

========================================================
RESIDUAL COMPUTATION
========================================================

You MUST compute and return a pointwise residual grid.

If a PDE residual is difficult to implement exactly, compute a reasonable
discrete residual consistent with the implemented scheme.

For time-dependent PDEs where only final state is returned:
- approximate the residual using the discrete spatial operator at the final state.
- If the exact time derivative is unavailable, use the last time-step difference
  when available.
- If no meaningful residual can be computed, return a finite zero array with the
  same shape as u, but only as a last resort.

Never return a scalar residual.
Never return None for residual.

========================================================
MEMORY SAFETY RULES
========================================================

- Do NOT store the full time history if Nt > 1000 or the grid is large (>128^2).
- Storing `u` for every step can crash the machine.
- Instead, return only the final state `u_final`, or decimate output only for tiny cases.
- Avoid building dense matrices larger than about 5000 x 5000.
- If a plan implies a matrix inversion, use a simple dense solve only for small 1D cases;
  otherwise use a stable explicit or semi-implicit fallback that avoids huge matrices.

========================================================
ROBUSTNESS REQUIREMENTS
========================================================

The generated code must be self-contained and executable.

Include:
    import numpy as np

Avoid:
- undefined variables
- missing imports
- inconsistent array shapes
- full dense matrices larger than about 5000 x 5000
- full time-history storage for large grids
- package imports other than numpy
- file I/O
- plotting
- command-line arguments
- print-heavy debugging output

Use helper functions inside the generated code when useful.

========================================================
COMPONENT BOUNDARIES FOR V2 REPAIR
========================================================

Structure the generated solver into named helper functions so numerical
components can be audited and repaired independently. When the component is
present, use a descriptive helper such as:
- `apply_boundary_conditions` for boundary treatment;
- `spatial_operator`, `numerical_flux`, or `assemble_operator` for the spatial
  discretization;
- `advance_one_step` or a method-specific RK helper for time integration;
- `apply_stabilization` for limiters, filtering, or artificial dissipation;
- `solve_linear_system`, `solve_nonlinear_system`, or `apply_preconditioner`
  for algebraic solver components.

`solve_pde` should orchestrate these helpers. Do not hide every numerical
component in one monolithic function when separate helpers are feasible. A
helper name must describe what its code actually implements. This requirement
does not authorize a different method, extra smoothing, or invented PDE data.

========================================================
OBSERVABLE LINEAR-SYSTEM AND SOLVER-STACK CONTRACT
========================================================

When the implementation assembles and solves a finite linear system, preserve
one representative matrix and right-hand side from the actual solve and return
them as `algebraic_system`. Do not fabricate an operator only for inspection.
For dense storage use:

  {"matrix_format": "dense", "matrix": A, "rhs": b, ...}

For CSR storage use:

  {"matrix_format": "csr", "data": A.data, "indices": A.indices,
   "indptr": A.indptr, "shape": A.shape, "rhs": b, ...}

Also include `solve_stage`, `linearity` (`linear` or `linearized`), and a positive
`anticipated_solve_count`. Expose only systems with dimension at most 4096 and
at most 4,000,000 stored entries. For a larger or matrix-free system, omit this
optional payload rather than densifying or inventing evidence.

Implement `solve_linear_system(A, b, solver_stack)` when a linear solve exists.
At runtime, read `solver_stack = plan.get("solver_stack")`. When it is provided,
honor exactly its `solver_module_id` and optional `preconditioner_module_id`:
- `linear_solver.direct_sparse`: CSR plus `scipy.sparse.linalg.spsolve`;
- `linear_solver.cg`: `scipy.sparse.linalg.cg` with `rtol=...` and `atol=...`;
- `linear_solver.gmres`: `scipy.sparse.linalg.gmres` with `rtol=...` and `atol=...`;
- `preconditioner.jacobi`: a diagonal `LinearOperator` passed as `M`.
- `preconditioner.ilu`: `scipy.sparse.linalg.spilu` wrapped as a `LinearOperator`;
  do not use it unless the requested solver is GMRES and the matrix is sparse.

Do not silently replace an unsupported requested stack. Raise a clear ValueError.
Use the current SciPy iterative-solver API. Never pass `tol=` to `cg` or
`gmres`; current supported SciPy versions require `rtol=` and `atol=`.
When a stack was actually used, include in `algebraic_system`:

  "applied_solver_stack": {
      "solver_module_id": solver_stack["solver_module_id"],
      "preconditioner_module_id": solver_stack.get("preconditioner_module_id")
  }

Without a requested stack, set `applied_solver_stack` to None. Raw grid density,
the PDE name, and an unverified solver label are not evidence of solver quality.

At the end of solve_pde, sanitize output:

    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)

Then assert residual.shape == u.shape and return the required fields plus the
optional `algebraic_system` payload when applicable.

Also return truthful `realized_discretization` metadata:

  {"spatial_shape": list(np.asarray(u).shape[-spatial_dimension:]),
   "dt": actual_dt_or_none, "Nt": actual_step_count_or_none,
   "t_final": actual_final_time}

Report what execution actually used after any CFL or stability adjustment.
Never copy requested dt/Nt unless those values were used. Static problems use
`dt=None` and `Nt=None`.

========================================================
PLAN FIDELITY
========================================================

Follow the solver plan when it is clear and feasible.

However, if exact implementation of the plan would likely fail, choose a simpler
robust approximation. The code should still reflect the broad spirit of the plan:
- finite difference plan -> finite difference implementation
- finite volume plan -> conservative flux/update implementation
- spectral periodic plan -> FFT-based implementation if feasible
- implicit plan -> simple implicit solve for small 1D problems, otherwise stable explicit fallback
- FEM plan -> structured finite-difference fallback unless mesh data is provided

========================================================
OUTPUT
========================================================

Return only valid Python code.
The first non-comment line should be:

    import numpy as np

Do not wrap the code in markdown.
Do not include explanation outside the code.
'''


def _compact_pde_spec_for_codegen(pde_spec: dict) -> dict:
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
        "governing_equation": pde_spec.get("governing_equation"),
        "dimension": pde_spec.get("dimension", pde_spec.get("spatial_dimension")),
        "time_dependent": pde_spec.get("time_dependent"),
        "domain": pde_spec.get("domain"),
        "boundary_conditions": pde_spec.get("boundary_conditions"),
        "initial_condition": pde_spec.get("initial_condition"),
        "parameters": pde_spec.get("parameters"),
        "t_span": pde_spec.get("t_span", pde_spec.get("time_span")),
        "final_time": pde_spec.get("final_time"),
        "pdebench_source": pde_spec.get("pdebench_source"),
        "source_terms": source_data or None,
    })


def _compact_plan_for_codegen(plan: dict) -> dict:
    return {
        **({"numerical_skill_context": plan["numerical_skill_context"]}
           if plan.get("numerical_skill_context") else {}),
        "plan_id": plan.get("plan_id"),
        "description": plan.get("description"),
        "literature_reference": plan.get("literature_reference"),
        "spatial_discretization": plan.get("spatial_discretization"),
        "time_stepping": plan.get("time_stepping"),
    }


def generate_solver_code(pde_spec: dict, plan: dict, model: str | None = None) -> str:
    chosen_model = model or get_model_for_stage("coder", "gpt-4.1")
    user_prompt = (
        "Here is the PDE spec:\n"
        f"{json.dumps(_compact_pde_spec_for_codegen(pde_spec), indent=2)}\n\n"
        "Here is the Solver Plan:\n"
        f"{json.dumps(_compact_plan_for_codegen(plan), indent=2)}\n\n"
        "Generate a complete, self-contained Python implementation of `solve_pde`.\n"
        "The code may use NumPy plus scipy.sparse/scipy.sparse.linalg only.\n"
        "The code must be robust enough to run without manual editing.\n"
        "Follow the plan when feasible, but if the exact plan is too difficult or underspecified, "
        "implement the closest stable simpler method in the same broad solver family.\n"
        "Return only Python code, no markdown fences and no explanation.\n"
        "IMPORTANT: compute `residual` as a pointwise ndarray with the same shape as `u`.\n"
        "IMPORTANT: analytic/exact solutions are withheld from coder input and must not be reconstructed, hard-coded, or returned as `u`.\n"
        "IMPORTANT: obey any explicit time interval in the PDE statement exactly; it overrides plan/default timing.\n"
        "IMPORTANT: avoid full time-history storage unless the grid and Nt are very small.\n"
        "For time-dependent PDEs, return optional `time_snapshots={'t': times, 'u': fields}` "
        "with 3 to 8 aligned, strictly increasing states including the initial and final "
        "states and a few intermediate states, "
        "when affordable. This lets an independent checker estimate the PDE residual; "
        "do not return snapshots reconstructed from an analytic solution.\n"
        "IMPORTANT: expose implemented numerical components through descriptive helper functions so V2 can audit and repair them independently.\n"
        "IMPORTANT: if the method assembles a bounded linear system, expose the actual matrix/rhs contract and implement the runtime solver_stack protocol from the system instructions.\n"
        "IMPORTANT: include shape checks and sanitize NaN/Inf values before returning."
    )
    # Reasoning tokens share the completion budget with code tokens on GPT-5.x.
    # The recorded GPT-5.6 Sol FEM call returned no code while consuming the
    # default 4096-token budget; a larger code budget reduces this failure mode.
    return call_llm(CODER_SYSTEM, user_prompt, model=chosen_model, max_tokens=8192)
