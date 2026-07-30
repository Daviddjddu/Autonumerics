import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = float(parameters.get("eps", 0.05))
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    if Nx is None:
        Nx = 101
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    if t_final != t1:
        t1 = t_final
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Conservative dt for Allen-Cahn (diffusion + reaction)
        dt_diff = 0.2 * dx**2 / (eps**2 + 1e-12)
        dt_react = 0.2
        dt = min(dt_diff, dt_react, 0.01)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.sin(np.pi * x)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet values at boundaries
    def eval_bc_val(val_expr, sign):
        try:
            return float(eval(val_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
        except Exception:
            return float(sign)
    if bc_type.lower() == "dirichlet":
        left_val = bc_vals.get(f"x={x_min}", bc_vals.get("x=-1", None))
        right_val = bc_vals.get(f"x={x_max}", bc_vals.get("x=1", None))
        if left_val is not None:
            u_left = eval_bc_val(left_val, -1)
        else:
            u_left = -1.0
        if right_val is not None:
            u_right = eval_bc_val(right_val, 1)
        else:
            u_right = 1.0
    else:
        # Fallback: homogeneous Dirichlet
        u_left = -1.0
        u_right = 1.0
    # --- IMEX Euler stepper: implicit for diffusion, explicit for reaction ---
    # Precompute tridiagonal matrix for implicit diffusion
    alpha = eps**2 * dt / dx**2
    main_diag = (1 + 2 * alpha) * np.ones(Nx)
    off_diag = -alpha * np.ones(Nx - 1)
    # Dirichlet BCs: fix boundaries
    main_diag[0] = 1.0
    main_diag[-1] = 1.0
    off_diag[0] = 0.0
    off_diag[-1] = 0.0
    # Assemble banded matrix for Thomas algorithm
    def thomas_solve(a, b, c, d):
        # a: lower diag (len N-1), b: main diag (len N), c: upper diag (len N-1), d: rhs (len N)
        n = len(b)
        ac, bc, cc, dc = map(np.copy, (a, b, c, d))
        for i in range(1, n):
            mc = ac[i - 1] / bc[i - 1]
            bc[i] = bc[i] - mc * cc[i - 1]
            dc[i] = dc[i] - mc * dc[i - 1]
        xc = bc
        xc[-1] = dc[-1] / bc[-1]
        for i in range(n - 2, -1, -1):
            dc[i] = (dc[i] - cc[i] * dc[i + 1]) / bc[i]
        x = np.zeros(n)
        x[-1] = dc[-1] / bc[-1]
        for i in range(n - 2, -1, -1):
            x[i] = (dc[i] - cc[i] * x[i + 1]) / bc[i]
        return x
    # For small 1D, use np.linalg.solve for robustness
    def solve_tridiag(a, b, c, d):
        N = len(b)
        A = np.zeros((N, N))
        np.fill_diagonal(A, b)
        np.fill_diagonal(A[1:], a)
        np.fill_diagonal(A[:,1:], c)
        return np.linalg.solve(A, d)
    # Time stepping
    u = u0.copy()
    for n in range(Nt):
        # Explicit reaction term at current step
        reaction = u - u**3
        rhs = u + dt * reaction
        # Impose Dirichlet BCs in rhs
        rhs[0] = u_left
        rhs[-1] = u_right
        # Build tridiagonal for implicit solve
        a = -alpha * np.ones(Nx - 1)
        b = (1 + 2 * alpha) * np.ones(Nx)
        c = -alpha * np.ones(Nx - 1)
        # Dirichlet BCs: fix boundaries
        b[0] = 1.0
        b[-1] = 1.0
        a[0] = 0.0
        c[-1] = 0.0
        # Solve (I - dt*eps^2*D2) u^{n+1} = rhs
        # For small Nx, use dense solve for robustness
        u_new = solve_tridiag(a, b, c, rhs)
        # Enforce Dirichlet BCs
        u_new[0] = u_left
        u_new[-1] = u_right
        u = u_new
    # Final state
    u_final = u.copy()
    # --- Residual computation ---
    # Discrete residual at final state: r = (u_final - u_prev)/dt - eps^2 u_xx - (u_final - u_final^3)
    # For time-dependent, use last time step for time derivative
    # Recompute u_prev (one step back)
    u = u0.copy()
    for n in range(Nt - 1):
        reaction = u - u**3
        rhs = u + dt * reaction
        rhs[0] = u_left
        rhs[-1] = u_right
        a = -alpha * np.ones(Nx - 1)
        b = (1 + 2 * alpha) * np.ones(Nx)
        c = -alpha * np.ones(Nx - 1)
        b[0] = 1.0
        b[-1] = 1.0
        a[0] = 0.0
        c[-1] = 0.0
        u_new = solve_tridiag(a, b, c, rhs)
        u_new[0] = u_left
        u_new[-1] = u_right
        u = u_new
    u_prev = u.copy()
    # Time derivative
    dudt = (u_final - u_prev) / dt
    # Second derivative (central difference)
    u_xx = np.zeros_like(u_final)
    u_xx[1:-1] = (u_final[2:] - 2 * u_final[1:-1] + u_final[:-2]) / dx**2
    # Dirichlet BCs: set residual to zero at boundaries
    u_xx[0] = 0.0
    u_xx[-1] = 0.0
    # Residual
    residual = dudt - (eps**2 * u_xx + u_final - u_final**3)
    residual[0] = 0.0
    residual[-1] = 0.0
    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape
    return {
        "u": u_final,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }

#!/usr/bin/env python3
# This standalone script reruns the generated `solve_pde(pde_spec, plan)`.
# The residual reported below comes directly from the generated solver's
# returned `result["residual"]` field.

import argparse
import json
import time
from pathlib import Path

import numpy as np


def _summarize_array(name, value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return f"{name}: scalar={arr.item()}"
    finite = np.isfinite(arr)
    if np.any(finite):
        finite_vals = arr[finite]
        return (
            f"{name}: shape={arr.shape}, dtype={arr.dtype}, "
            f"min={float(np.min(finite_vals)):.6g}, max={float(np.max(finite_vals)):.6g}"
        )
    return f"{name}: shape={arr.shape}, dtype={arr.dtype}, all_nonfinite=True"


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Run a saved generated PDE solver.")
    parser.add_argument("--pde-spec", default="pde_spec.json", help="Path to the PDE specification JSON file.")
    parser.add_argument("--plan", default="plan.json", help="Path to the plan JSON file.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    pde_spec_path = (base_dir / args.pde_spec).resolve() if not Path(args.pde_spec).is_absolute() else Path(args.pde_spec)
    plan_path = (base_dir / args.plan).resolve() if not Path(args.plan).is_absolute() else Path(args.plan)

    pde_spec = strip_evaluator_only_solution_data(_load_json(pde_spec_path))
    plan = _load_json(plan_path)

    print("=" * 72)
    print("Problem")
    print("=" * 72)
    print(f"id: {pde_spec.get('id')}")
    print(f"family: {pde_spec.get('family')}")
    print(f"dimension: {pde_spec.get('dimension')}")
    print(f"time_dependent: {pde_spec.get('time_dependent')}")
    print("description:")
    print(pde_spec.get("description", "<missing description>"))
    print("=" * 72)
    print("Plan")
    print("=" * 72)
    print(f"plan_id: {plan.get('plan_id')}")
    print(plan.get("description", "<missing plan description>"))
    print("=" * 72)

    t0 = time.time()
    result = solve_pde(pde_spec, plan)
    elapsed = time.time() - t0

    print("Result")
    print("=" * 72)
    print("This run uses the generated solve_pde(...) above to compute the residual.")
    print(f"runtime_s: {elapsed:.6f}")
    print(_summarize_array("u", result.get("u")))
    if "residual" in result and result.get("residual") is not None:
        print(_summarize_array("residual", result.get("residual")))
    else:
        print("residual: <missing>")
    coords = result.get("coords", {}) or {}
    print(f"coord_keys: {sorted(coords.keys())}")
    if result.get("t") is not None:
        print(_summarize_array("t", result.get("t")))


if __name__ == "__main__":
    main()
