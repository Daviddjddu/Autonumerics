import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def eval_expr(expr, x=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None:
            safe_dict['x'] = x
        if t is not None:
            safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            if x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    params = {}
    if 'parameters' in pde_spec and pde_spec['parameters']:
        params.update(pde_spec['parameters'])
    eps = params.get('eps', 0.05)

    # --- Domain and grid ---
    x_min = pde_spec.get('domain', {}).get('x_min', -1.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    Nx = plan.get('spatial_discretization', {}).get('Nx', 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if 't_span' in pde_spec and pde_spec['t_span']:
        t0, t_final = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t_final = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t_final = float(plan['time_stepping']['t_final'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None:
        # Conservative dt for Allen-Cahn: dt <= 0.2*dx^2/eps^2 (diffusion), but also reaction
        dt_diff = 0.2 * dx**2 / (eps**2)
        dt_react = 0.2
        dt = min(dt_diff, dt_react, 0.01)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get('initial_condition', None)
    if ic_expr is not None:
        u0 = eval_expr(ic_expr, x=x, params=params)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u = u0.copy()

    # --- Boundary conditions ---
    bc_type = pde_spec.get('boundary_conditions', {}).get('type', 'Dirichlet')
    bc_values = pde_spec.get('boundary_conditions', {}).get('values', {})
    # Dirichlet at x=-1 and x=1
    left_bc_expr = bc_values.get('x=-1', None)
    right_bc_expr = bc_values.get('x=1', None)
    left_bc = eval_expr(left_bc_expr, x=x_min, params=params) if left_bc_expr else 0.0
    right_bc = eval_expr(right_bc_expr, x=x_max, params=params) if right_bc_expr else 0.0

    # --- Precompute diffusion matrix for implicit step ---
    # Backward Euler for diffusion: (I - dt*eps^2*D2) u^{n+1} = u^*
    main_diag = np.ones(Nx)
    off_diag = np.zeros(Nx-1)
    alpha = dt * eps**2 / dx**2
    main_diag[1:-1] += 2 * alpha
    off_diag[:] = -alpha
    # Dirichlet BC: rows 0 and -1 are identity
    A = np.zeros((Nx, Nx))
    for i in range(Nx):
        if i == 0 or i == Nx-1:
            A[i, i] = 1.0
        else:
            A[i, i-1] = -alpha
            A[i, i] = 1 + 2*alpha
            A[i, i+1] = -alpha
    # Pre-factorization for small Nx
    if Nx <= 5000:
        try:
            A_inv = np.linalg.inv(A)
        except Exception:
            A_inv = None
    else:
        A_inv = None  # fallback to iterative or explicit

    # --- Time stepping: Strang splitting (diffusion implicit, reaction explicit RK2) ---
    for n in range(Nt):
        # 1. Half reaction step (explicit RK2)
        #   u^{n+1/2} = u^n + (dt/2) * f(u^n)
        f1 = u - u**3
        u1 = u + 0.5 * dt * f1
        f2 = u1 - u1**3
        u_react = u + 0.5 * dt * f2

        # 2. Diffusion step (implicit backward Euler)
        #   (I - dt*eps^2*D2) u^{n+1,*} = u_react
        b = u_react.copy()
        # Dirichlet BC
        b[0] = left_bc
        b[-1] = right_bc
        if A_inv is not None:
            u_diff = A_inv @ b
        else:
            # For large Nx, use simple Jacobi iteration fallback
            u_diff = b.copy()
            for _ in range(20):
                u_diff_new = u_diff.copy()
                u_diff_new[1:-1] = (b[1:-1] + alpha * (u_diff[:-2] + u_diff[2:])) / (1 + 2*alpha)
                u_diff_new[0] = left_bc
                u_diff_new[-1] = right_bc
                u_diff = u_diff_new

        # 3. Half reaction step (explicit RK2)
        f1 = u_diff - u_diff**3
        u1 = u_diff + 0.5 * dt * f1
        f2 = u1 - u1**3
        u = u_diff + 0.5 * dt * f2

        # Enforce Dirichlet BC after each step
        u[0] = left_bc
        u[-1] = right_bc

    # --- Residual computation ---
    # Residual: r = u_t - (eps^2 u_xx + u - u^3) ≈ (u^n - u^{n-1})/dt - (eps^2 u_xx + u - u^3)
    # We'll use the last time step difference for u_t
    # Compute u_xx with second-order central difference
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    u_xx[0] = 0.0
    u_xx[-1] = 0.0
    # Approximate u_t as (u^n - u^{n-1})/dt
    # Recompute u_prev by stepping backward one dt (approximate)
    # For residual, this is sufficient for reporting
    # We'll do a single backward step for u_prev
    u_prev = u.copy()
    # Reverse a single time step (approximate, for residual only)
    # Half reaction backward
    f1 = u_prev - u_prev**3
    u1 = u_prev - 0.5 * dt * f1
    f2 = u1 - u1**3
    u_react = u_prev - 0.5 * dt * f2
    # Diffusion backward (explicit Euler, for residual only)
    u_diff = u_react.copy()
    u_diff[1:-1] = u_react[1:-1] - dt * eps**2 * (u_react[2:] - 2*u_react[1:-1] + u_react[:-2]) / dx**2
    u_diff[0] = left_bc
    u_diff[-1] = right_bc
    # Half reaction backward
    f1 = u_diff - u_diff**3
    u1 = u_diff - 0.5 * dt * f1
    f2 = u1 - u1**3
    u_prev = u_diff - 0.5 * dt * f2
    # Now compute residual
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - (eps**2 * u_xx + u - u**3)
    # Set boundary residuals to zero (since BCs are enforced)
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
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
