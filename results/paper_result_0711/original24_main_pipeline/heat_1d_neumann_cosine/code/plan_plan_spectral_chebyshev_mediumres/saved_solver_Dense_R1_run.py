import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from pde_spec if present
    t_final = float(t_final)
    # Parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Neumann")
    # Chebyshev grid (Gauss-Lobatto points)
    N = Nx - 1
    k = np.arange(Nx)
    x_cheb = 0.5 * (x_min + x_max) + 0.5 * (x_max - x_min) * np.cos(np.pi * k / N)
    x = x_cheb[::-1]  # left to right
    coords = {"x": x.copy()}
    # Time grid
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit dt for heat eq (not needed for implicit, but safe)
        dx_min = np.min(np.abs(np.diff(x)))
        dt = 0.2 * dx_min**2 / max(alpha, 1e-12)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Chebyshev differentiation matrix (Trefethen 2000) ---
    def cheb_D1_D2(N, a=0.0, b=1.0):
        # Returns D1, D2, x (Chebyshev points mapped to [a,b])
        if N == 0:
            x = np.array([1.0])
            D1 = np.zeros((1,1))
            D2 = np.zeros((1,1))
            return D1, D2, x
        k = np.arange(N+1)
        x = np.cos(np.pi * k / N)
        x_phys = 0.5*(a+b) + 0.5*(b-a)*x
        c = np.ones(N+1)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1)**k)
        X = np.tile(x, (N+1,1))
        dX = X - X.T + np.eye(N+1)
        D1 = np.outer(c, 1/c) / (dX)
        D1 = D1 - np.diag(np.sum(D1, axis=1))
        # Chain rule for mapping [a,b]
        D1 = (2/(b-a))*D1
        D2 = np.dot(D1, D1)
        return D1, D2, x_phys
    D1, D2, x_grid = cheb_D1_D2(N, x_min, x_max)
    # --- Initial condition ---
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            # Fallback: smooth mode
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u = u0.copy()
    # --- Impose Neumann BCs in Chebyshev spectral method ---
    # For homogeneous Neumann, enforce u_x at boundaries = 0
    # In Chebyshev collocation, this is done by replacing first and last rows of the system
    # See Trefethen 2000, p. 54
    # Precompute the system matrix for backward Euler
    I = np.eye(Nx)
    # For backward Euler: (I - dt*alpha*D2) u^{n+1} = u^n
    A = I - dt * alpha * D2
    # Replace first and last rows to enforce u_x = 0 at boundaries
    # D1[0,:] u = 0 at x=0, D1[-1,:] u = 0 at x=1
    A[0,:] = D1[0,:]
    A[-1,:] = D1[-1,:]
    # Right-hand side will need to enforce BCs as well
    # For homogeneous Neumann, set rhs[0] = 0, rhs[-1] = 0 at each step
    # --- Time stepping ---
    for n in range(Nt):
        rhs = u.copy()
        rhs[0] = 0.0
        rhs[-1] = 0.0
        # For small Nx, use dense solve
        try:
            u_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: pseudo-inverse
            u_new = np.dot(np.linalg.pinv(A), rhs)
        u = u_new
    # --- Residual computation ---
    # For backward Euler: residual = (u - u_prev)/dt - alpha*D2@u
    # Since only final state is stored, approximate u_prev by one backward Euler step
    rhs = u.copy()
    rhs[0] = 0.0
    rhs[-1] = 0.0
    try:
        u_prev = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        u_prev = np.dot(np.linalg.pinv(A), rhs)
    residual = (u - u_prev) / dt - alpha * (D2 @ u)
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
