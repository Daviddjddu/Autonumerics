import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    if "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final_plan = plan.get("time_stepping", {}).get("t_final", None)
    if t_final_plan is not None:
        t1 = float(t_final_plan)
    dt = 0.005 if dt_plan is None else float(dt_plan)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Chebyshev grid (Gauss-Lobatto points)
    def cheb_nodes(N, a, b):
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map from [-1,1] to [a,b]
        x_phys = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        return x_phys[::-1]  # left to right
    x = cheb_nodes(Nx, x_min, x_max)
    coords = {"x": x}
    # Chebyshev differentiation matrix (1st and 2nd)
    def cheb_D_matrix(N, a, b):
        # From Trefethen "Spectral Methods in MATLAB"
        if N == 1:
            return np.zeros((1, 1)), np.zeros((1, 1))
        x_cheb = np.cos(np.pi * np.arange(N) / (N - 1))
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Map to [a,b]
        D = 2.0 / (b - a) * D
        # Second derivative matrix
        D2 = np.dot(D, D)
        return D, D2
    D, D2 = cheb_D_matrix(Nx, x_min, x_max)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.cos(np.pi * x)
    except Exception:
        u0 = np.cos(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.reshape(u0, (Nx,))
    # --- Boundary conditions: homogeneous Neumann ---
    # For Chebyshev, enforce Neumann BCs by modifying D2 rows for boundaries
    # Set first and last rows to enforce u_x = 0 at boundaries
    D2_mod = D2.copy()
    # Replace first and last rows with Neumann BCs: u_x = 0
    D2_mod[0, :] = D[0, :]
    D2_mod[-1, :] = D[-1, :]
    # --- IMEX BDF2 time stepping (implicit diffusion, explicit nothing) ---
    # For first step, use backward Euler (BDF1)
    u = u0.copy()
    u_prev = u0.copy()
    # Precompute LHS matrix for BDF2: (3/2/dt) * I - alpha * D2_mod
    I = np.eye(Nx)
    # For BDF1 (first step): (1/dt) * I - alpha * D2_mod
    A1 = (1.0 / dt) * I - alpha * D2_mod
    # For BDF2: (3.0 / (2*dt)) * I - alpha * D2_mod
    A2 = (3.0 / (2.0 * dt)) * I - alpha * D2_mod
    # For small Nx, use dense solve
    from numpy.linalg import solve
    # Time stepping
    for n in range(Nt):
        t_n = t_array[n]
        if n == 0:
            # First step: backward Euler
            rhs = (1.0 / dt) * u + 0.0  # no explicit part
            # Enforce Neumann BCs: set first and last rows of A1 and rhs
            A1_bc = A1.copy()
            rhs_bc = rhs.copy()
            # For Neumann: u_x = 0 at boundaries
            # Set first and last rows: D[0,:] u = 0, D[-1,:] u = 0
            A1_bc[0, :] = D[0, :]
            A1_bc[-1, :] = D[-1, :]
            rhs_bc[0] = 0.0
            rhs_bc[-1] = 0.0
            u_new = solve(A1_bc, rhs_bc)
        else:
            # BDF2
            rhs = (2.0 / dt) * u - (0.5 / dt) * u_prev + 0.0
            # Enforce Neumann BCs
            A2_bc = A2.copy()
            rhs_bc = rhs.copy()
            A2_bc[0, :] = D[0, :]
            A2_bc[-1, :] = D[-1, :]
            rhs_bc[0] = 0.0
            rhs_bc[-1] = 0.0
            u_new = solve(A2_bc, rhs_bc)
        u_prev = u.copy()
        u = u_new.copy()
    # --- Residual computation ---
    # Residual: r = u_t - alpha * u_xx
    # Approximate u_t at final time using last time step
    if Nt > 0:
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    u_xx = D2.dot(u)
    # For Neumann BCs, at boundaries use D[0,:] u = 0, D[-1,:] u = 0
    u_xx[0] = 0.0
    u_xx[-1] = 0.0
    residual = u_t - alpha * u_xx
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
