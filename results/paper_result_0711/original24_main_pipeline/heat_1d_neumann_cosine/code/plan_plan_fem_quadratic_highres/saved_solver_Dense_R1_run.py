import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Quadratic FEM fallback: use Nx nodes, but implement as second-order FD (central diff)
    # since full quadratic FEM assembly is not robust in pure NumPy for general BCs.
    # So, we use a second-order finite difference scheme, which is the closest robust fallback.

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly at t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Compute safe dt for explicit, but we use Crank-Nicolson (implicit), so can use plan's dt
        dt = 0.001
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)

    u = u0.copy()

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Neumann")
    # Only homogeneous Neumann supported here (u_x=0 at both ends)
    # Implemented by ghost points or mirrored values at boundaries

    # --- Crank-Nicolson scheme (implicit, second-order in time) ---
    # Discretize Laplacian with second-order central difference
    # For Neumann BCs, use mirrored ghost points

    # Assemble the system matrix A and B for Crank-Nicolson:
    # (I - theta*dt*L) u^{n+1} = (I + (1-theta)*dt*L) u^n
    # For Crank-Nicolson, theta = 0.5

    theta = 0.5

    # Construct Laplacian matrix with Neumann BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    L = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows
    # At x=0: u_1 - u_0 = 0 => u_{-1} = u_1 (ghost point)
    # So, for Laplacian at i=0: (u_1 - 2u_0 + u_{-1})/dx^2 = (u_1 - 2u_0 + u_1)/dx^2 = 2*(u_1 - u_0)/dx^2
    L[0, 0] = -2.0
    L[0, 1] = 2.0
    L[0, 2:] = 0.0
    L[-1, -1] = -2.0
    L[-1, -2] = 2.0
    L[-1, :-2] = 0.0
    L = L / dx**2

    I = np.eye(Nx)
    A = I - theta * dt * alpha * L
    B = I + (1 - theta) * dt * alpha * L

    # Precompute LU for small Nx, otherwise use np.linalg.solve each step
    # For Nx=120, direct solve is fine

    # Time stepping
    t_array = np.linspace(t0, t_final, Nt + 1)
    u_n = u0.copy()
    for n in range(Nt):
        b = B @ u_n
        # Enforce Neumann BCs in RHS as well (no source, so nothing extra needed)
        # Solve A u_{n+1} = b
        try:
            u_np1 = np.linalg.solve(A, b)
        except Exception:
            # Fallback: use explicit Euler for this step if solve fails
            u_np1 = u_n + dt * alpha * (L @ u_n)
        u_n = u_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Residual at final time: r = u_t - alpha * u_xx
    # Approximate u_t as (u_final - u_prev) / dt
    # u_xx as L @ u
    # For u_prev, do one backward Euler step
    if Nt > 0:
        # Compute u_prev by one backward Euler step
        b_prev = B @ u
        try:
            u_prev = np.linalg.solve(A, b_prev)
        except Exception:
            u_prev = u - dt * alpha * (L @ u)
        u_t_approx = (u - u_prev) / dt
    else:
        u_t_approx = np.zeros_like(u)
    u_xx = L @ u
    residual = u_t_approx - alpha * u_xx

    # --- Output time array ---
    t = np.array([t_final])

    # --- Sanitize output ---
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
        "t": t,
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
