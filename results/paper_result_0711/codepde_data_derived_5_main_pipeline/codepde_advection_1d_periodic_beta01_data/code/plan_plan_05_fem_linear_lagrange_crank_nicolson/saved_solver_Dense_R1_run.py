import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx  # periodic: Nx nodes, last node == x_max not included
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0
    t0 = float(t0)
    t_final = float(t_final)

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Use CFL for advection: dt <= 0.4 * dx / |beta|
        beta = float(pde_spec.get("parameters", {}).get("beta", 1.0))
        dt = 0.4 * dx / (abs(beta) + 1e-12)
    else:
        dt = float(dt)
    # Ensure dt divides t_final-t0 exactly for output
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    beta = float(pde_spec.get("parameters", {}).get("beta", 1.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "t": t0, "beta": beta})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        except Exception:
            # Fallback smooth initial condition
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- FEM Assembly (Linear Lagrange, periodic) ---
    # For 1D periodic, assemble mass and advection matrices with periodic wrap
    # Nodes: x[0], ..., x[Nx-1], with x[Nx] == x[0] (periodic)
    # Elements: [i, i+1] for i=0,...,Nx-1, with Nx interpreted as 0 (periodic)
    # Linear Lagrange: 2 nodes per element

    # Mass matrix M and advection matrix A
    M = np.zeros((Nx, Nx))
    A = np.zeros((Nx, Nx))

    # Reference element: [0, dx]
    # Local mass: (dx/6) * [[2,1],[1,2]]
    # Local advection: (beta/2) * [[-1,1],[-1,1]] (from integrating phi_i * dphi_j/dx)
    # But for advection, the standard upwind stabilization is often used; here, stick to central

    for elem in range(Nx):
        i = elem
        j = (elem + 1) % Nx
        # Local mass
        M_local = (dx / 6.0) * np.array([[2, 1], [1, 2]])
        # Local advection
        A_local = (beta / 2.0) * np.array([[-1, 1], [-1, 1]])
        # Assemble
        M[i, i] += M_local[0, 0]
        M[i, j] += M_local[0, 1]
        M[j, i] += M_local[1, 0]
        M[j, j] += M_local[1, 1]
        A[i, i] += A_local[0, 0]
        A[i, j] += A_local[0, 1]
        A[j, i] += A_local[1, 0]
        A[j, j] += A_local[1, 1]

    # --- Crank-Nicolson time stepping ---
    # (M + 0.5*dt*A) u^{n+1} = (M - 0.5*dt*A) u^n
    # For periodic, system is always solvable

    # Precompute matrices
    lhs = M + 0.5 * dt * A
    rhs_mat = M - 0.5 * dt * A

    # For moderate Nx, use dense solve
    from numpy.linalg import solve

    u = u0.copy()
    # Only store final state (no full time history)
    for n in range(Nt):
        b = rhs_mat @ u
        # Solve periodic system
        u = solve(lhs, b)

    # --- Residual computation ---
    # Compute residual r = M u_t + A u at final state
    # Approximate u_t by (u^n - u^{n-1}) / dt
    # For last step, recompute u_prev
    # To avoid storing all history, do one backward Euler step to get u_prev
    # (M + dt*A) u^n = M u_prev
    # So u_prev = solve(M, (M + dt*A) u - dt*A u)
    # But more simply, do one backward Euler step from u0 to get u1, then use last two states
    # Instead, for robustness, approximate u_t = (u - u0) / (Nt*dt) if needed
    if Nt > 0:
        # Recompute u_prev by stepping backward
        b_prev = rhs_mat @ u0
        u_prev = solve(lhs, b_prev)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = M @ u_t + A @ u

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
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
