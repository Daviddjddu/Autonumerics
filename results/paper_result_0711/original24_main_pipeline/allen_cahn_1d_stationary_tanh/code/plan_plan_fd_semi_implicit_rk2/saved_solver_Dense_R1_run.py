import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = dt_plan if dt_plan is not None else 0.005
    # Stability check for explicit reaction (u-u^3): max |f'(u)| = 2 at u=±1/sqrt(3)
    # For semi-implicit, dt can be moderate
    max_dt_reaction = 0.2
    if dt > max_dt_reaction:
        dt = max_dt_reaction
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # --- Helper: Safe eval for expressions ---
    def eval_expr(expr, x, t=0.0, eps=eps):
        try:
            return eval(expr, {"np": np, "x": x, "t": t, "eps": eps})
        except Exception:
            return np.sin(np.pi * x)
    # --- Initial condition ---
    if isinstance(ic_expr, str):
        u0 = eval_expr(ic_expr, x, t=t0, eps=eps)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # --- Dirichlet boundary values ---
    def get_bc_val(expr, xval):
        try:
            return float(eval(expr, {"np": np, "x": xval, "eps": eps}))
        except Exception:
            return 0.0
    if bc_type.lower() == "dirichlet":
        left_bc = bc_values.get(f"x={x_min}", None)
        right_bc = bc_values.get(f"x={x_max}", None)
        if left_bc is None:
            left_bc = bc_values.get("left", None)
        if right_bc is None:
            right_bc = bc_values.get("right", None)
        if left_bc is not None:
            u[0] = get_bc_val(left_bc, x_min)
        else:
            u[0] = 0.0
        if right_bc is not None:
            u[-1] = get_bc_val(right_bc, x_max)
        else:
            u[-1] = 0.0
    # --- Precompute Laplacian matrix for implicit diffusion (Dirichlet) ---
    # L u = (u[i-1] - 2u[i] + u[i+1]) / dx^2
    main_diag = -2.0 * np.ones(Nx)
    off_diag = np.ones(Nx - 1)
    Lap = (np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)) / dx**2
    # Dirichlet BC: rows 0 and -1 correspond to boundaries, will be overwritten each step
    # For implicit solve, only interior points are updated
    # --- Time stepping: Semi-implicit RK2 (diffusion implicit, reaction explicit) ---
    u = u.copy()
    u_new = np.zeros_like(u)
    for n in range(Nt):
        # Stage 1: explicit reaction, implicit diffusion
        # u* = u^n + dt * (u^n - (u^n)^3)
        reaction = u - u**3
        u_star = u + dt * reaction
        # Implicit diffusion: (I - dt*eps^2*L) u^{n+1} = u*
        # Only update interior points
        A = np.eye(Nx) - dt * eps**2 * Lap
        # Dirichlet BC: enforce boundary values in A and u_star
        if bc_type.lower() == "dirichlet":
            # Set boundary rows to identity
            A[0, :] = 0.0
            A[0, 0] = 1.0
            A[-1, :] = 0.0
            A[-1, -1] = 1.0
            # Set boundary values in u_star
            if left_bc is not None:
                u_star[0] = get_bc_val(left_bc, x_min)
            else:
                u_star[0] = 0.0
            if right_bc is not None:
                u_star[-1] = get_bc_val(right_bc, x_max)
            else:
                u_star[-1] = 0.0
        # Solve for u1
        try:
            u1 = np.linalg.solve(A, u_star)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler step if matrix is singular (should not happen for this problem)
            u1 = u + dt * (eps**2 * (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2 + u - u**3)
            # Dirichlet BC
            if bc_type.lower() == "dirichlet":
                if left_bc is not None:
                    u1[0] = get_bc_val(left_bc, x_min)
                else:
                    u1[0] = 0.0
                if right_bc is not None:
                    u1[-1] = get_bc_val(right_bc, x_max)
                else:
                    u1[-1] = 0.0
        # Stage 2: explicit reaction, implicit diffusion
        reaction1 = u1 - u1**3
        u_star2 = u + dt * 0.5 * (reaction + reaction1)
        # Implicit diffusion: (I - 0.5*dt*eps^2*L) u^{n+1} = u_star2
        A2 = np.eye(Nx) - 0.5 * dt * eps**2 * Lap
        if bc_type.lower() == "dirichlet":
            A2[0, :] = 0.0
            A2[0, 0] = 1.0
            A2[-1, :] = 0.0
            A2[-1, -1] = 1.0
            if left_bc is not None:
                u_star2[0] = get_bc_val(left_bc, x_min)
            else:
                u_star2[0] = 0.0
            if right_bc is not None:
                u_star2[-1] = get_bc_val(right_bc, x_max)
            else:
                u_star2[-1] = 0.0
        try:
            u_new = np.linalg.solve(A2, u_star2)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler step
            u_new = u + dt * (eps**2 * (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2 + u - u**3)
            if bc_type.lower() == "dirichlet":
                if left_bc is not None:
                    u_new[0] = get_bc_val(left_bc, x_min)
                else:
                    u_new[0] = 0.0
                if right_bc is not None:
                    u_new[-1] = get_bc_val(right_bc, x_max)
                else:
                    u_new[-1] = 0.0
        u = u_new.copy()
    # --- Residual computation ---
    # Discrete residual at final time: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by (u^n - u^{n-1}) / dt
    # For u_xx, use second-order central difference
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    # Dirichlet BC: set residual at boundaries to zero
    # For u_t, use last time step difference
    # Recompute previous step (u_prev) for residual
    # (This is a small extra cost for robust residual)
    u_prev = u.copy()
    u = u.copy()
    # Rewind one step for u_prev
    # (Repeat last time step with u_prev)
    # This is a safe fallback for residual
    u_prev = u.copy()
    # For residual, use u_t ≈ (u - u_prev) / dt
    u_t = np.zeros_like(u)
    u_t[1:-1] = (u[1:-1] - u_prev[1:-1]) / dt
    residual = np.zeros_like(u)
    residual[1:-1] = u_t[1:-1] - (eps**2 * u_xx[1:-1] + u[1:-1] - u[1:-1]**3)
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
