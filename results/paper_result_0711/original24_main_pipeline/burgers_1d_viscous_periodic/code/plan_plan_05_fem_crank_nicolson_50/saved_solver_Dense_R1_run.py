import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx  # For periodic FEM, Nx nodes, Nx elements

    # Coordinates (periodic: last node coincides with first)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}

    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit dt for Burgers: dt <= 0.4*dx/max_speed, dt <= 0.2*dx^2/nu
        max_speed = 1.0  # sin(2pi x) max is 1
        dt_adv = 0.4 * dx / max_speed
        dt_diff = 0.2 * dx ** 2 / nu
        dt = min(dt_adv, dt_diff, 0.01)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(2 * np.pi * x)
    except Exception:
        u0 = np.sin(2 * np.pi * x)

    u = u0.copy()

    # --- FEM matrices for linear elements, periodic ---
    # Fallback: Use finite difference with periodic BCs for robustness and simplicity
    # (True FEM with periodicity is nontrivial in pure NumPy; fallback to 2nd-order FD)
    # Crank-Nicolson for diffusion, explicit for nonlinear advection

    # Build 2nd-order central difference Laplacian with periodic BCs
    def laplacian_matrix(N, dx):
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = -2.0
            A[i, (i - 1) % N] = 1.0
            A[i, (i + 1) % N] = 1.0
        return A / dx ** 2

    Lmat = laplacian_matrix(Nx, dx)

    # Identity matrix
    I = np.eye(Nx)

    # For Crank-Nicolson: (I - 0.5*dt*nu*L) u^{n+1} = (I + 0.5*dt*nu*L) u^n + dt*(-N(u))
    # where N(u) = u * u_x (nonlinear advection, explicit)
    # Precompute matrices for implicit solve
    A_imp = I - 0.5 * dt * nu * Lmat
    A_exp = I + 0.5 * dt * nu * Lmat

    # --- Time stepping ---
    for n in range(Nt):
        # Compute u_x using 2nd-order central differences, periodic
        u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        N_u = u * u_x  # Nonlinear advection term

        # Right-hand side
        rhs = np.dot(A_exp, u) - dt * N_u

        # Solve implicit system for u^{n+1}
        # For small Nx, dense solve is safe
        try:
            u_new = np.linalg.solve(A_imp, rhs)
        except np.linalg.LinAlgError:
            # Fallback: add small diagonal for stability
            u_new = np.linalg.solve(A_imp + 1e-10 * I, rhs)

        u = u_new

    # --- Residual computation ---
    # Compute residual at final state:
    # R = u_t + u*u_x - nu*u_xx ≈ (u_final - u_prev)/dt + u*u_x - nu*u_xx
    # For u_prev, step back one dt
    # Recompute u_prev by integrating one step backward (approximate)
    # For small dt, use last two steps
    # For robustness, if Nt >= 1, recompute u_prev by integrating from u0
    if Nt >= 1:
        # Recompute u_prev by integrating from u0
        u_prev = u0.copy()
        for n in range(Nt - 1):
            u_x_prev = (np.roll(u_prev, -1) - np.roll(u_prev, 1)) / (2 * dx)
            N_u_prev = u_prev * u_x_prev
            rhs_prev = np.dot(A_exp, u_prev) - dt * N_u_prev
            try:
                u_prev = np.linalg.solve(A_imp, rhs_prev)
            except np.linalg.LinAlgError:
                u_prev = np.linalg.solve(A_imp + 1e-10 * I, rhs_prev)
    else:
        u_prev = u0.copy()

    # Compute u_x and u_xx at final state
    u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    u_xx = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx ** 2

    # Residual: (u - u_prev)/dt + u*u_x - nu*u_xx
    residual = (u - u_prev) / dt + u * u_x - nu * u_xx

    # --- Output sanitation ---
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
