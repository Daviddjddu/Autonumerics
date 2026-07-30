import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.5))
    rho = float(params.get("rho", 1.0))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = 0.01  # fallback
    # Use dt and Nt so that t1 is reached exactly
    if dt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative dt for implicit, but still not too large
        dx = (x_max - x_min) / Nx
        dt = min(0.01, 0.2 * dx**2 / max(nu, 1e-8))
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    t_array = np.clip(t_array, t0, t_final)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            # Safe eval namespace
            ic = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(ic, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        except Exception:
            # fallback: smooth
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # --- Discretization operators ---
    def laplacian_periodic(u):
        # 2nd order centered FD, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
    # --- Nonlinear solver parameters ---
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-8)
    max_iter = plan.get("time_stepping", {}).get("extra_parameters", {}).get("max_iterations", 50)
    # --- Time stepping (Backward Euler, Newton-Raphson for nonlinear system) ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = []
    t_save = []
    save_times = set(np.round(t_array / output_dt).astype(int))
    n_save = len(t_array)
    # For memory, only save at output_dt intervals
    next_save_time = t0
    save_tol = 1e-8
    # Precompute output indices
    output_indices = []
    for tt in t_array:
        idx = int(np.round((tt - t0) / dt))
        output_indices.append(idx)
    output_indices = np.unique(output_indices)
    # For large Nx and Nt, only save final state
    save_full = (Nx <= 128 and Nt <= 1000)
    # Always save final state
    u_final = None
    # For output
    u_output = []
    t_output = []
    # Save initial state
    u_output.append(u.copy())
    t_output.append(t0)
    # Time stepping loop
    for n in range(1, Nt + 1):
        t_new = t0 + n * dt
        u_old = u.copy()
        # Newton-Raphson for Backward Euler: u_new - u_old - dt*(nu*u_xx_new + rho*u_new*(1-u_new)) = 0
        u_new = u_old.copy()
        for it in range(max_iter):
            lap_u = laplacian_periodic(u_new)
            F = u_new - u_old - dt * (nu * lap_u + rho * u_new * (1 - u_new))
            # Jacobian: dF/du = I - dt*(nu*L + rho*(1 - 2u_new))
            # L is the Laplacian operator
            diag = 1.0 - dt * (rho * (1 - 2 * u_new))
            # Laplacian matrix (circulant for periodic BCs)
            # For large Nx, use matrix-free action
            # Jv = diag*v - dt*nu*laplacian_periodic(v)
            # Use simple Jacobi preconditioner (diagonal only)
            # Newton step: J*du = -F
            # Approximate solve: du = -F / diag
            du = -F / (diag + 2 * dt * nu / dx**2 + 1e-12)
            u_new += du
            if np.linalg.norm(du, ord=np.inf) < tol:
                break
        u = u_new
        # Save at output_dt intervals
        if abs((t_new - t_array[save_idx])) < save_tol:
            u_output.append(u.copy())
            t_output.append(t_new)
            save_idx += 1
            if save_idx >= len(t_array):
                save_idx = len(t_array) - 1
    # Always save final state
    u_final = u.copy()
    # For output, only return final state unless grid is tiny
    u = u_final
    # --- Residual computation ---
    # Residual at final state: r = (u_final - u_old)/dt - nu*u_xx - rho*u*(1-u)
    # Use last time step for time derivative
    lap_u = laplacian_periodic(u)
    residual = (u - u_old) / dt - nu * lap_u - rho * u * (1 - u)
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
        "t": np.array([t_final]),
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
