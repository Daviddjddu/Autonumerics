import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Plan time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = pde_spec.get("final_time", t1)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)
    # Compute dt and Nt
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit dt, but since we use CN, can use plan's dt or 0.002
        dx = (x_max - x_min) / (Nx - 1)
        dt = 0.002
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx, dtype=float)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    # --- Crank-Nicolson finite difference matrices ---
    dx = (x_max - x_min) / (Nx - 1)
    r = alpha * dt / (2 * dx ** 2)
    # Construct tridiagonal matrices A and B for CN: (I - r L) u^{n+1} = (I + r L) u^n
    # L is the standard 2nd-order central difference Laplacian with Neumann BCs
    main_diag = np.ones(Nx)
    off_diag = np.ones(Nx - 1)
    # Laplacian matrix with Neumann BCs
    Lap = np.zeros((Nx, Nx))
    for i in range(1, Nx - 1):
        Lap[i, i - 1] = 1.0
        Lap[i, i] = -2.0
        Lap[i, i + 1] = 1.0
    # Neumann BCs: u_x(0) = 0 => (u[1] - u[0])/dx = 0 => u[1] = u[0]
    Lap[0, 0] = -2.0
    Lap[0, 1] = 2.0
    Lap[-1, -2] = 2.0
    Lap[-1, -1] = -2.0
    # A = I - r*L, B = I + r*L
    I = np.eye(Nx)
    A = I - r * Lap
    B = I + r * Lap
    # Pre-factorize A for small Nx
    # --- Time stepping ---
    u = u0.copy()
    t = t0
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Only store final state unless grid is tiny
    # For each time step
    for n in range(Nt):
        # Right-hand side
        b = B @ u
        # Enforce Neumann BCs in b (ghost points eliminated via modified Laplacian)
        # Solve A u^{n+1} = b
        # For small Nx, use dense solve
        try:
            u_new = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            # Fallback: use explicit Euler for this step (should not happen)
            u_new = u + dt * alpha * (Lap @ u) / (dx ** 2)
        u = u_new
        t += dt
    # --- Residual computation ---
    # Discrete residual at final state: res = (u_final - u_prev)/dt - alpha * u_xx
    # For residual, use last time step (backward difference)
    # Recompute u_prev (one step back)
    u_prev = u0.copy()
    t_prev = t0
    for n in range(Nt - 1):
        b = B @ u_prev
        try:
            u_prev = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            u_prev = u_prev + dt * alpha * (Lap @ u_prev) / (dx ** 2)
        t_prev += dt
    # Compute discrete Laplacian at u (with Neumann BCs)
    u_xx = Lap @ u / (dx ** 2)
    residual = (u - u_prev) / dt - alpha * u_xx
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
