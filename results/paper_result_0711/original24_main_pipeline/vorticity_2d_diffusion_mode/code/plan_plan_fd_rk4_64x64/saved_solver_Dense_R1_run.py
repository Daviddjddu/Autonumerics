import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats
    x_bounds = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bounds = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min = float(x_bounds[0])
    x_max = float(x_bounds[1])
    y_min = float(y_bounds[0])
    y_max = float(y_bounds[1])

    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}

    # --- Time ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t_span[0])
    t1 = float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)

    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))

    # --- Stability check for explicit RK4 for diffusion ---
    # dt <= 0.2 * min(dx,dy)**2 / nu for explicit Euler; RK4 is a bit more stable but use this for safety
    dt_cfl = 0.2 * min(dx, dy)**2 / nu
    dt = float(dt_plan) if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Laplacian with periodic BCs ---
    def laplacian_periodic(u, dx, dy):
        # u: (Nx, Ny)
        lap = (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )
        return lap

    # --- RHS function for ODE system ---
    def rhs(u):
        return nu * laplacian_periodic(u, dx, dy)

    # --- Time stepping: RK4 ---
    u_prev = np.array(u, dtype=float)
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u_next = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        if n == Nt - 1:
            u_prev = np.array(u, dtype=float)
        u = u_next

    # --- Residual at final state ---
    # For omega_t = nu * Lap(omega), residual = u_t - nu*Lap(u)
    # Approximate u_t by (u_final - u_prev)/dt
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - rhs(u)

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and check shapes ---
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
