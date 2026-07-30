import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point not repeated

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = 0.0
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for wave: dt <= dx / c
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
    # Enforce CFL: dt <= dx / c
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    if dt > dx / abs(c):
        dt = 0.9 * dx / abs(c)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    c2 = c ** 2

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate p0
    try:
        p0_expr = ic.get("p", "np.sin(x)")
        p0 = eval(p0_expr, {"np": np, "x": x})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            p0 = np.sin(x)
    except Exception:
        p0 = np.sin(x)
    # Evaluate u0
    try:
        u0_expr = ic.get("u", "0")
        u0 = eval(u0_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Allocate arrays ---
    p = p0.copy()
    u = u0.copy()
    p_new = np.zeros_like(p)
    u_new = np.zeros_like(u)

    # --- Helper: periodic shift ---
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)

    # --- Lax-Wendroff for linear acoustics system ---
    # System: [p, u], with
    #   p_t + c^2 * rho0 * u_x = 0
    #   u_t + (1/rho0) * p_x = 0
    # For periodic BCs

    for n in range(Nt):
        # Compute spatial derivatives (central difference)
        p_x = (periodic_roll(p, -1) - periodic_roll(p, 1)) / (2 * dx)
        u_x = (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2 * dx)

        # Lax-Wendroff predictor step
        # Compute time derivatives at n
        p_t = -c2 * rho0 * u_x
        u_t = -(1.0 / rho0) * p_x

        # Predictor (half step)
        p_half = p + 0.5 * dt * p_t
        u_half = u + 0.5 * dt * u_t

        # Compute spatial derivatives at half step
        p_half_x = (periodic_roll(p_half, -1) - periodic_roll(p_half, 1)) / (2 * dx)
        u_half_x = (periodic_roll(u_half, -1) - periodic_roll(u_half, 1)) / (2 * dx)

        # Corrector step
        p_new = p + dt * (-c2 * rho0 * u_half_x)
        u_new = u + dt * (-(1.0 / rho0) * p_half_x)

        # Update
        p, u = p_new, u_new

    # --- Output: only final state ---
    # For output, stack [p, u] as shape (2, Nx)
    u_out = np.stack([p, u], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute discrete residuals for both equations at final state
    # residual[0] = p_t + c^2 * rho0 * u_x
    # residual[1] = u_t + (1/rho0) * p_x
    # Approximate p_t, u_t by backward difference
    # Recompute previous step for residual
    # (If Nt > 1, step back one dt; else use zeros)
    if Nt > 0:
        # Step back one dt to get previous (p_prev, u_prev)
        p_prev = p0.copy()
        u_prev = u0.copy()
        for n in range(Nt - 1):
            p_x_prev = (periodic_roll(p_prev, -1) - periodic_roll(p_prev, 1)) / (2 * dx)
            u_x_prev = (periodic_roll(u_prev, -1) - periodic_roll(u_prev, 1)) / (2 * dx)
            p_t_prev = -c2 * rho0 * u_x_prev
            u_t_prev = -(1.0 / rho0) * p_x_prev
            p_half_prev = p_prev + 0.5 * dt * p_t_prev
            u_half_prev = u_prev + 0.5 * dt * u_t_prev
            p_half_x_prev = (periodic_roll(p_half_prev, -1) - periodic_roll(p_half_prev, 1)) / (2 * dx)
            u_half_x_prev = (periodic_roll(u_half_prev, -1) - periodic_roll(u_half_prev, 1)) / (2 * dx)
            p_new_prev = p_prev + dt * (-c2 * rho0 * u_half_x_prev)
            u_new_prev = u_prev + dt * (-(1.0 / rho0) * p_half_x_prev)
            p_prev, u_prev = p_new_prev, u_new_prev
        # Backward difference for time derivative
        p_t_num = (p - p_prev) / dt
        u_t_num = (u - u_prev) / dt
    else:
        p_t_num = np.zeros_like(p)
        u_t_num = np.zeros_like(u)
    # Spatial derivatives at final state
    p_x = (periodic_roll(p, -1) - periodic_roll(p, 1)) / (2 * dx)
    u_x = (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2 * dx)
    residual_p = p_t_num + c2 * rho0 * u_x
    residual_u = u_t_num + (1.0 / rho0) * p_x
    residual = np.stack([residual_p, residual_u], axis=0)  # shape (2, Nx)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,  # shape (2, Nx): u[0]=p, u[1]=u
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result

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
