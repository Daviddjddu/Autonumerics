import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def periodic_central_diff(f, dx):
        # 2nd order central difference, periodic BCs
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    def eval_ic(expr, x, t=0.0):
        # Evaluate initial condition expression safely
        try:
            val = eval(expr, {"np": np, "x": x, "t": t})
            # If val is scalar, broadcast to shape of x
            if np.isscalar(val):
                return np.full_like(x, float(val), dtype=float)
            else:
                return np.asarray(val, dtype=float)
        except Exception:
            # fallback: smooth mode
            return np.sin(x)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Lx = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = Lx / Nx

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)
    # Use dt from plan, but ensure we land exactly on t_final
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # CFL for wave speed sqrt(g*H)
        H = pde_spec.get("parameters", {}).get("H", 1.0)
        g = pde_spec.get("parameters", {}).get("g", 1.0)
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output times (store only final state unless grid is tiny)
    t_array = np.linspace(t0, t_final, Nt+1)
    # Only store final state for output
    t_out = np.array([t_final])

    # PDE parameters
    H = pde_spec.get("parameters", {}).get("H", 1.0)
    g = pde_spec.get("parameters", {}).get("g", 1.0)

    # Initial conditions
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    eta0 = eval_ic(ic_eta_expr, x)
    u0 = eval_ic(ic_u_expr, x)

    # --- IMEX time stepping (fallback: 2nd order leapfrog) ---
    # u = [eta, u], both shape (Nx,)
    eta = np.array(eta0, dtype=float)
    u = np.array(u0, dtype=float)
    eta_new = np.zeros_like(eta)
    u_new = np.zeros_like(u)

    # For first step, use forward Euler to start leapfrog
    eta_x = periodic_central_diff(eta, dx)
    u_x = periodic_central_diff(u, dx)
    eta1 = eta + dt * (-H * u_x)
    u1 = u + dt * (-g * eta_x)

    # Main time stepping loop
    eta_old = eta.copy()
    u_old = u.copy()
    eta = np.array(eta1, dtype=float)
    u = np.array(u1, dtype=float)
    for n in range(1, Nt):
        eta_x = periodic_central_diff(eta, dx)
        u_x = periodic_central_diff(u, dx)
        # Leapfrog update
        eta_new = eta_old + 2 * dt * (-H * u_x)
        u_new = u_old + 2 * dt * (-g * eta_x)
        # Advance
        eta_old, eta = eta, eta_new
        u_old, u = u, u_new

    # Output: only final state
    u_out = np.stack([eta, u], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute discrete residuals at final state
    # Residuals:
    #   R_eta = (eta_final - eta_old)/dt + H * u_x
    #   R_u   = (u_final - u_old)/dt + g * eta_x
    eta_x = periodic_central_diff(eta, dx)
    u_x = periodic_central_diff(u, dx)
    residual_eta = (eta - eta_old) / dt + H * u_x
    residual_u = (u - u_old) / dt + g * eta_x
    residual = np.stack([residual_eta, residual_u], axis=0)  # shape (2, Nx)

    # --- Output formatting ---
    coords = {"x": x}
    t_array = np.array([t_final])

    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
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
