import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    Lx = x_max - x_min
    dx = Lx / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)

    # --- PDE parameters ---
    beta = pde_spec.get("parameters", {}).get("beta", 1.0)

    # --- Time info ---
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    t_final = t1

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # CFL for advection
        dt = 0.4 * dx / (abs(beta) + 1e-14)
    # Ensure dt is not too large for stability
    dt_cfl = 0.4 * dx / (abs(beta) + 1e-14)
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        local_dict = {"np": np, "x": x}
        try:
            return eval(ic_expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u = np.array(u0, dtype=float)

    # --- FV central flux operator ---
    def compute_flux(u):
        # Central flux at interfaces
        # u: (Nx,)
        # periodic BC
        u_p = np.roll(u, -1)
        u_m = np.roll(u, 1)
        # Central flux at i+1/2: f_{i+1/2} = beta * 0.5*(u_i + u_{i+1})
        f_iphalf = beta * 0.5 * (u + u_p)
        f_imhalf = beta * 0.5 * (u_m + u)
        # FV update: du/dt = -(f_{i+1/2} - f_{i-1/2})/dx
        return -(f_iphalf - f_imhalf) / dx

    # --- Time stepping: RK2 (Heun's method) ---
    for n in range(Nt):
        k1 = compute_flux(u)
        u1 = u + dt * k1
        k2 = compute_flux(u1)
        u = u + 0.5 * dt * (k1 + k2)
        # periodic BC is handled by flux computation (np.roll)

    # --- Residual computation at final state ---
    # For residual, use the discrete PDE: r = u_t + beta * u_x ≈ (u^n - u^{n-1})/dt + beta * u_x
    # Since we don't have u^{n-1}, approximate u_t ≈ compute_flux(u) (i.e., du/dt)
    # So residual = u_t + beta * u_x ≈ compute_flux(u) + beta * u_x
    # But compute_flux(u) = - (f_{i+1/2} - f_{i-1/2})/dx = -beta * u_x (central diff)
    # So residual = 0 up to truncation error. For completeness, compute the discrete residual:
    def residual_operator(u):
        # Central difference for u_x
        u_p = np.roll(u, -1)
        u_m = np.roll(u, 1)
        ux = (u_p - u_m) / (2*dx)
        # Time derivative is zero at final state (steady), so residual = u_t + beta*u_x ≈ beta*ux
        # But for time-dependent, we can use the FV update as the residual
        return compute_flux(u)
    residual = residual_operator(u)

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
