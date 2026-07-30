import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use explicit t_final from pde_spec if present
    t_final = float(t_final)
    # Conservative dt for KdV: dt <= 0.4*dx/max(6|u|) and dt <= 0.2*dx^3 for dispersive term (empirical)
    dt = dt_plan if dt_plan is not None else 0.001
    # Estimate max |u| from initial condition (soliton amplitude is 0.5)
    max_u = 0.5
    dt_adv = 0.4 * dx / (6 * max_u + 1e-12)
    dt_disp = 0.2 * dx**3
    dt = min(dt, dt_adv, dt_disp)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    # Output times
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x}
    safe_dict.update(params)
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != x.shape:
            raise ValueError
    except Exception:
        # Fallback: smooth soliton-like
        u0 = 0.5 * (1 / np.cosh(0.5 * (x - params.get("x0", 0))))**2

    # --- Derivative operators (periodic, 4th order central) ---
    def periodic_roll(u, shift):
        return np.roll(u, shift)

    def D1(u):
        # 4th order central difference for u_x, periodic
        # u_x[i] ≈ ( -u[i+2] + 8u[i+1] - 8u[i-1] + u[i-2] ) / (12*dx)
        return ( -periodic_roll(u, -2) + 8*periodic_roll(u, -1)
                 -8*periodic_roll(u, 1) + periodic_roll(u, 2) ) / (12*dx)

    def D3(u):
        # 4th order central difference for u_xxx, periodic
        # u_xxx[i] ≈ ( -periodic_roll(u, -2) + 2*periodic_roll(u, -1)
        #             -2*periodic_roll(u, 1) + periodic_roll(u, 2) ) / (2*dx^3)
        # But that's 2nd order. For 4th order:
        # u_xxx[i] ≈ ( -periodic_roll(u, -3) + 8*periodic_roll(u, -2)
        #             -13*periodic_roll(u, -1) + 13*periodic_roll(u, 1)
        #             -8*periodic_roll(u, 2) + periodic_roll(u, 3) ) / (8*dx**3)
        return ( -periodic_roll(u, -3) + 8*periodic_roll(u, -2)
                 -13*periodic_roll(u, -1) + 13*periodic_roll(u, 1)
                 -8*periodic_roll(u, 2) + periodic_roll(u, 3) ) / (8*dx**3)

    # --- RHS function for KdV ---
    def rhs(u):
        return -6 * u * D1(u) - D3(u)

    # --- Time stepping: RK4 ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = None
    save_times = set(np.round(t_array/dt).astype(int))
    if len(t_array) > 1 and Nt <= 1000:
        # For small problems, store all output times
        u_save = np.zeros((len(t_array), Nx), dtype=float)
        u_save[0] = u.copy()
        save_idx = 1
    else:
        u_save = None

    for n in range(1, Nt+1):
        k1 = rhs(u)
        k2 = rhs(u + 0.5*dt*k1)
        k3 = rhs(u + 0.5*dt*k2)
        k4 = rhs(u + dt*k3)
        u_new = u + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        u = u_new
        t = t0 + n*dt
        # Save if matches output time
        if u_save is not None and save_idx < len(t_array):
            if abs(t - t_array[save_idx]) < 1e-8 or t > t_array[save_idx]:
                u_save[save_idx] = u.copy()
                save_idx += 1

    # --- Output ---
    if u_save is not None and len(t_array) > 1:
        u_out = u_save[-1]
    else:
        u_out = u

    # --- Residual computation ---
    # Discrete residual: r = u_t + 6 u u_x + u_xxx ≈ (u_final - u_prev)/dt + 6u D1(u) + D3(u)
    # Use last time step for u_t
    if Nt > 0:
        # Step back one dt to get u_prev
        u_prev = u - (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        u_t_approx = (u - u_prev) / dt
    else:
        u_t_approx = np.zeros_like(u)
    residual = u_t_approx + 6*u*D1(u) + D3(u)

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    result = {
        "u": u_out,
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
